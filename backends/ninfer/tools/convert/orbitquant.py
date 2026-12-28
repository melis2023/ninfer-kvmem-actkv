"""STQ weights of OrbitQuant, as stored.

OrbitQuant rotates each matrix's input with RPBH (a random permutation, random signs and a block
Hadamard transform, one or two rounds) and stores the rotated rows as STQ tiles of 1 to 8 bits a
weight with one BF16 norm per row. The tiles and norms go to the artifact as they are; a Use carries the
tables that take its input into the same basis and quantize it:

* ``rpbh_permutation`` INT32 and ``rpbh_signs`` INT8, ``[rounds, K / block, block]``;
* for Lloyd-Max activations ``activation_codebook`` FP32 ``[levels + 1]`` (the boundaries between
  the levels, the scale of the codes and the epsilon of a row's norm) and ``activation_codes`` INT8
  ``[levels]``. Without them an input is INT8 with one absmax scale per column.

OrbitQuant's own package computes them from the configuration the weights name.

A folder of matrices takes the place of what any recipe of any model gives them (`add_orbitquant`,
sources/orbitquant.py StqFolder). It names a matrix as the artifact does, `text/layers/0/mlp/down`,
and a layer's routed experts by the prefix of their banks:

    python -m tools.convert --model MODEL --recipe RECIPE --source orbitquant=FOLDER ... --out ...

The recipe `qwen3_8_27b_orbitquant` reads OrbitQuant's package of a whole Qwen3.5 Dense model:

    python -m tools.convert --model Qwen3.8-27B --source quantized=Qwen3.8-27B-OrbitQuant \\
        --recipe qwen3_8_27b_orbitquant --out Qwen3.8-27B-OrbitQuant.ninfer

``--model`` is the original checkpoint. It also gives what the package keeps unquantized or the
engine reads in another form: the norms, the GDN A/B controls (BF16), the embedding and the output
head (FP8), the MTP head and Vision.
"""

from __future__ import annotations

from functools import cache
import json

import numpy as np
import torch

from tools.artifact.formats import TRELLIS_FORMATS
from tools.artifact.layouts import TRELLIS_TILE_ROWS

from .methods import AuxiliaryValue, PreparedMethod, PrepareRequest, fp8_row_maxabs, import_encoded
from .model import Parameter
from .official_recipes import FP8, _optional
from .sources.logical import LogicalSource, select_rows


def package_config(store):
    """The OrbitQuantConfig of a package: in its config.json, or beside its weights."""
    try:
        from orbitquant import OrbitQuantConfig
    except ImportError as error:
        raise ValueError(
            "an OrbitQuant package is converted with OrbitQuant's tables: pip install orbitquant"
        ) from error
    data = store.config.get("quantization_config")
    if data is None:
        path = store.root / "quantization_config.json"
        if not path.is_file():
            raise ValueError(f"{store.path}: no OrbitQuant quantization_config")
        data = json.loads(path.read_text())
    if data.get("quant_method") != "orbitquant":
        method = data.get("quant_method")
        raise ValueError(f"{store.path}: quant_method {method!r} is not orbitquant")
    config = OrbitQuantConfig.from_dict(data)
    if config.rotation != "rpbh":
        raise ValueError(f"{store.path}: rotation {config.rotation!r} is not rpbh")
    if config.weight_quantizer != "stq":
        raise ValueError(
            f"{store.path}: {config.weight_quantizer} weights; the engine runs STQ weights "
            "(weight_quantizer='stq')"
        )
    return config


def _table(values: torch.Tensor, format: str) -> AuxiliaryValue:
    dtype = {"int32": "<i4", "int8": "i1", "fp32": "<f4"}[format]
    words = values.cpu().numpy().astype(dtype)
    return AuxiliaryValue(format, tuple(values.shape), np.ascontiguousarray(words).tobytes())


def input_basis(config, width: int) -> dict[str, AuxiliaryValue]:
    """The auxiliaries of a Use over `width` input columns."""
    from orbitquant.codebooks import get_codebook
    from orbitquant.rotations import get_pre_rotation, get_rpbh_rotation

    options = {"seed": config.rotation_seed, "block_size": config.block_size}
    rounds = [
        get_pre_rotation(width, rotation_rounds=config.rotation_rounds, **options),
        get_rpbh_rotation(width, **options),
    ]
    rounds = [rotation for rotation in rounds if rotation is not None]
    block = rounds[-1].block_size
    shape = (len(rounds), width // block, block)
    result = {
        "rpbh_permutation": _table(
            torch.stack([r.permutation for r in rounds]).reshape(shape), "int32"
        ),
        "rpbh_signs": _table(torch.stack([r.signs for r in rounds]).reshape(shape), "int8"),
    }
    if config.activation_quantizer == "absmax_int8":
        return result
    if config.activation_bits not in (2, 3, 4, 6):
        raise ValueError(
            f"{config.activation_bits}-bit Lloyd-Max activations have no INT8 codes in OrbitQuant"
        )
    try:
        from orbitquant.codebooks.int8_surrogate import fit_int8_centroid_surrogate
    except ImportError as error:
        raise ValueError(
            "Lloyd-Max activations need the INT8 codes of an OrbitQuant newer than 0.20.0: "
            "pip install --upgrade orbitquant"
        ) from error
    codebook = get_codebook(width, config.activation_bits, config.codebook_version)
    codes, scale = fit_int8_centroid_surrogate(codebook.centroids)
    result["activation_codebook"] = _table(
        torch.cat(
            (
                codebook.boundaries.to(torch.float32),
                torch.tensor([scale, config.activation_eps], dtype=torch.float32),
            )
        ),
        "fp32",
    )
    result["activation_codes"] = _table(codes, "int8")
    return result


def _rotated(rows: torch.Tensor, permutation: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """FP32 weight rows in the basis of `input_basis`'s tables, a round after another."""
    rounds, blocks, block = permutation.shape
    hadamard = torch.ones(1, 1, device=rows.device)
    while len(hadamard) < block:
        hadamard = torch.cat((torch.cat((hadamard, hadamard), 1), torch.cat((hadamard, -hadamard), 1)))
    hadamard = hadamard / block**0.5
    for index in range(rounds):
        turned = rows[:, permutation[index].reshape(-1)] * signs[index].reshape(-1)
        rows = (turned.reshape(-1, blocks, block) @ hadamard).reshape(rows.shape)
    return rows


def stq_absmax(request: PrepareRequest) -> PreparedMethod:
    """STQ tiles of real rows in the basis that the parameter's Uses name, by OrbitQuant's search and
    without a calibration: each row takes the norm that fits its codes best."""
    try:
        from orbitquant.codebooks.stq import decode_stq
        from orbitquant.trellis import encode_stq
    except ImportError as error:
        raise ValueError("STQ rows are encoded with OrbitQuant's search: pip install orbitquant") from error
    form = TRELLIS_FORMATS.get(request.target.format)
    n, k = request.target.shape
    if form is None or len(request.inputs) != 1 or n % TRELLIS_TILE_ROWS or k % TRELLIS_TILE_ROWS:
        raise ValueError("stq_absmax takes one matrix of whole 16 x 16 tiles")
    tables = [
        tuple(request.auxiliary_overrides[(*use, role)] for role in ("rpbh_permutation", "rpbh_signs"))
        for use in request.inputs[0].uses
    ]
    if not tables or any(item != tables[0] for item in tables):
        raise ValueError(f"{request.target.id}: the Uses of STQ rows name one input basis")
    permutation, signs = (
        torch.from_numpy(np.frombuffer(item.data, dtype).reshape(item.shape).copy()).to(request.device)
        for item, dtype in zip(tables[0], ("<i4", "i1"))
    )
    bits = form.rate / 16
    bits = int(bits) if bits == int(bits) else bits
    row_bytes = form.row_bytes(k)
    chunk = max(TRELLIS_TILE_ROWS, request.rows_per_chunk // TRELLIS_TILE_ROWS * TRELLIS_TILE_ROWS)

    def produce(output):
        for begin in range(0, n, chunk):
            end = min(n, begin + chunk)
            rows = request.values(begin * k, end * k).reshape(end - begin, k)
            rows = _rotated(rows.to(request.device, torch.float32), permutation.long(), signs)
            scale = rows.norm(dim=1).clamp_min(1e-10) * k**-0.5
            tiles = encode_stq(rows / scale[:, None], bits=bits)
            codes = decode_stq(tiles, bits=bits, out_features=end - begin, in_features=k).to(torch.float32)
            energy = (codes * codes).sum(1)
            fit = (codes * rows).sum(1) / energy.clamp_min(1e-10)
            norms = (torch.where(fit > 0, fit, scale) * k**0.5).to(torch.bfloat16)
            output.note_error(rows.cpu(), (codes * norms.float()[:, None] * k**-0.5).cpu())
            output.write_codes(begin, tiles.reshape(end - begin, row_bytes).cpu(), norms.cpu())

    return request.job(produce=produce)


# The token table of every family; Mistral 5 keeps the release's name.
TOKEN_TABLES = ("text/token_embedding", "text/tok_embeddings/weight")

# What the names of matrices begin with, in the artifacts of every family.
COMPONENTS = ("text", "mtp", "vision", "dflash", "dflash2", "dfly2", "dspark", "dspine", "dmtp", "loop")


def _local(model, key: str) -> str | None:
    """The parameter or layer of `model` that the folder's `key` names; None for one of a component
    or, in a slice, of a layer that the artifact leaves out."""
    component, *path = key.split("/")
    if component not in COMPONENTS:
        raise ValueError(f"{key} names no component: its first part is one of {', '.join(COMPONENTS)}")
    if component not in model.components:
        return None
    if component == "text" and path[0] == "layers" and model.source_layers is not None:
        layer = int(path[1])
        if layer not in model.source_layers:
            return None
        path[1] = str(model.source_layers.index(layer))
    return "/".join((component, *path))


def add_orbitquant(recipe, folder) -> None:
    """Every matrix and routed expert of the folder (sources/orbitquant.py StqFolder) in place of what
    `recipe` has given its parameter, bit for bit, with the tables of its inputs' basis."""
    model = recipe.model
    basis = cache(lambda width: input_basis(folder.basis_config(), width))

    def based(name: str) -> None:
        parameter = model.parameters[name]
        for use in parameter.inputs:
            recipe.use(name, use, activation_policy="AllowA8", auxiliaries=basis(parameter.shape[1]))

    placed, omitted = set(), []
    for key in folder.matrices():
        name = _local(model, key)
        if name is None:
            folder.skip(key)
            omitted.append(key)
            continue
        parameter = model.parameters.get(name)
        if parameter is None or len(parameter.shape) != 2:
            raise ValueError(f"{folder.path}: {key} is no matrix of this model")
        if not parameter.inputs:
            if name in TOKEN_TABLES:
                # The table's rows leave the basis that a product's input enters.
                recipe.add_input(name, "text/token_row")
            elif name.endswith("/weight"):
                # Mistral 5 keeps the release's names and declares no input of its products.
                recipe.add_input(name, name + "/input")
            else:
                raise ValueError(f"{folder.path}: {key} takes no input, so it has no basis")
        source = folder.source(key, parameter.shape)
        recipe.assign(name, format=source.read_encoded(0, TRELLIS_TILE_ROWS).format, layout="auto",
                      method=import_encoded, source=source, parameters={})
        based(name)
        placed.add(name)
    for key in folder.expert_layers():
        layer = _local(model, key)
        for bank in folder.banks(key):
            if layer is None:
                folder.skip(f"{key}.{bank}")
                omitted.append(f"{key}.{bank}")
        if layer is not None:
            for name in _add_experts(recipe, folder, key, layer):
                based(name)
    if left := folder.left():
        raise ValueError(f"{folder.path}: the model has no place for {left[:4]}")
    if omitted:
        print(f"{folder.path}: left out {len(omitted)} STQ matrices and banks of components or layers "
              f"that this artifact does not hold: {', '.join(omitted[:4])}"
              f"{', ...' if len(omitted) > 4 else ''}", flush=True)
    # A group is one object: of its STQ matrices, neighbours of one width remain in one. What stands
    # beside them is an object a matrix: a product reads whole objects of the block-scaled formats.
    groups = []
    for names, shape in recipe.explicit_groups:
        if not placed & set(names):
            groups.append((names, shape))
            continue
        for run in _runs(names, lambda name: recipe.selections[name][0].format):
            if len(run) > 1 and set(run) <= placed:
                groups.append((run, None))
    recipe.explicit_groups = groups
    # A whole head of at most six bits a weight drafts too, without the copy that a wider one needs.
    # The rows of the most frequent tokens (--proposal) are a copy that pays: proposal.py.
    if "text/output/weight" in placed and "proposal/head" in model.parameters:
        recipe.remove(["proposal/head"])
        del model.components["text"]["proposal"]


def _runs(names, key) -> list[tuple[str, ...]]:
    runs: list[list[str]] = []
    for name in names:
        if runs and key(runs[-1][-1]) == key(name):
            runs[-1].append(name)
        else:
            runs.append([name])
    return [tuple(run) for run in runs]


def _add_experts(recipe, folder, key: str, layer: str) -> list[str]:
    """The routed experts `key` of the folder as those of the model's `layer`: rows of its banks, or
    two objects an expert, `gate_up` and `down`, where the model stores each expert apart. Returns
    the parameters whose Uses carry the tables."""
    model = recipe.model
    parameters = model.parameters
    if f"{layer}/experts/0/gate" in parameters:
        return _add_single_experts(recipe, folder, key, f"{layer}/experts/")
    names = []
    for bank in folder.banks(key):
        name = f"{layer}/{bank}"
        halves = [f"{layer}/{half}" for half in ("gate", "up")]
        if bank == "gate_up" and name not in parameters and all(half in parameters for half in halves):
            # The banks that a GGUF's two formats keep apart are one here.
            gate = parameters[halves[0]]
            shape = (2 * gate.shape[0], gate.shape[1])
            recipe.remove(halves)
            model.add(Parameter(name, shape, _stored_only(name, shape), inputs=gate.inputs,
                                residency=gate.residency))
            recipe.add_parameter(name)
        if name not in parameters:
            raise ValueError(f"{folder.path}: {key}: the model has no bank {name}")
        recipe.scatter(name, [(rows.format, rows.source, rows.runs())
                              for rows in folder.bank(key, bank, parameters[name].shape)])
        names.append(name)
    return names


def _stored_only(name: str, shape) -> LogicalSource:
    def values(begin: int, end: int) -> torch.Tensor:
        raise ValueError(f"{name}: STQ rows lie in a rotated basis; import them as they are stored")

    return LogicalSource(shape, name, values)


def _add_single_experts(recipe, folder, key: str, root: str) -> list[str]:
    model = recipe.model
    parameters = model.parameters
    count = 0
    while f"{root}{count}/gate" in parameters:
        count += 1
    gate, down = parameters[f"{root}0/gate"], parameters[f"{root}0/down"]
    banks = {"gate_up": ((2 * gate.shape[0], gate.shape[1]), gate.inputs),
             "down": (down.shape, down.inputs)}
    if set(folder.banks(key)) != set(banks):
        raise ValueError(f"{folder.path}: {key} needs the banks gate_up and down")
    recipe.remove([f"{root}{expert}/{part}" for expert in range(count)
                   for part in ("gate", "up", "down")])
    held = {bank: {expert: (rows.format, rows.source, at)
                   for rows in folder.bank(key, bank, (count * shape[0], shape[1]))
                   for at, expert in enumerate(rows.experts)}
            for bank, (shape, _) in banks.items()}
    # Expert after expert, so that both of an expert's objects are neighbours in the file.
    for expert in range(count):
        for bank, (shape, inputs) in banks.items():
            format, source, at = held[bank][expert]
            name = f"{root}{expert}/{bank}"
            rows = select_rows(source, ((at * shape[0], (at + 1) * shape[0]),))
            # The Uses of expert 0 carry the tables of every expert's inputs.
            model.add(Parameter(name, shape, rows, inputs=inputs if expert == 0 else (),
                                residency=gate.residency))
            recipe.add_parameter(name)
            recipe.assign(name, format=format, method=import_encoded, source=rows)
    return [f"{root}0/{bank}" for bank in banks]


def qwen3_8_27b_orbitquant(model, recipe, sources):
    """The text projections of an OrbitQuant package of Qwen3.5 Dense, as stored."""
    if "num_experts" in model.config:
        raise ValueError("this recipe requires Qwen3.5 Dense mathematics")
    quantized = sources["quantized"]
    config = package_config(quantized)
    basis = cache(lambda width: input_basis(config, width))
    _optional(model, recipe)
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    recipe.assign(
        "text/output_head", format=FP8, method=fp8_row_maxabs, activation_policy="AllowA8"
    )
    formats = {}
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            continue
        source = model.source(name, quantized)
        formats[name] = stored = source.read_encoded(0, TRELLIS_TILE_ROWS).format
        if stored not in TRELLIS_FORMATS:
            raise ValueError(f"{name}: the package holds {stored} rows, not STQ weights")
        recipe.assign(name, format=stored, method=import_encoded, source=source,
                      activation_policy="AllowA8")
        for input_name in parameter.inputs:
            recipe.use(name, input_name, auxiliaries=basis(parameter.shape[1]))
    for name, stored in formats.items():
        if name.endswith("/mlp/gate") and formats[name.removesuffix("gate") + "up"] != stored:
            raise ValueError(f"{name}: the MLP's gate and up projections need one weight width")


RECIPES = {"qwen3_8_27b_orbitquant": qwen3_8_27b_orbitquant}
