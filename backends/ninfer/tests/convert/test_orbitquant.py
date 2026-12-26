"""An OrbitQuant package of a small Qwen3.5 Dense model becomes an artifact: the tiles and norms of
every text projection byte for byte, in the rows the engine wants together, and the tables of each
input's basis on its Use."""

from __future__ import annotations

import json

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from tools.artifact.layouts import encoded_size, trellis_tiles_geometry
from tools.artifact.reader import Artifact
from tools.convert.pipeline import convert
from tools.convert.qwen3_5 import build_model
from tools.convert.recipe import Recipe
from tools.convert.sources.compressed_tensors import matrix_source
from tools.convert.sources.logical import select_rows
from tools.convert.sources.safetensors import SafetensorsSource

HIDDEN, FFN, HEAD = 32, 48, 16
CONFIG = {
    "architectures": ["Qwen3_5ForCausalLM"],
    "hidden_size": HIDDEN,
    "intermediate_size": FFN,
    "vocab_size": 16,
    "num_hidden_layers": 2,
    "max_position_embeddings": 128,
    "layer_types": ["linear_attention", "full_attention"],
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": HEAD,
    "rope_parameters": {"partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]},
    "linear_num_key_heads": 1,
    "linear_key_head_dim": HEAD,
    "linear_num_value_heads": 2,
    "linear_value_head_dim": HEAD,
    "linear_conv_kernel_dim": 4,
}
GDN, ATTENTION = "model.layers.0.linear_attn.", "model.layers.1.self_attn."
# The projections a package packs: [rows, columns].
PACKED = {
    GDN + "in_proj_qkv": (4 * HEAD, HIDDEN),
    GDN + "in_proj_z": (2 * HEAD, HIDDEN),
    GDN + "out_proj": (HIDDEN, 2 * HEAD),
    ATTENTION + "q_proj": (4 * HEAD, HIDDEN),
    ATTENTION + "k_proj": (HEAD, HIDDEN),
    ATTENTION + "v_proj": (HEAD, HIDDEN),
    ATTENTION + "o_proj": (HIDDEN, 2 * HEAD),
    **{
        f"model.layers.{layer}.mlp.{role}": shape
        for layer in range(2)
        for role, shape in (
            ("gate_proj", (FFN, HIDDEN)),
            ("up_proj", (FFN, HIDDEN)),
            ("down_proj", (HIDDEN, FFN)),
        )
    },
}
DIRECT = {
    "model.embed_tokens.weight": (16, HIDDEN),
    "lm_head.weight": (16, HIDDEN),
    "model.norm.weight": (HIDDEN,),
    GDN + "A_log": (2,),
    GDN + "dt_bias": (2,),
    GDN + "conv1d.weight": (4 * HEAD, 1, 4),
    GDN + "in_proj_a.weight": (2, HIDDEN),
    GDN + "in_proj_b.weight": (2, HIDDEN),
    GDN + "norm.weight": (HEAD,),
    ATTENTION + "q_norm.weight": (HEAD,),
    ATTENTION + "k_norm.weight": (HEAD,),
    **{
        f"model.layers.{layer}.{norm}.weight": (HIDDEN,)
        for layer in range(2)
        for norm in ("input_layernorm", "post_attention_layernorm")
    },
}


def _bits(name: str) -> int:
    return 2 if ".mlp." in name else 3 if name.endswith("k_proj") else 4


def _write(path, config, tensors):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    save_file(tensors, path / "model.safetensors")
    for role, value in {
        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(6)}}},
        "tokenizer_config.json": {},
        "generation_config.json": {},
    }.items():
        (path / role).write_text(json.dumps(value))
    (path / "chat_template.jinja").write_text("{{ messages }}")
    return SafetensorsSource(path)


@pytest.fixture
def stores(tmp_path):
    generator = torch.Generator().manual_seed(3)
    direct = {
        name: torch.rand(shape, generator=generator).to(
            torch.float32 if name.endswith(("A_log", "dt_bias")) else torch.bfloat16
        )
        for name, shape in DIRECT.items()
    }
    weights = {
        name + ".weight": torch.rand(shape, generator=generator).to(torch.bfloat16)
        for name, shape in PACKED.items()
    }
    packed = {}
    for name, (n, k) in PACKED.items():
        packed[name + ".packed_weight_indices"] = torch.randint(
            0, 256, (n * k * _bits(name) // 8,), dtype=torch.uint8, generator=generator
        )
        packed[name + ".row_norms"] = torch.rand(n, generator=generator).to(torch.bfloat16)

    def package(name="package", **options):
        config = CONFIG | {
            "quantization_config": {
                "quant_method": "orbitquant",
                "artifact_format_version": 2,
                "weight_quantizer": "stq",
                "codebook_version": 3,
                "rotation_rounds": 1,
                "activation_quantizer": "absmax_int8",
                "activation_bits": 8,
            }
            | options
        }
        return _write(tmp_path / name, config, direct | packed)

    return _write(tmp_path / "base", CONFIG, direct | weights), package, packed


def test_rows_of_a_matrix_are_shares_of_its_tiles(stores):
    _, package, packed = stores
    store = package()
    name = ATTENTION + "q_proj"
    source = matrix_source(store, name + ".weight", (4 * HEAD, HIDDEN))
    tiles = packed[name + ".packed_weight_indices"].reshape(4 * HEAD, HIDDEN // 2)
    # The query rows of the two heads, a head at a time between the gate rows.
    query = select_rows(source, ((0, HEAD), (2 * HEAD, 3 * HEAD))).read_encoded(0, 2 * HEAD)
    assert query.format == "stq4_row_bf16"
    assert torch.equal(query.codes, torch.cat((tiles[:HEAD], tiles[2 * HEAD : 3 * HEAD])))
    norms = packed[name + ".row_norms"]
    assert torch.equal(query.scales, torch.cat((norms[:HEAD], norms[2 * HEAD : 3 * HEAD])))
    with pytest.raises(ValueError, match="whole 16-row tiles"):
        source.read_encoded(0, 8)
    with pytest.raises(ValueError, match="rotated basis"):
        source.values(0, 1)


def test_trellis_tiles_need_whole_tiles():
    geometry = trellis_tiles_geometry("stq3_row_bf16", (48, 32))
    assert (geometry.code_plane_bytes, geometry.scale_plane_offset) == (576, 768)
    assert encoded_size("trellis_tiles_m16_v1", "stq3_row_bf16", (48, 32)) == 768 + 96
    for shape in ((40, 32), (48, 40)):
        with pytest.raises(ValueError, match="divisible by 16"):
            trellis_tiles_geometry("stq3_row_bf16", shape)
    # A row's share of one 56-byte tile is not whole bytes.
    assert trellis_tiles_geometry("stq1_75_row_bf16", (16, 96)).code_plane_bytes == 6 * 56
    with pytest.raises(ValueError):
        trellis_tiles_geometry("stq1_75_row_bf16", (16, 48))


def _convert(base, package, out):
    from tools.convert.orbitquant import qwen3_8_27b_orbitquant

    model = build_model(base, components=("text",))
    recipe = Recipe(model)
    qwen3_8_27b_orbitquant(model, recipe, {"quantized": package})
    convert(model, recipe, out, device="cpu", rows_per_chunk=24)
    return Artifact(out)


def _parameter(artifact, name):
    """The format, tile rows and norms of a logical matrix, from the parent that holds it."""
    binding = artifact.directory.bindings[name]
    part = binding["parts"][0] if "parts" in binding else {"object": binding["object"]}
    parent = artifact.by_id[part["object"]]
    n, k = parent.shape
    begin, end = part.get("range", (0, n * k))
    geometry = trellis_tiles_geometry(parent.format, parent.shape)
    data = np.frombuffer(artifact.read_object(parent.id), dtype=np.uint8)
    codes = data[: geometry.code_plane_bytes].reshape(n, -1)[begin // k : end // k]
    norms = data[geometry.scale_plane_offset :].view("<u2")[begin // k : end // k]
    return parent.format, codes, norms


def _auxiliary(artifact, use, role, dtype):
    obj = artifact.by_id[use["auxiliaries"][role]["object"]]
    return np.frombuffer(artifact.read_object(obj.id), dtype=dtype).reshape(obj.shape)


@pytest.mark.parametrize("rounds", (1, 2))
def test_a_package_becomes_an_artifact(stores, tmp_path, rounds):
    orbitquant = pytest.importorskip("orbitquant")
    base, package, packed = stores
    options = {"rotation_seed": 7, "rotation_rounds": rounds}
    if rounds == 2:
        options |= {"activation_quantizer": "lloyd_max", "activation_bits": 4}
    with _convert(base, package(**options), tmp_path / "model.ninfer") as artifact:
        stored = {
            "text/layers/0/gdn/key": (GDN + "in_proj_qkv", range(HEAD, 2 * HEAD)),
            "text/layers/0/gdn/z": (GDN + "in_proj_z", range(2 * HEAD)),
            "text/layers/1/attention/gate": (
                ATTENTION + "q_proj",
                [*range(HEAD, 2 * HEAD), *range(3 * HEAD, 4 * HEAD)],
            ),
            "text/layers/1/attention/key": (ATTENTION + "k_proj", range(HEAD)),
            "text/layers/1/mlp/up": ("model.layers.1.mlp.up_proj", range(FFN)),
            "text/layers/1/mlp/down": ("model.layers.1.mlp.down_proj", range(HIDDEN)),
        }
        for name, (module, rows) in stored.items():
            n, k = PACKED[module]
            format, codes, norms = _parameter(artifact, name)
            assert format == f"stq{_bits(module)}_row_bf16"
            tiles = packed[module + ".packed_weight_indices"].reshape(n, -1)[list(rows)]
            assert np.array_equal(codes, tiles.numpy()), name
            words = packed[module + ".row_norms"][list(rows)].view(torch.uint16).numpy()
            assert np.array_equal(norms, words), name
        # The SwiGLU pair is one parent, gate first; the controls stay in the original's words.
        gate, up = (artifact.directory.bindings[f"text/layers/0/mlp/{r}"] for r in ("gate", "up"))
        assert gate["parts"][0]["object"] == up["parts"][0]["object"]
        assert gate["parts"][0]["range"][1] == up["parts"][0]["range"][0]
        control = artifact.directory.bindings["text/layers/0/gdn/a_projection"]
        parent = (control["parts"][0] if "parts" in control else control)["object"]
        assert artifact.by_id[parent].format == "bf16"

        uses = {use["parameter"]: use for use in artifact.directory.uses}
        rotations = orbitquant.rotations
        for name, width in (("mlp/down", FFN), ("attention/query", HIDDEN)):
            use = uses["text/layers/1/" + name]
            permutation = _auxiliary(artifact, use, "rpbh_permutation", "<i4")
            signs = _auxiliary(artifact, use, "rpbh_signs", "i1")
            last = rotations.get_rpbh_rotation(width, 7)
            assert permutation.shape == (rounds, width // last.block_size, last.block_size)
            assert np.array_equal(permutation[-1].reshape(-1), last.permutation.numpy())
            assert np.array_equal(signs[-1].reshape(-1), last.signs.numpy())
            if rounds == 1:
                assert set(use["auxiliaries"]) == {"rpbh_permutation", "rpbh_signs"}
                continue
            first = rotations.get_pre_rotation(width, seed=7, rotation_rounds=2)
            assert np.array_equal(permutation[0].reshape(-1), first.permutation.numpy())
            codebook = _auxiliary(artifact, use, "activation_codebook", "<f4")
            codes = _auxiliary(artifact, use, "activation_codes", "i1")
            centroids = orbitquant.codebooks.get_codebook(width, 4, 3).centroids.numpy()
            assert codebook.shape == (17,) and codes.shape == (16,)
            assert np.allclose(codes * codebook[15], centroids, atol=np.abs(centroids).max() / 100)
            assert codebook[16] == np.float32(1e-10)
        # Every matrix over one width shares one set of tables.
        shared = {
            use["auxiliaries"]["rpbh_signs"]["object"]
            for name, use in uses.items()
            if "rpbh_signs" in use.get("auxiliaries", {}) and not name.endswith("mlp/down")
        }
        assert len(shared) == 1


@pytest.mark.parametrize(
    "options, message",
    (
        ({"weight_quantizer": "lloyd_max"}, "lloyd_max weights"),
        ({"quant_method": "other"}, "not orbitquant"),
    ),
)
def test_other_packages_are_refused(stores, tmp_path, options, message):
    pytest.importorskip("orbitquant")
    base, package, _ = stores
    with pytest.raises(ValueError, match=message):
        _convert(base, package(**options), tmp_path / "model.ninfer")
