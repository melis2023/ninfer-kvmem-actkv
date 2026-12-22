from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tools.convert.openuncensored_lora import convert
from tools.convert.sources.gguf import GGUFFile


def test_nano_writer_sites(tmp_path: Path) -> None:
    source, out = tmp_path / "edit.safetensors", tmp_path / "nano.gguf"
    tensors = {}
    for i in range(8, 36):
        tensors[f"B.{i}"] = torch.eye(3072, 3).roll(i, 0)
        tensors[f"s.{i}"] = torch.tensor([1.15])
    save_file(tensors, source)
    convert("nemochonk_nano", source, out)
    with GGUFFile(out) as gguf:
        assert gguf.kv["adapter.type"] == "ninfer.direction"
        assert gguf.kv["general.architecture"] == "nemochonk_nano"
        assert len(gguf.tensors) == 2 * (28 + 22)
        assert "blk.11.ffn_output.basis" not in gguf.tensors
        np.testing.assert_array_equal(gguf.read_direct("blk.11.attn_output.basis"),
                                      tensors["B.11"].numpy())
        np.testing.assert_array_equal(gguf.read_direct("blk.12.ffn_output.strength"),
                                      np.full(3, 1.15, dtype=np.float32))


def test_qwen_must_share_the_expert_edit(tmp_path: Path) -> None:
    source, out = tmp_path / "edit.safetensors", tmp_path / "qwen.gguf"
    tensors = {}
    for role in ("linear_attn.out_proj.weight", "mlp.shared_expert.down_proj.weight",
                 "mlp.experts.down_proj"):
        key = f"model.language_model.layers.8.{role}"
        tensors[key + ".B"] = torch.eye(2048, 2)
        tensors[key + ".s"] = torch.tensor(1.0 if role == "mlp.experts.down_proj" else 1.5)
    save_file(tensors, source)
    with pytest.raises(ValueError, match="shared and routed edits differ"):
        convert("qwen4_35b", source, out)
    assert not out.exists()


def test_inkling_refuses_a_nonorthogonal_basis(tmp_path: Path) -> None:
    source, out = tmp_path / "edit.pt", tmp_path / "inkling.gguf"
    basis = torch.eye(2304, 2)
    basis[:, 1] = basis[:, 0]
    torch.save({"Q": basis, "s_mlp": torch.zeros(24),
                "s_attn": torch.cat((torch.zeros(4), torch.ones(20)))}, source)
    with pytest.raises(ValueError, match="invalid directions"):
        convert("inkling2_mini", source, out)
