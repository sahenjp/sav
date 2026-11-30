from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from scripts.wise_ft_merge import _load_safetensors_dir, merge_checkpoints


def _save_checkpoint(directory: Path, tensors: dict[str, torch.Tensor]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    safetensors_torch.save_file(tensors, directory / "model.safetensors", metadata={"format": "pt"})


def test_load_safetensors_dir_single_file(tmp_path):
    expected = {
        "model.layers.0.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "lm_head.weight": torch.tensor([[1.5, 2.5]], dtype=torch.bfloat16),
    }
    _save_checkpoint(tmp_path, expected)

    loaded = _load_safetensors_dir(tmp_path)

    assert sorted(loaded) == sorted(expected)
    for key, tensor in expected.items():
        assert loaded[key].dtype == tensor.dtype
        assert torch.equal(loaded[key], tensor)


def test_load_safetensors_dir_sharded_index(tmp_path):
    first = {"model.embed.weight": torch.tensor([[1.0, 2.0]], dtype=torch.float32)}
    second = {"model.layers.0.weight": torch.tensor([[3.0, 4.0]], dtype=torch.float32)}
    first_name = "model.safetensors-00001-of-00002.safetensors"
    second_name = "model.safetensors-00002-of-00002.safetensors"
    safetensors_torch.save_file(first, tmp_path / first_name, metadata={"format": "pt"})
    safetensors_torch.save_file(second, tmp_path / second_name, metadata={"format": "pt"})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 16},
                "weight_map": {
                    "model.embed.weight": first_name,
                    "model.layers.0.weight": second_name,
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = _load_safetensors_dir(tmp_path)

    assert sorted(loaded) == ["model.embed.weight", "model.layers.0.weight"]
    assert torch.equal(loaded["model.embed.weight"], first["model.embed.weight"])
    assert torch.equal(loaded["model.layers.0.weight"], second["model.layers.0.weight"])


def test_merge_checkpoints_exact_interpolation_and_dtype_preservation(tmp_path):
    base_dir = tmp_path / "base"
    ft_dir = tmp_path / "finetuned"
    out_dir = tmp_path / "merged"
    base = {
        "bf16.weight": torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
        "fp32.weight": torch.tensor([10.0, 20.0], dtype=torch.float32),
    }
    finetuned = {
        "bf16.weight": torch.tensor([3.0, 4.0], dtype=torch.bfloat16),
        "fp32.weight": torch.tensor([14.0, 30.0], dtype=torch.float32),
    }
    _save_checkpoint(base_dir, base)
    _save_checkpoint(ft_dir, finetuned)
    alpha = 0.25

    summary = merge_checkpoints(base_dir, ft_dir, out_dir, alpha=alpha)

    merged = safetensors_torch.load_file(out_dir / "model.safetensors")
    assert summary["merged_keys"] == len(finetuned)
    for key, finetuned_tensor in finetuned.items():
        expected = ((1.0 - alpha) * base[key].float() + alpha * finetuned_tensor.float()).to(
            finetuned_tensor.dtype
        )
        assert merged[key].dtype == finetuned_tensor.dtype
        assert torch.equal(merged[key], expected)


def test_merge_checkpoints_tied_lm_head_identical_is_omitted(tmp_path):
    base_dir = tmp_path / "base"
    ft_dir = tmp_path / "finetuned"
    out_dir = tmp_path / "merged"
    embed_key = "model.language_model.embed_tokens.weight"
    base_embed = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    finetuned_embed = torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.float32)
    _save_checkpoint(base_dir, {embed_key: base_embed})
    _save_checkpoint(
        ft_dir,
        {
            embed_key: finetuned_embed,
            "lm_head.weight": finetuned_embed.clone(),
        },
    )
    tied_config = {"tie_word_embeddings": True}
    (base_dir / "config.json").write_text(
        json.dumps(tied_config),
        encoding="utf-8",
    )
    (ft_dir / "config.json").write_text(
        json.dumps(tied_config),
        encoding="utf-8",
    )

    summary = merge_checkpoints(base_dir, ft_dir, out_dir, alpha=0.5)

    merged = safetensors_torch.load_file(out_dir / "model.safetensors")
    assert sorted(merged) == [embed_key]
    assert summary["merged_keys"] == 1
    expected_embed = 0.5 * base_embed + 0.5 * finetuned_embed
    assert torch.equal(merged[embed_key], expected_embed)
    output_config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert output_config["tie_word_embeddings"] is True


def test_merge_checkpoints_tied_lm_head_different_interpolates_against_embedding(tmp_path):
    base_dir = tmp_path / "base"
    ft_dir = tmp_path / "finetuned"
    out_dir = tmp_path / "merged"
    embed_key = "model.language_model.embed_tokens.weight"
    base_embed = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    finetuned_embed = torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.float32)
    finetuned_lm_head = torch.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=torch.float32)
    _save_checkpoint(base_dir, {embed_key: base_embed})
    _save_checkpoint(
        ft_dir,
        {
            embed_key: finetuned_embed,
            "lm_head.weight": finetuned_lm_head,
        },
    )
    (base_dir / "config.json").write_text(
        json.dumps({"text_config": {"tie_word_embeddings": True}}),
        encoding="utf-8",
    )
    (ft_dir / "config.json").write_text(
        json.dumps(
            {
                "tie_word_embeddings": True,
                "text_config": {"tie_word_embeddings": True},
            }
        ),
        encoding="utf-8",
    )

    merge_checkpoints(base_dir, ft_dir, out_dir, alpha=0.5)

    merged = safetensors_torch.load_file(out_dir / "model.safetensors")
    assert set(merged) == {embed_key, "lm_head.weight"}
    expected_embed = 0.5 * base_embed + 0.5 * finetuned_embed
    expected_lm_head = 0.5 * base_embed + 0.5 * finetuned_lm_head
    assert torch.equal(merged[embed_key], expected_embed)
    assert torch.equal(merged["lm_head.weight"], expected_lm_head)
    output_config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert output_config["tie_word_embeddings"] is False
    assert output_config["text_config"]["tie_word_embeddings"] is False


def test_merge_checkpoints_missing_lm_head_errors_when_embeddings_untied(tmp_path):
    base_dir = tmp_path / "base"
    ft_dir = tmp_path / "finetuned"
    embed_key = "model.language_model.embed_tokens.weight"
    base_embed = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    finetuned_embed = torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.float32)
    _save_checkpoint(base_dir, {embed_key: base_embed})
    _save_checkpoint(
        ft_dir,
        {
            embed_key: finetuned_embed,
            "lm_head.weight": finetuned_embed.clone(),
        },
    )
    (base_dir / "config.json").write_text(
        json.dumps({"tie_word_embeddings": False}),
        encoding="utf-8",
    )

    with pytest.raises(KeyError, match="lm_head.weight"):
        merge_checkpoints(base_dir, ft_dir, tmp_path / "merged", alpha=0.5)


def test_merge_checkpoints_shape_mismatch_errors(tmp_path):
    base_dir = tmp_path / "base"
    ft_dir = tmp_path / "finetuned"
    _save_checkpoint(base_dir, {"weight": torch.zeros(2, dtype=torch.float32)})
    _save_checkpoint(ft_dir, {"weight": torch.zeros(3, dtype=torch.float32)})

    with pytest.raises(ValueError, match="shape mismatch"):
        merge_checkpoints(base_dir, ft_dir, tmp_path / "merged", alpha=0.5)


def test_merge_checkpoints_missing_base_key_errors(tmp_path):
    base_dir = tmp_path / "base"
    ft_dir = tmp_path / "finetuned"
    _save_checkpoint(base_dir, {"present.weight": torch.zeros(2, dtype=torch.float32)})
    _save_checkpoint(
        ft_dir,
        {
            "present.weight": torch.ones(2, dtype=torch.float32),
            "new.weight": torch.ones(2, dtype=torch.float32),
        },
    )

    with pytest.raises(KeyError, match="new.weight"):
        merge_checkpoints(base_dir, ft_dir, tmp_path / "merged", alpha=0.5)


def test_merge_checkpoints_copies_metadata_but_not_stale_calibration(tmp_path):
    base_dir = tmp_path / "base"
    ft_dir = tmp_path / "finetuned"
    out_dir = tmp_path / "merged"
    tensor = {"weight": torch.tensor([1.0], dtype=torch.float32)}
    _save_checkpoint(base_dir, tensor)
    _save_checkpoint(ft_dir, tensor)
    for filename in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    ):
        (ft_dir / filename).write_text("metadata", encoding="utf-8")
    (ft_dir / "calibration.json").write_text('{"temperatures": {"noul": 2.0}}', encoding="utf-8")

    merge_checkpoints(base_dir, ft_dir, out_dir, alpha=0.5)

    for filename in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    ):
        assert (out_dir / filename).read_text(encoding="utf-8") == "metadata"
    assert not (out_dir / "calibration.json").exists()


def test_merge_checkpoints_removes_stale_output_artifacts_on_rerun(tmp_path):
    base_dir = tmp_path / "base"
    ft_dir = tmp_path / "finetuned"
    out_dir = tmp_path / "merged"
    tensor = {"weight": torch.tensor([1.0], dtype=torch.float32)}
    _save_checkpoint(base_dir, tensor)
    _save_checkpoint(ft_dir, tensor)

    merge_checkpoints(base_dir, ft_dir, out_dir, alpha=0.5)
    stale_filenames = (
        "calibration.json",
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
    )
    for filename in stale_filenames:
        (out_dir / filename).write_text("stale", encoding="utf-8")

    merge_checkpoints(base_dir, ft_dir, out_dir, alpha=0.5)

    for filename in stale_filenames:
        assert not (out_dir / filename).exists()
    merged = safetensors_torch.load_file(out_dir / "model.safetensors")
    assert torch.equal(merged["weight"], tensor["weight"])


def test_cli_smoke_merges_without_val_dataset(tmp_path):
    base_dir = tmp_path / "base"
    ft_dir = tmp_path / "finetuned"
    out_dir = tmp_path / "merged"
    _save_checkpoint(base_dir, {"weight": torch.tensor([0.0, 2.0], dtype=torch.float32)})
    _save_checkpoint(ft_dir, {"weight": torch.tensor([2.0, 4.0], dtype=torch.float32)})
    (ft_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    (ft_dir / "tokenizer_config.json").write_text('{"tokenizer_class": "Stub"}', encoding="utf-8")
    (ft_dir / "calibration.json").write_text('{"stale": true}', encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/wise_ft_merge.py",
            "--base",
            str(base_dir),
            "--finetuned",
            str(ft_dir),
            "--alpha",
            "0.5",
            "--output-dir",
            str(out_dir),
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr + result.stdout
    merged = safetensors_torch.load_file(out_dir / "model.safetensors")
    assert torch.equal(merged["weight"], torch.tensor([1.0, 3.0], dtype=torch.float32))
    assert json.loads((out_dir / "config.json").read_text(encoding="utf-8"))["model_type"] == "qwen2"
    assert json.loads((out_dir / "tokenizer_config.json").read_text(encoding="utf-8"))[
        "tokenizer_class"
    ] == "Stub"
    assert not (out_dir / "calibration.json").exists()
