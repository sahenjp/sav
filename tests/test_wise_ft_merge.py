from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from scripts.wise_ft_merge import (
    _load_safetensors_dir,
    _resolve_key_alpha,
    merge_checkpoints,
    merge_lora_adapter,
)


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


def test_resolve_key_alpha_layer_bands_component_precedence_and_validation():
    kwargs = {
        "alpha": 0.5,
        "num_layers": 6,
        "alpha_early": 0.1,
        "alpha_mid": 0.4,
        "alpha_late": 0.9,
        "alpha_ssm": 0.0,
        "alpha_attn": 0.7,
        "alpha_mlp": 0.3,
    }

    assert _resolve_key_alpha("model.layers.0.mlp.weight", **kwargs) == 0.3
    assert _resolve_key_alpha("model.layers.1.self_attn.q_proj.weight", **kwargs) == 0.7
    assert _resolve_key_alpha("model.layers.3.mlp.weight", **kwargs) == 0.3
    assert _resolve_key_alpha("model.layers.5.mlp.weight", **kwargs) == 0.3
    assert _resolve_key_alpha("model.layers.0.linear_attn.weight", **kwargs) == 0.0

    band_only = {key: value for key, value in kwargs.items() if not key.startswith("alpha_")}
    band_only.update({"alpha_early": 0.1, "alpha_mid": 0.4, "alpha_late": 0.9})
    assert _resolve_key_alpha("model.layers.0.mlp.weight", **band_only) == 0.1
    assert _resolve_key_alpha("model.language_model.layers.0.mlp.weight", **band_only) == 0.1
    assert _resolve_key_alpha("model.layers.2.mlp.weight", **band_only) == 0.4
    assert _resolve_key_alpha("model.layers.4.mlp.weight", **band_only) == 0.9
    assert _resolve_key_alpha("model.layers.5.mlp.weight", **band_only) == 0.9
    assert _resolve_key_alpha("model.embed_tokens.weight", **band_only) == 0.5

    with pytest.raises(ValueError, match="alpha must be in"):
        _resolve_key_alpha("model.layers.0.mlp.weight", alpha=0.0, num_layers=6)
    with pytest.raises(ValueError, match="alpha_ssm must be in"):
        _resolve_key_alpha(
            "model.layers.0.linear_attn.weight",
            alpha=0.5,
            num_layers=6,
            alpha_ssm=-0.1,
        )


def test_merge_checkpoints_selective_alpha_exact_and_freezes_ssm(tmp_path):
    base_dir = tmp_path / "base"
    ft_dir = tmp_path / "finetuned"
    out_dir = tmp_path / "merged"
    keys = (
        "model.layers.0.linear_attn.weight",
        "model.layers.0.mlp.weight",
        "model.layers.1.self_attn.q_proj.weight",
        "model.layers.2.mlp.weight",
        "model.embed_tokens.weight",
    )
    base = {
        key: torch.full((2, 2), float(index + 1), dtype=torch.float32)
        for index, key in enumerate(keys)
    }
    finetuned = {key: tensor + 10.0 for key, tensor in base.items()}
    _save_checkpoint(base_dir, base)
    _save_checkpoint(ft_dir, finetuned)

    summary = merge_checkpoints(
        base_dir,
        ft_dir,
        out_dir,
        alpha=0.5,
        alpha_early=0.2,
        alpha_mid=0.4,
        alpha_late=0.8,
        alpha_ssm=0.0,
        alpha_attn=0.7,
    )

    merged = safetensors_torch.load_file(out_dir / "model.safetensors")
    expected_alphas = {
        "model.layers.0.linear_attn.weight": 0.0,
        "model.layers.0.mlp.weight": 0.2,
        "model.layers.1.self_attn.q_proj.weight": 0.7,
        "model.layers.2.mlp.weight": 0.8,
        "model.embed_tokens.weight": 0.5,
    }
    for key, expected_alpha in expected_alphas.items():
        expected = (1.0 - expected_alpha) * base[key].float() + expected_alpha * finetuned[
            key
        ].float()
        assert torch.equal(merged[key], expected), key
    assert torch.equal(merged["model.layers.0.linear_attn.weight"], base[
        "model.layers.0.linear_attn.weight"
    ])

    policy = summary["alpha_policy"]
    assert policy["num_layers"] == 3
    assert policy["alpha_ssm"] == 0.0
    summary_json = json.loads((out_dir / "wise_ft_summary.json").read_text(encoding="utf-8"))
    assert summary_json["alpha_policy"] == policy


def _save_lora_adapter(
    directory: Path,
    tensors: dict[str, torch.Tensor],
    *,
    r: int = 2,
    lora_alpha: float = 6.0,
    extra_config: dict | None = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    safetensors_torch.save_file(
        tensors,
        directory / "adapter_model.safetensors",
        metadata={"format": "pt"},
    )
    config = {"r": r, "lora_alpha": lora_alpha}
    if extra_config:
        config.update(extra_config)
    (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")


def _lora_fixture(tmp_path: Path, *, use_default_suffix: bool = False):
    base_dir = tmp_path / "base"
    adapter_dir = tmp_path / "adapter"
    target = "model.layers.0.self_attn.q_proj.weight"
    base = {
        target: torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16),
        "model.layers.0.mlp.weight": torch.tensor([[5.0, 6.0]], dtype=torch.bfloat16),
    }
    matrix_a = torch.tensor([[0.25, -0.5], [1.0, 0.75]], dtype=torch.float32)
    matrix_b = torch.tensor([[2.0, -1.0], [0.5, 1.5]], dtype=torch.float32)
    suffix_a = ".lora_A.default.weight" if use_default_suffix else ".lora_A.weight"
    suffix_b = ".lora_B.default.weight" if use_default_suffix else ".lora_B.weight"
    adapter = {
        f"base_model.model.model.layers.0.self_attn.q_proj{suffix_a}": matrix_a,
        f"base_model.model.model.layers.0.self_attn.q_proj{suffix_b}": matrix_b,
    }
    _save_checkpoint(base_dir, base)
    _save_lora_adapter(adapter_dir, adapter, r=2, lora_alpha=6.0)
    return base_dir, adapter_dir, target, base, matrix_a, matrix_b


@pytest.mark.parametrize("alpha", [1.0, 0.5])
@pytest.mark.parametrize("use_default_suffix", [False, True])
def test_merge_lora_adapter_exact_uniform_alpha(tmp_path, alpha, use_default_suffix):
    base_dir, adapter_dir, target, base, matrix_a, matrix_b = _lora_fixture(
        tmp_path,
        use_default_suffix=use_default_suffix,
    )
    out_dir = tmp_path / f"merged-{alpha}-{use_default_suffix}"

    summary = merge_lora_adapter(base_dir, adapter_dir, out_dir, alpha=alpha)

    merged = safetensors_torch.load_file(out_dir / "model.safetensors")
    expected_delta = (3.0 * alpha) * (matrix_b.float() @ matrix_a.float())
    expected_target = (base[target].float() + expected_delta).to(base[target].dtype)
    assert torch.equal(merged[target], expected_target)
    assert merged[target].dtype == base[target].dtype
    assert torch.equal(merged["model.layers.0.mlp.weight"], base["model.layers.0.mlp.weight"])
    assert summary["merged_keys"] == len(base)
    assert summary["matched_lora_modules"] == 1
    assert summary["adapted_lora_keys"] == 1
    assert summary["alpha_policy"]["alpha"] == alpha


def test_merge_lora_adapter_bin_fallback(tmp_path):
    base_dir, adapter_dir, target, base, matrix_a, matrix_b = _lora_fixture(tmp_path)
    safetensors_path = adapter_dir / "adapter_model.safetensors"
    adapter_tensors = safetensors_torch.load_file(safetensors_path)
    safetensors_path.unlink()
    torch.save(adapter_tensors, adapter_dir / "adapter_model.bin")
    out_dir = tmp_path / "merged-bin"

    merge_lora_adapter(base_dir, adapter_dir, out_dir, alpha=1.0)

    merged = safetensors_torch.load_file(out_dir / "model.safetensors")
    expected_delta = 3.0 * (matrix_b.float() @ matrix_a.float())
    expected_target = (base[target].float() + expected_delta).to(base[target].dtype)
    assert torch.equal(merged[target], expected_target)


def test_merge_lora_adapter_layerwise_alpha(tmp_path):
    base_dir, adapter_dir, target, base, matrix_a, matrix_b = _lora_fixture(tmp_path)
    out_dir = tmp_path / "merged-layerwise"

    merge_lora_adapter(base_dir, adapter_dir, out_dir, alpha=1.0, alpha_early=0.25)

    merged = safetensors_torch.load_file(out_dir / "model.safetensors")
    expected_delta = (3.0 * 0.25) * (matrix_b.float() @ matrix_a.float())
    expected_target = (base[target].float() + expected_delta).to(base[target].dtype)
    assert torch.equal(merged[target], expected_target)
    summary_json = json.loads((out_dir / "wise_ft_summary.json").read_text(encoding="utf-8"))
    assert summary_json["alpha_policy"]["alpha_early"] == 0.25
    assert summary_json["alpha_policy"]["num_layers"] == 1


def test_merge_lora_adapter_rank_alpha_pattern_and_rslora(tmp_path):
    base_dir, adapter_dir, target, base, matrix_a, matrix_b = _lora_fixture(tmp_path)
    config_path = adapter_dir / "adapter_config.json"
    adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
    adapter_config.update(
        {
            "r": 4,
            "rank_pattern": {"q_proj": 2},
            "alpha_pattern": {"q_proj": 8},
            "use_rslora": True,
        }
    )
    config_path.write_text(json.dumps(adapter_config), encoding="utf-8")
    out_dir = tmp_path / "merged-rslora"

    merge_lora_adapter(base_dir, adapter_dir, out_dir, alpha=1.0)

    merged = safetensors_torch.load_file(out_dir / "model.safetensors")
    expected_delta = (8.0 / math.sqrt(2)) * (matrix_b.float() @ matrix_a.float())
    expected_target = (base[target].float() + expected_delta).to(base[target].dtype)
    assert torch.equal(merged[target], expected_target)


def test_merge_lora_adapter_component_alpha_zero_freezes_target(tmp_path):
    base_dir, adapter_dir, target, base, _, _ = _lora_fixture(tmp_path)
    out_dir = tmp_path / "merged-frozen"

    summary = merge_lora_adapter(
        base_dir,
        adapter_dir,
        out_dir,
        alpha=1.0,
        alpha_attn=0.0,
    )

    merged = safetensors_torch.load_file(out_dir / "model.safetensors")
    assert torch.equal(merged[target], base[target])
    assert summary["adapted_lora_keys"] == 0


def test_merge_lora_adapter_unmatched_target_raises_keyerror(tmp_path):
    base_dir = tmp_path / "base"
    adapter_dir = tmp_path / "adapter"
    _save_checkpoint(
        base_dir,
        {"model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2, dtype=torch.float32)},
    )
    matrix = torch.ones(2, 2, dtype=torch.float32)
    _save_lora_adapter(
        adapter_dir,
        {
            "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight": matrix,
            "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight": matrix.clone(),
        },
    )

    with pytest.raises(KeyError, match="v_proj.weight"):
        merge_lora_adapter(base_dir, adapter_dir, tmp_path / "merged")


def test_cli_rejects_finetuned_and_lora_adapter_together_or_neither(tmp_path):
    base_args = [
        sys.executable,
        "scripts/wise_ft_merge.py",
        "--base",
        str(tmp_path / "base"),
        "--output-dir",
        str(tmp_path / "out"),
    ]
    common = {
        "cwd": Path(__file__).resolve().parents[1],
        "text": True,
        "capture_output": True,
        "timeout": 60,
    }

    neither = subprocess.run(base_args, check=False, **common)
    assert neither.returncode != 0
    assert "--finetuned" in neither.stderr
    assert "--lora-adapter" in neither.stderr

    both = subprocess.run(
        base_args + ["--finetuned", str(tmp_path / "ft"), "--lora-adapter", str(tmp_path / "ad")],
        check=False,
        **common,
    )
    assert both.returncode != 0
    assert "not allowed with argument" in both.stderr


@pytest.mark.parametrize("cli_alpha,expected_alpha", [("0.5", 0.5), (None, 1.0)])
def test_cli_lora_adapter_smoke(tmp_path, cli_alpha, expected_alpha):
    base_dir, adapter_dir, target, base, matrix_a, matrix_b = _lora_fixture(tmp_path)
    out_dir = tmp_path / "merged-cli"
    alpha_args = [] if cli_alpha is None else ["--alpha", cli_alpha]

    result = subprocess.run(
        [
            sys.executable,
            "scripts/wise_ft_merge.py",
            "--base",
            str(base_dir),
            "--lora-adapter",
            str(adapter_dir),
            *alpha_args,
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
    expected_delta = (3.0 * expected_alpha) * (matrix_b.float() @ matrix_a.float())
    expected_target = (base[target].float() + expected_delta).to(base[target].dtype)
    assert torch.equal(merged[target], expected_target)
    summary_json = json.loads((out_dir / "wise_ft_summary.json").read_text(encoding="utf-8"))
    assert summary_json["lora_adapter"] == str(adapter_dir)
    assert summary_json["alpha_policy"]["alpha"] == expected_alpha


def test_cli_finetuned_default_alpha_remains_backward_compatible(tmp_path):
    base_dir = tmp_path / "base-default"
    ft_dir = tmp_path / "ft-default"
    out_dir = tmp_path / "merged-default"
    _save_checkpoint(base_dir, {"weight": torch.tensor([0.0, 10.0], dtype=torch.float32)})
    _save_checkpoint(ft_dir, {"weight": torch.tensor([10.0, 20.0], dtype=torch.float32)})

    result = subprocess.run(
        [
            sys.executable,
            "scripts/wise_ft_merge.py",
            "--base",
            str(base_dir),
            "--finetuned",
            str(ft_dir),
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
    assert torch.equal(merged["weight"], torch.tensor([4.0, 14.0], dtype=torch.float32))
    summary_json = json.loads((out_dir / "wise_ft_summary.json").read_text(encoding="utf-8"))
    assert summary_json["alpha"] == 0.4


def test_merge_lora_adapter_metadata_base_config_adapter_tokenizer(tmp_path):
    base_dir, adapter_dir, _, _, _, _ = _lora_fixture(tmp_path)
    (base_dir / "config.json").write_text('{"model_type": "base"}', encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text('{"source": "base"}', encoding="utf-8")
    (adapter_dir / "config.json").write_text('{"model_type": "adapter"}', encoding="utf-8")
    (adapter_dir / "tokenizer_config.json").write_text('{"source": "adapter"}', encoding="utf-8")
    out_dir = tmp_path / "merged-metadata"

    merge_lora_adapter(base_dir, adapter_dir, out_dir)

    assert json.loads((out_dir / "config.json").read_text(encoding="utf-8")) == {
        "model_type": "base"
    }
    assert json.loads((out_dir / "tokenizer_config.json").read_text(encoding="utf-8")) == {
        "source": "adapter"
    }
    assert not (out_dir / "adapter_config.json").exists()
