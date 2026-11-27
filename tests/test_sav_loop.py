"""Unit tests for SavLoop architecture components and per-bucket calibration."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from sav.engine.base import DecisionEngine, option_count_bucket
from sav.engine.mock_engine import MockDecisionEngine
from sav.loop_model import (
    AdaptiveStopper,
    DepthLoRALinear,
    SavLoopConfig,
    SavLoopModel,
    SlidingWindowDepthAttention,
)
from sav.schema import SystemOneRequest
from train.train_sav_loop import _evaluate_loop_val


def test_option_count_bucket_grouping() -> None:
    assert option_count_bucket("noul", 2) == "noul:2"
    assert option_count_bucket("choice", 2) == "choice:2"
    assert option_count_bucket("choice", 4) == "choice:3-5"
    assert option_count_bucket("choice", 8) == "choice:6-10"
    assert option_count_bucket("choice", 12) == "choice:11+"
    assert option_count_bucket("score", 5) == "score:2-5"
    assert option_count_bucket("score", 7) == "score:6+"


def test_per_bucket_calibration_loading(tmp_path: Path) -> None:
    calib = {
        "temperatures": {"noul": 1.1, "choice": 1.2, "score": 0.8},
        "bucket_temperatures": {"choice:3-5": 0.9, "choice:11+": 1.8},
    }
    (tmp_path / "calibration.json").write_text(json.dumps(calib), encoding="utf-8")

    engine = MockDecisionEngine()
    engine.load_calibration_if_present(str(tmp_path))
    req = SystemOneRequest(
        state="hello",
        questions={"q": {"type": "choice", "instructions": "pick", "criteria": ["a", "b", "c"]}},
    )
    assert engine.temperature_for(req, "choice", 3) == 0.9
    assert engine.temperature_for(req, "choice", 12) == 1.8
    # Unlisted bucket falls back cleanly to primitive temperature
    assert engine.temperature_for(req, "choice", 7) == 1.2
    # Explicit request temperature overrides calibration
    req_override = req.model_copy(update={"temperature": 0.5})
    assert engine.temperature_for(req_override, "choice", 3) == 0.5
    assert isinstance(engine, DecisionEngine)


def test_depth_lora_linear_zero_init_and_step_specialization() -> None:
    base = torch.nn.Linear(32, 16, bias=False)
    mod = DepthLoRALinear(base, max_loops=3, rank=4, alpha=4.0)
    x = torch.randn(2, 5, 32)
    # Zero-initialized B guarantees step 0..2 match base projection exactly at init
    for step in range(3):
        mod.active_step = step
        assert torch.allclose(mod(x), base(x), atol=1e-6)

    # Perturbing step 1 only changes step 1 output, keeping step 0 intact
    with torch.no_grad():
        mod.lora_b[1].fill_(0.5)
    mod.active_step = 0
    assert torch.allclose(mod(x), base(x), atol=1e-6)
    mod.active_step = 1
    assert not torch.allclose(mod(x), base(x), atol=1e-4)


def test_sliding_window_depth_attention_and_stopper() -> None:
    attn = SlidingWindowDepthAttention(hidden_size=32, max_loops=4, window=3)
    h0 = torch.randn(1, 6, 32)
    h1 = torch.randn(1, 6, 32)
    h2 = torch.randn(1, 6, 32)
    h3 = torch.randn(1, 6, 32)
    out = attn([h0, h1, h2, h3], step=2)
    assert out.shape == (1, 6, 32)
    assert torch.isfinite(out).all()

    stopper = AdaptiveStopper(hidden_size=32)
    s_logit = stopper(torch.randn(32), torch.tensor([1.5, -0.5, 0.2]), step_frac=0.5)
    assert s_logit.ndim == 0
    assert torch.isfinite(s_logit)


def test_adaptive_calibration_disables_stopping_when_every_threshold_misses():
    model = SimpleNamespace(
        eval=lambda: None,
        train=lambda: None,
        forward_steps=lambda *_args, **_kwargs: {
            "step_logits": [torch.tensor([4.0, 0.0]), torch.tensor([0.0, 4.0])],
            "stop_logits": [torch.tensor(9.0), torch.tensor(9.0)],
        },
    )
    row = SimpleNamespace(input_ids=[0], candidate_ids=[0, 1], hard_index=1, kind="noul")

    result = _evaluate_loop_val(model, [row], "cpu", num_loops=2)

    assert result["adaptive"]["threshold"] is None
    assert result["adaptive"]["accuracy"] == 1.0
    assert result["adaptive"]["avg_steps"] == 2.0


def _tiny_qwen35_text_config() -> Qwen3_5TextConfig:
    return Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["full_attention", "linear_attention", "full_attention", "linear_attention"],
        max_position_embeddings=64,
        use_cache=False,
    )


def _tiny_sav_loop_model(seed: int = 0) -> SavLoopModel:
    torch.manual_seed(seed)
    text_cfg = _tiny_qwen35_text_config()
    text_model = Qwen3_5TextModel(text_cfg)
    cfg = SavLoopConfig(
        vocab_size=64,
        hidden_size=32,
        num_unique_layers=4,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        max_loops=3,
        default_eval_loops=3,
        depth_lora_rank=2,
        depth_lora_alpha=2.0,
        depth_attn_window=2,
        text_config=text_cfg.to_dict(),
    )
    return SavLoopModel(cfg, text_model)


def _give_each_depth_lora_step_a_distinct_effect(model: SavLoopModel) -> None:
    torch.manual_seed(123)
    with torch.no_grad():
        for mod in model._depth_lora_modules:
            for lora_b in mod.lora_b:
                lora_b.normal_(0.0, 0.02)


def test_tiny_qwen35_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = _tiny_sav_loop_model()
    input_ids = torch.tensor([[3, 8, 11, 4, 9, 2]])
    candidate_ids = torch.arange(5)

    model.eval()
    with torch.no_grad():
        expected = model.forward_steps(input_ids, candidate_ids, num_loops=2)

    model.save_pretrained(tmp_path)
    restored = SavLoopModel.from_pretrained(tmp_path, dtype=torch.float32)
    restored.eval()
    with torch.no_grad():
        actual = restored.forward_steps(input_ids, candidate_ids, num_loops=2)

    assert torch.allclose(actual["logits"], expected["logits"], atol=1e-6)
    assert actual["steps_executed"] == expected["steps_executed"] == 2
    assert len(actual["step_logits"]) == len(expected["step_logits"]) == 2

    reduced = SavLoopModel.from_pretrained(tmp_path, dtype=torch.bfloat16)
    assert reduced.embed_tokens.weight.dtype == torch.bfloat16
    torch.testing.assert_close(reduced.loop_gate_logits, model.loop_gate_logits, rtol=0, atol=0)
    torch.testing.assert_close(reduced.stopper.net[0].weight, model.stopper.net[0].weight, rtol=0, atol=0)


def _checkpointed_step_logits_loss(
    model: SavLoopModel,
    input_ids: torch.Tensor,
    candidate_ids: torch.Tensor,
    num_loops: int,
    checkpointing: bool,
) -> torch.Tensor:
    model.train()
    model.set_gradient_checkpointing(checkpointing)
    output = model.forward_steps(input_ids, candidate_ids, num_loops=num_loops, return_all_steps=True)
    loss = sum(step_logits.square().sum() for step_logits in output["step_logits"])
    if checkpointing:
        with torch.no_grad():
            model.eval()
            model.forward_steps(input_ids, candidate_ids, num_loops=1, return_all_steps=False)
            model.train()
    loss.backward()
    return loss.detach()


def test_core_gradient_checkpointing_matches_noncheckpointed_across_depths() -> None:
    input_ids = torch.tensor([[3, 8, 11, 4, 9, 2]])
    candidate_ids = torch.arange(5)

    for num_loops in (2, 3):
        reference = _tiny_sav_loop_model()
        _give_each_depth_lora_step_a_distinct_effect(reference)
        checkpointed = copy.deepcopy(reference)

        reference_loss = _checkpointed_step_logits_loss(
            reference, input_ids, candidate_ids, num_loops, checkpointing=False
        )
        checkpointed_loss = _checkpointed_step_logits_loss(
            checkpointed, input_ids, candidate_ids, num_loops, checkpointing=True
        )

        assert torch.allclose(checkpointed_loss, reference_loss, atol=1e-7, rtol=0.0)
        reference_params = dict(reference.named_parameters())
        checkpointed_params = dict(checkpointed.named_parameters())
        assert reference_params.keys() == checkpointed_params.keys()
        for name, reference_param in reference_params.items():
            checkpointed_param = checkpointed_params[name]
            assert (reference_param.grad is None) == (checkpointed_param.grad is None), name
            if reference_param.grad is not None:
                assert torch.allclose(
                    checkpointed_param.grad,
                    reference_param.grad,
                    atol=2e-6,
                    rtol=1e-5,
                ), f"{name} max diff={(checkpointed_param.grad - reference_param.grad).abs().max().item()}"
