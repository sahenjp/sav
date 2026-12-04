import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from sav.engine.base import DecisionEngine
from sav.engine.mock_engine import MockDecisionEngine, MockTokenizer
from sav.engine.torch_engine import (
    TorchDecisionEngine,
    resolve_4bit_compute_dtype,
    resolve_torch_device_and_dtype,
)
from sav.schema import SystemOneRequest


class _FakeMps:
    def __init__(self, available: bool):
        self._available = available

    def is_available(self) -> bool:
        return self._available


class _FakeBackends:
    def __init__(self, mps_available: bool):
        self.mps = _FakeMps(mps_available)


class _FakeCuda:
    def __init__(self, available: bool, bf16_supported: bool):
        self._available = available
        self._bf16_supported = bf16_supported

    def is_available(self) -> bool:
        return self._available

    def is_bf16_supported(self) -> bool:
        return self._bf16_supported


class FakeDevice:
    def __init__(self, spec: str):
        self.spec = spec
        self.type = spec.split(":")[0]

    def __repr__(self) -> str:
        return f"FakeDevice({self.spec!r})"

    def __eq__(self, other) -> bool:
        return isinstance(other, FakeDevice) and other.spec == self.spec


class FakeTorch:
    """Minimal torch stand-in exposing only the surface the resolver touches."""

    def __init__(self, *, cuda_available: bool = False, bf16_supported: bool = False, mps_available: bool = False):
        self.cuda = _FakeCuda(cuda_available, bf16_supported)
        self.backends = _FakeBackends(mps_available)
        self.bfloat16 = "torch.bfloat16"
        self.float16 = "torch.float16"
        self.float32 = "torch.float32"

    def device(self, spec: str) -> FakeDevice:
        return FakeDevice(spec)


def test_resolve_auto_cuda_bf16():
    torch = FakeTorch(cuda_available=True, bf16_supported=True)
    assert resolve_torch_device_and_dtype(torch, "auto", "auto") == (FakeDevice("cuda"), "torch.bfloat16")
    assert resolve_torch_device_and_dtype(torch, "auto", None) == (FakeDevice("cuda"), None)


def test_resolve_auto_cuda_fp16_only():
    torch = FakeTorch(cuda_available=True, bf16_supported=False)
    assert resolve_torch_device_and_dtype(torch, "auto", "auto") == (FakeDevice("cuda"), "torch.float16")


def test_resolve_auto_apple_silicon_mps():
    torch = FakeTorch(mps_available=True)
    assert resolve_torch_device_and_dtype(torch, "auto", "auto") == (FakeDevice("mps"), "torch.float16")


def test_resolve_auto_cpu_fallback():
    torch = FakeTorch()
    assert resolve_torch_device_and_dtype(torch, "auto", "auto") == (FakeDevice("cpu"), "torch.float32")


def test_resolve_backward_compatible_none_device():
    torch = FakeTorch(cuda_available=True)
    assert resolve_torch_device_and_dtype(torch, None, None) == (None, None)
    assert resolve_torch_device_and_dtype(torch, "", None) == (None, None)
    assert resolve_torch_device_and_dtype(torch, None, "auto") == (None, "torch.float32")


def test_resolve_explicit_device_and_dtype_strings():
    torch = FakeTorch(cuda_available=True, bf16_supported=True)
    assert resolve_torch_device_and_dtype(torch, "cpu", "auto") == (FakeDevice("cpu"), "torch.float32")
    assert resolve_torch_device_and_dtype(torch, "cuda:1", "auto") == (FakeDevice("cuda:1"), "torch.bfloat16")
    assert resolve_torch_device_and_dtype(torch, "mps", None) == (FakeDevice("mps"), None)
    assert resolve_torch_device_and_dtype(torch, "cpu", "bfloat16") == (FakeDevice("cpu"), "torch.bfloat16")
    assert resolve_torch_device_and_dtype(torch, "cpu", "float32") == (FakeDevice("cpu"), "torch.float32")


def test_resolve_4bit_compute_dtype_follows_auto_dtype_policy():
    # bf16-capable CUDA (sm_80+ / ROCm) keeps bfloat16 compute.
    bf16_cuda = FakeTorch(cuda_available=True, bf16_supported=True)
    assert resolve_4bit_compute_dtype(bf16_cuda, "cuda", None) == "torch.bfloat16"
    # Older CUDA and MPS fall back to float16 instead of hardcoding fp16 everywhere.
    fp16_cuda = FakeTorch(cuda_available=True, bf16_supported=False)
    assert resolve_4bit_compute_dtype(fp16_cuda, "cuda", None) == "torch.float16"
    mps = FakeTorch(mps_available=True)
    assert resolve_4bit_compute_dtype(mps, "mps", None) == "torch.float16"
    # An explicit --dtype always wins over the auto policy.
    assert resolve_4bit_compute_dtype(bf16_cuda, "cuda", "torch.float32") == "torch.float32"
    assert resolve_4bit_compute_dtype(fp16_cuda, "cuda", "torch.bfloat16") == "torch.bfloat16"


def test_resolve_with_real_torch_keeps_none_backward_compatible():
    torch = pytest.importorskip("torch")
    device, dtype = resolve_torch_device_and_dtype(torch, None, None)
    assert device is None and dtype is None
    device, dtype = resolve_torch_device_and_dtype(torch, "cpu", None)
    assert device == torch.device("cpu") and dtype is None


def test_resolve_auto_with_real_torch_picks_available_backend():
    torch = pytest.importorskip("torch")
    device, dtype = resolve_torch_device_and_dtype(torch, "auto", "auto")
    assert device.type in ("cuda", "mps", "cpu")
    if device.type == "cuda":
        assert dtype in (torch.bfloat16, torch.float16)
    elif device.type == "mps":
        assert dtype == torch.float16
    else:
        assert dtype == torch.float32


def _multi_question_request() -> SystemOneRequest:
    return SystemOneRequest(
        state={"text": "some shared context for the questions"},
        questions={
            "n": {"type": "noul", "instructions": "Is it correct?"},
            "c": {
                "type": "choice",
                "instructions": "Pick the single best matching option from the list below.",
                "criteria": {"red": "Red", "blue": "Blue"},
            },
            "s": {"type": "score", "instructions": "Rate quality.", "criteria": {"0": "bad", "1": "good", "2": "great"}},
        },
        repeat_mode="never",
    )


def _tiny_torch_engine():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=1024,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = Qwen2ForCausalLM(config).eval()

    engine = object.__new__(TorchDecisionEngine)
    engine.torch = torch
    engine.device = torch.device("cpu")
    engine.attention_mode = "causal"
    engine.max_batch_size = 8
    engine.model = model
    engine.decoder = model.model
    engine.lm_head = model.lm_head
    DecisionEngine.__init__(
        engine,
        MockTokenizer(),
        attention_mode="causal",
        max_row_tokens=32768,
        twice_max_tokens=2048,
    )
    return engine


def _register_call_counter(engine, counter):
    def _count(_module, _args):
        counter["calls"] += 1

    return engine.decoder.register_forward_pre_hook(_count)


def test_candidate_logits_batch_uses_single_forward_and_matches_sequential():
    engine = _tiny_torch_engine()
    rows, _ = engine.layout.compile_request(_multi_question_request())
    assert len(rows) > 1
    assert len({len(row.input_ids) for row in rows}) > 1

    counter = {"calls": 0}
    handle = _register_call_counter(engine, counter)
    try:
        sequential = [list(engine._candidate_logits(row)) for row in rows]
        assert counter["calls"] == len(rows)

        counter["calls"] = 0
        batched = engine._candidate_logits_batch(rows)
        assert counter["calls"] == 1
        for seq_logits, batch_logits in zip(sequential, batched, strict=True):
            assert batch_logits == pytest.approx(seq_logits, abs=1e-4)
    finally:
        handle.remove()


def test_candidate_logits_batch_delegates_for_single_row_and_bidirectional_mode():
    engine = _tiny_torch_engine()
    rows, _ = engine.layout.compile_request(_multi_question_request())

    counter = {"calls": 0}
    handle = _register_call_counter(engine, counter)
    try:
        single = engine._candidate_logits_batch([rows[0]])
        assert counter["calls"] == 1
        assert single[0] == pytest.approx(list(engine._candidate_logits(rows[0])), abs=1e-4)

        counter["calls"] = 0
        engine.attention_mode = "bidirectional_prompt"
        bidirectional = engine._candidate_logits_batch(rows)
        assert counter["calls"] == len(rows)
        for row, logits in zip(rows, bidirectional, strict=True):
            assert logits == pytest.approx(list(engine._candidate_logits(row)), abs=1e-4)
    finally:
        handle.remove()


def _oom_error(torch):
    """An out-of-memory exception for the installed torch version."""
    oom_cls = getattr(torch, "OutOfMemoryError", RuntimeError)
    return oom_cls("CUDA out of memory: Tried to allocate 2.00 GiB")


def _register_oom_hook(engine, error):
    def raise_oom(_module, args, kwargs):
        input_ids = args[0] if args else kwargs.get("input_ids")
        if input_ids is not None and int(input_ids.shape[0]) > 1:
            raise error

    return engine.decoder.register_forward_pre_hook(raise_oom, with_kwargs=True)


def test_candidate_logits_batch_chunks_large_requests_with_exact_parity():
    engine = _tiny_torch_engine()
    engine.max_batch_size = 2
    rows, _ = engine.layout.compile_request(_multi_question_request())
    assert len(rows) == 3

    counter = {"calls": 0}
    handle = _register_call_counter(engine, counter)
    try:
        sequential = [list(engine._candidate_logits(row)) for row in rows]
        assert counter["calls"] == len(rows)

        counter["calls"] = 0
        chunked = engine._candidate_logits_batch(rows)
        # 3 rows with max_batch_size=2 -> one batched chunk + one single row.
        assert counter["calls"] == 2
        for seq_logits, chunk_logits in zip(sequential, chunked, strict=True):
            assert chunk_logits == pytest.approx(seq_logits, abs=1e-4)
    finally:
        handle.remove()


def test_candidate_logits_batch_oom_falls_back_to_sequential_with_exact_parity():
    engine = _tiny_torch_engine()
    torch = engine.torch
    rows, _ = engine.layout.compile_request(_multi_question_request())

    sequential = [list(engine._candidate_logits(row)) for row in rows]

    handle = _register_oom_hook(engine, _oom_error(torch))
    try:
        recovered = engine._candidate_logits_batch(rows)
    finally:
        handle.remove()
    for seq_logits, batch_logits in zip(sequential, recovered, strict=True):
        assert batch_logits == pytest.approx(seq_logits, abs=1e-4)


def test_candidate_logits_batch_runtime_error_oom_message_also_falls_back():
    engine = _tiny_torch_engine()
    rows, _ = engine.layout.compile_request(_multi_question_request())

    sequential = [list(engine._candidate_logits(row)) for row in rows]

    handle = _register_oom_hook(engine, RuntimeError(" HIP out of memory "))
    try:
        recovered = engine._candidate_logits_batch(rows)
    finally:
        handle.remove()
    for seq_logits, batch_logits in zip(sequential, recovered, strict=True):
        assert batch_logits == pytest.approx(seq_logits, abs=1e-4)


def test_candidate_logits_batch_non_oom_errors_propagate():
    engine = _tiny_torch_engine()
    rows, _ = engine.layout.compile_request(_multi_question_request())

    handle = _register_oom_hook(engine, RuntimeError("some unrelated kernel failure"))
    try:
        with pytest.raises(RuntimeError, match="some unrelated kernel failure"):
            engine._candidate_logits_batch(rows)
    finally:
        handle.remove()


class RecordingEngine(MockDecisionEngine):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.batch_calls: list[list[str]] = []

    def _candidate_logits_batch(self, rows):
        self.batch_calls.append([row.question_id for row in rows])
        return super()._candidate_logits_batch(rows)


def test_decide_routes_multi_question_through_batch_hook():
    engine = RecordingEngine()
    response = engine.decide(_multi_question_request())
    assert engine.batch_calls == [["n", "c", "s"]]
    assert set(response.answers) == {"n", "c", "s"}

    plain = MockDecisionEngine()
    assert response.answers == plain.decide(_multi_question_request()).answers

    single = RecordingEngine()
    single.decide(SystemOneRequest(state="x", questions={"n": {"type": "noul", "instructions": "q?"}}))
    assert single.batch_calls == []

    tta = RecordingEngine()
    tta.tta_rotations = 1
    tta.decide(_multi_question_request())
    assert tta.batch_calls == []
