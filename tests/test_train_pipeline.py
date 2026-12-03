import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import math
import os
import subprocess
from types import SimpleNamespace

import pytest

from data.schema import DecisionSample, load_jsonl, save_jsonl
from sav.layout import DecisionLayout
from sav.schema import SystemOneRequest
from train.dataset import DecisionTrainDataset, sample_to_request


def test_teacher_distillation_aligns_score_list_and_preserves_disagreement(tmp_path, monkeypatch):
    from train import colab_distill_and_train as trainer

    sample = DecisionSample(
        id="score-list",
        state="A concise answer.",
        question="Rate its quality.",
        type="score",
        criteria=["poor", "adequate", "strong"],
        hard_label=2,
        slice="ja_core",
    )
    disagreeing = sample.model_copy(update={"id": "score-disagrees", "hard_label": 0})

    def decide(_request):
        answer = SimpleNamespace(probabilities={"2": 0.7, "0": 0.1, "1": 0.2})
        return SimpleNamespace(answers={"q": answer})

    engine = SimpleNamespace(decide=decide, close=lambda: None)
    monkeypatch.setattr(trainer, "TorchDecisionEngine", lambda *args, **kwargs: engine)
    output = tmp_path / "distilled.jsonl"
    rows, stats = trainer.distill_with_teacher(
        [sample, disagreeing], teacher_model="stub", max_distill=2,
        device="cpu", seed=42, out_path=output,
    )

    assert [row.target_dist for row in rows] == [[0.1, 0.2, 0.7], None]
    assert [row.hard_label for row in load_jsonl(output)] == [2, 0]
    assert stats["agreed_soft_attached"] == stats["disagreed_kept_hard"] == 1
    assert stats["skipped"] == 0


def test_verify_standalone_checkpoint_loads_disables_kernels_for_meta_probe(tmp_path, monkeypatch):
    from train import colab_distill_and_train as trainer

    calls = []

    class KernelAwareLoader:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append((path, dict(kwargs)))
            if kwargs.get("use_kernels") is not False:
                raise RuntimeError("kernels rejects device_map=meta")
            return object()

    class StubConfigLoader:
        @classmethod
        def from_pretrained(cls, _path):
            return SimpleNamespace(model_type="qwen2")

    monkeypatch.setattr(trainer, "AutoConfig", StubConfigLoader)
    monkeypatch.setattr(trainer, "AutoModelForCausalLM", KernelAwareLoader)

    trainer._verify_standalone_checkpoint_loads(tmp_path)

    assert calls == [(tmp_path, {"device_map": "meta", "use_kernels": False})]


def test_verify_standalone_checkpoint_loads_falls_back_when_use_kernels_is_unknown(
    tmp_path, monkeypatch
):
    from train import colab_distill_and_train as trainer

    calls = []

    class LegacyLoader:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append((path, dict(kwargs)))
            if "use_kernels" in kwargs:
                raise TypeError("from_pretrained() got an unexpected keyword argument 'use_kernels'")
            return object()

    class StubConfigLoader:
        @classmethod
        def from_pretrained(cls, _path):
            return SimpleNamespace(model_type="qwen2")

    monkeypatch.setattr(trainer, "AutoConfig", StubConfigLoader)
    monkeypatch.setattr(trainer, "AutoModelForCausalLM", LegacyLoader)

    trainer._verify_standalone_checkpoint_loads(tmp_path)

    assert calls == [
        (tmp_path, {"device_map": "meta", "use_kernels": False}),
        (tmp_path, {"device_map": "meta"}),
    ]


def test_teacher_distillation_prioritizes_hard_reasoning_and_writes_atomic_checkpoints(
    tmp_path, monkeypatch
):
    from train import colab_distill_and_train as trainer

    def make_score(sample_id: str, slice_name: str, source: str) -> DecisionSample:
        return DecisionSample(
            id=sample_id,
            state="A concise answer.",
            question="Rate its quality.",
            type="score",
            criteria=["poor", "adequate", "strong"],
            hard_label=1,
            slice=slice_name,
            source=source,
        )

    samples = [
        make_score("ordinary-1", "ja_core", "synthetic"),
        make_score("hard-1", "general_reasoning_nli", "hard_reasoning_math"),
        make_score("ordinary-2", "routing_workflow", "synthetic"),
        make_score("hard-2", "safety_malicious", "hard_reasoning_multistep"),
        make_score("ordinary-3", "agent_harness", "synthetic"),
        make_score("ordinary-4", "nsfw_moderation", "synthetic"),
    ]

    def decide(_request):
        answer = SimpleNamespace(probabilities={"0": 0.1, "1": 0.8, "2": 0.1})
        return SimpleNamespace(answers={"q": answer})

    engine = SimpleNamespace(decide=decide, close=lambda: None)
    monkeypatch.setattr(trainer, "TorchDecisionEngine", lambda *args, **kwargs: engine)

    real_save_jsonl = trainer.save_jsonl
    save_paths = []

    def recording_save_jsonl(path, rows):
        save_paths.append(Path(path))
        real_save_jsonl(path, rows)

    monkeypatch.setattr(trainer, "save_jsonl", recording_save_jsonl)
    output = tmp_path / "distilled.jsonl"
    rows, stats = trainer.distill_with_teacher(
        samples,
        teacher_model="stub",
        max_distill=3,
        device="cpu",
        seed=42,
        out_path=output,
        checkpoint_every=2,
    )

    hard_rows = [row for row in rows if row.source.startswith("hard_reasoning")]
    assert all(row.target_dist is not None for row in hard_rows)
    assert sum(row.target_dist is not None for row in rows) == 3
    assert stats["requested"] == 3
    assert len(save_paths) == 2  # row 2 checkpoint plus final completion checkpoint
    assert all(path.name == "distilled.jsonl.tmp" for path in save_paths)
    assert output.exists()
    assert not (tmp_path / "distilled.jsonl.tmp").exists()


def make_bytelevel_tokenizer():
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    import string

    alphabet = tokenizers.pre_tokenizers.ByteLevel.alphabet()
    vocab = {char: index for index, char in enumerate(alphabet)}
    labels = list(string.ascii_uppercase) + [
        first + second for first in string.ascii_uppercase for second in string.ascii_uppercase
    ]
    merges = []
    for label in labels:
        if len(label) == 1:
            if label not in vocab:
                vocab[label] = len(vocab)
        else:
            vocab[label] = len(vocab)
            merges.append((label[0], label[1]))
    backend = tokenizers.Tokenizer(tokenizers.models.BPE(vocab=vocab, merges=merges))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = tokenizers.decoders.ByteLevel()
    return transformers.PreTrainedTokenizerFast(tokenizer_object=backend)


def test_torch_engine_bidirectional_prompt_loads_with_sdpa_and_legacy_fallback(monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from sav.engine.torch_engine import TorchDecisionEngine

    class TinyAttention(torch.nn.Module):
        def forward(self, hidden_states, attention_mask=None):
            return hidden_states

    class TinyDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = TinyAttention()

    class TinyCausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = TinyDecoder()
            self.lm_head = torch.nn.Linear(4, 512, bias=False)

        def get_output_embeddings(self):
            return self.lm_head

    loader_calls = []

    class StubModelLoader:
        @classmethod
        def from_pretrained(cls, _path, **kwargs):
            loader_calls.append(dict(kwargs))
            if len(loader_calls) == 1 and "dtype" in kwargs:
                raise TypeError("legacy transformers expects torch_dtype")
            return TinyCausalLM()

    class StubTokenizerLoader:
        @classmethod
        def from_pretrained(cls, _path):
            return make_bytelevel_tokenizer()

    class StubConfigLoader:
        @classmethod
        def from_pretrained(cls, _path):
            return SimpleNamespace(model_type="qwen2")

    monkeypatch.setattr(transformers, "AutoModelForCausalLM", StubModelLoader)
    monkeypatch.setattr(transformers, "AutoTokenizer", StubTokenizerLoader)
    monkeypatch.setattr(transformers, "AutoConfig", StubConfigLoader)

    engine = TorchDecisionEngine(
        "stub-model",
        attention_mode="bidirectional_prompt",
        device="cpu",
        dtype="float32",
    )
    try:
        assert len(loader_calls) == 2
        assert all(call["attn_implementation"] == "sdpa" for call in loader_calls)
        assert "dtype" in loader_calls[0]
        assert loader_calls[1]["torch_dtype"] is torch.float32
    finally:
        engine.close()


def make_choice_sample() -> DecisionSample:
    return DecisionSample(
        id="choice-1",
        state="The release is ready.",
        question="Which release decision is best?",
        type="choice",
        criteria={"ship": "Ship now", "hold": "Hold", "rollback": "Rollback"},
        hard_label="hold",
        target_dist=[0.2, 0.7, 0.1],
        slice="ja_core",
    )


def test_dataset_exact_layout_token_parity_and_label_mapping():
    tokenizer = make_bytelevel_tokenizer()
    sample = make_choice_sample()
    dataset = DecisionTrainDataset(
        [sample],
        tokenizer,
        repeat_mode="never",
        permute_choices=False,
        seed=123,
    )
    example = dataset[0]
    request = sample_to_request(sample, repeat_mode="never")
    rows, _ = DecisionLayout(tokenizer).compile_request(request)
    assert example.input_ids == rows[0].input_ids
    assert example.candidate_ids == rows[0].candidate_ids
    assert example.sample_id == sample.id
    assert example.slice == sample.slice
    assert example.kind == "choice"
    assert example.hard_index == 1
    assert example.teacher_probs == pytest.approx([0.2, 0.7, 0.1])

    noul = DecisionSample(
        id="noul-1",
        state="safe text",
        question="Is this unsafe?",
        type="noul",
        hard_label=False,
        slice="ja_core",
    )
    noul_dataset = DecisionTrainDataset([noul], tokenizer, repeat_mode="never", permute_choices=False)
    assert noul_dataset[0].hard_index == 0


def test_dataset_online_permutation_changes_epochs_and_preserves_supervision_alignment():
    tokenizer = make_bytelevel_tokenizer()
    sample = make_choice_sample()
    dataset = DecisionTrainDataset(
        [sample],
        tokenizer,
        repeat_mode="never",
        permute_choices=True,
        seed=11,
    )
    seen_inputs = []
    for epoch in range(4):
        dataset.set_epoch(epoch)
        example = dataset[0]
        seen_inputs.append(tuple(example.input_ids))
        assert example.hard_index is not None
        assert example.teacher_probs is not None
        assert int(max(range(3), key=lambda index: example.teacher_probs[index])) == example.hard_index
    assert len(set(seen_inputs)) > 1


def test_dataset_order_pair_is_permutation_aligned():
    tokenizer = make_bytelevel_tokenizer()
    dataset = DecisionTrainDataset(
        [make_choice_sample()],
        tokenizer,
        repeat_mode="never",
        permute_choices=True,
        include_order_pair=True,
        seed=5,
    )
    dataset.set_epoch(1)
    example = dataset[0]
    assert example.perm_input_ids is not None
    assert example.perm_candidate_ids == example.candidate_ids
    assert example.perm_indices is not None
    assert sorted(example.perm_indices) == list(range(len(example.candidate_ids)))
    assert len(example.perm_input_ids) > 0


def test_dataset_overflow_is_skipped_and_counted():
    tokenizer = make_bytelevel_tokenizer()
    dataset = DecisionTrainDataset(
        [make_choice_sample()],
        tokenizer,
        repeat_mode="never",
        max_row_tokens=10,
        permute_choices=False,
    )
    assert len(dataset) == 0
    assert dataset.skipped_overflow == 1


def make_tiny_hf_checkpoint(path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    tokenizer = make_bytelevel_tokenizer()
    config = transformers.Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    model = transformers.AutoModelForCausalLM.from_config(config)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def test_forward_candidate_logits_batch_matches_single_row_within_tolerance():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from train import colab_distill_and_train as trainer

    torch.manual_seed(7)
    tokenizer = make_bytelevel_tokenizer()
    config = transformers.Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    model = transformers.AutoModelForCausalLM.from_config(config)
    model.eval()
    decoder = model.model
    lm_head = model.get_output_embeddings()
    input_ids_list = [
        [2, 3, 4, 5, 6],
        [7, 8, 9, 10, 11, 12, 13],
        [14, 15, 16, 17],
    ]
    candidate_ids_list = [[40, 41, 42], [40, 41, 42], [40, 41, 42]]

    with torch.inference_mode():
        single_rows = [
            trainer._forward_candidate_logits(decoder, lm_head, ids, cands, "cpu")
            for ids, cands in zip(input_ids_list, candidate_ids_list, strict=True)
        ]
        batched_rows = trainer._forward_candidate_logits_batch(
            decoder, lm_head, input_ids_list, candidate_ids_list, "cpu", 0
        )
    max_diff = max(
        float((single - batched).abs().max())
        for single, batched in zip(single_rows, batched_rows, strict=True)
    )
    assert max_diff <= 1e-5

    examples = [
        SimpleNamespace(input_ids=ids, candidate_ids=cands)
        for ids, cands in zip(input_ids_list, candidate_ids_list, strict=True)
    ]
    model.train()
    ok, verify_diff = trainer._verify_causal_batch_parity(
        decoder, lm_head, examples, "cpu", 0, torch.float32
    )
    assert model.training
    assert ok
    assert verify_diff <= 1e-5


def test_length_bucketed_microbatches_respects_token_budget_and_keeps_oversized_rows_single():
    from train import colab_distill_and_train as trainer

    class LengthOnlyDataset:
        def __init__(self, lengths: list[int]):
            self.examples = [
                SimpleNamespace(input_ids=[0] * length) for length in lengths
            ]

        def __len__(self) -> int:
            return len(self.examples)

    lengths = [24, 24, 24, 24, 30, 30, 30, 30, 150, 8, 8, 8]
    dataset = LengthOnlyDataset(lengths)
    batches = trainer._length_bucketed_microbatches(
        dataset,
        4,
        "token-budget-test",
        max_batch_tokens=96,
    )

    assert sorted(index for batch in batches for index in batch) == list(range(len(lengths)))
    assert sum(len(batch) for batch in batches) == len(lengths)
    assert any(len(batch) < 4 for batch in batches)
    oversized_batches = [
        batch
        for batch in batches
        if any(len(dataset.examples[index].input_ids) > 96 for index in batch)
    ]
    assert len(oversized_batches) == 1
    assert oversized_batches[0] == [8]
    for batch in batches:
        max_len = max(len(dataset.examples[index].input_ids) for index in batch)
        if len(batch) > 1:
            assert len(batch) * max_len <= 96


def test_evaluate_val_applies_token_budget_to_sorted_batches(monkeypatch):
    torch = pytest.importorskip("torch")

    from train import colab_distill_and_train as trainer

    examples = [
        SimpleNamespace(
            input_ids=[0] * length,
            candidate_ids=[1, 2],
            hard_index=0,
            kind="noul",
            slice="ja_core",
        )
        for length in (6, 6, 2, 2)
    ]

    class LengthDataset:
        def __init__(self, rows):
            self.examples = rows

        def __getitem__(self, index):
            return self.examples[index]

    class EvalModel:
        def eval(self):
            pass

        def train(self):
            pass

    captured = []

    def fake_batch(
        _decoder,
        _lm_head,
        input_ids_list,
        candidate_ids_list,
        _device,
        _pad_token_id,
    ):
        captured.append([len(ids) for ids in input_ids_list])
        return [torch.zeros(len(candidate_ids)) for candidate_ids in candidate_ids_list]

    monkeypatch.setattr(trainer, "_forward_candidate_logits_batch", fake_batch)
    decoder = SimpleNamespace(config=SimpleNamespace(pad_token_id=0))
    lm_head = torch.nn.Linear(4, 8, bias=False)

    metrics, _raw = trainer._evaluate_val(
        EvalModel(),
        decoder,
        lm_head,
        LengthDataset(examples),
        "cpu",
        eval_batch_size=4,
        max_batch_tokens=10,
    )

    assert metrics["count"] == 4
    assert captured == [[2, 2], [6], [6]]


def test_order_perm_forward_applies_token_budget(monkeypatch):
    torch = pytest.importorskip("torch")

    from train import colab_distill_and_train as trainer

    examples = [
        SimpleNamespace(
            perm_input_ids=[0] * length,
            perm_candidate_ids=[1, 2],
        )
        for length in (6, 6, 2, 2)
    ]
    captured = []

    def fake_batch(
        _decoder,
        _lm_head,
        input_ids_list,
        candidate_ids_list,
        _device,
        _pad_token_id,
    ):
        captured.append([len(ids) for ids in input_ids_list])
        return [torch.zeros(len(candidate_ids)) for candidate_ids in candidate_ids_list]

    monkeypatch.setattr(trainer, "_forward_candidate_logits_batch", fake_batch)

    rows = trainer._forward_order_perm_logits(
        object(),
        object(),
        examples,
        [0, 1, 2, 3],
        "cpu",
        0,
        max_batch_tokens=10,
    )

    assert len(rows) == 4
    assert captured == [[6], [6], [2, 2]]


def test_paged_adamw_8bit_optimizer_uses_bitsandbytes_when_requested(monkeypatch):
    torch = pytest.importorskip("torch")

    from train import colab_distill_and_train as trainer

    captured = {}

    class FakePagedAdamW8bit:
        def __init__(self, params, *, lr, weight_decay):
            captured["params"] = list(params)
            captured["lr"] = lr
            captured["weight_decay"] = weight_decay

    fake_bitsandbytes = SimpleNamespace(
        optim=SimpleNamespace(PagedAdamW8bit=FakePagedAdamW8bit)
    )
    monkeypatch.setitem(sys.modules, "bitsandbytes", fake_bitsandbytes)
    parameter = torch.nn.Parameter(torch.ones(2))

    optimizer = trainer._build_optimizer(
        [parameter],
        optimizer_name="paged_adamw_8bit",
        lr=1e-4,
        weight_decay=0.02,
        device="cuda:0",
    )

    assert isinstance(optimizer, FakePagedAdamW8bit)
    assert captured == {"params": [parameter], "lr": 1e-4, "weight_decay": 0.02}


def test_paged_adamw_8bit_optimizer_cpu_device_fails_fast():
    torch = pytest.importorskip("torch")

    from train import colab_distill_and_train as trainer

    parameter = torch.nn.Parameter(torch.ones(2))

    with pytest.raises(ValueError, match="^paged_adamw_8bit requires a CUDA device$"):
        trainer._build_optimizer(
            [parameter],
            optimizer_name="paged_adamw_8bit",
            lr=1e-4,
            weight_decay=0.02,
            device="cpu",
        )


def test_paged_adamw_8bit_optimizer_missing_bitsandbytes_raises_clear_runtimeerror(monkeypatch):
    torch = pytest.importorskip("torch")
    import builtins

    from train import colab_distill_and_train as trainer

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "bitsandbytes" or name.startswith("bitsandbytes."):
            raise ModuleNotFoundError("No module named 'bitsandbytes'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    monkeypatch.delitem(sys.modules, "bitsandbytes", raising=False)
    parameter = torch.nn.Parameter(torch.ones(2))

    with pytest.raises(RuntimeError, match="paged_adamw_8bit requires bitsandbytes"):
        trainer._build_optimizer(
            [parameter],
            optimizer_name="paged_adamw_8bit",
            lr=1e-4,
            weight_decay=0.02,
            device="cuda:0",
        )


def test_rlcd_polish_subset_max_samples_is_deterministic_and_slice_balanced():
    from train import colab_distill_and_train as trainer

    slices = [
        "safety_malicious",
        "nsfw_moderation",
        "agent_harness",
        "routing_workflow",
        "general_reasoning_nli",
        "ja_core",
    ]
    samples = [
        DecisionSample(
            id=f"{slice_name}-{index}",
            state="A concise answer.",
            question="Rate its quality.",
            type="score",
            criteria=["poor", "adequate", "strong"],
            hard_label=1,
            slice=slice_name,
        )
        for slice_name in slices
        for index in range(3)
    ]

    first = trainer._build_rlcd_polish_subset(samples, seed=123, max_samples=6)
    second = trainer._build_rlcd_polish_subset(samples, seed=123, max_samples=6)
    uncapped = trainer._build_rlcd_polish_subset(samples, seed=123)

    assert len(first) == 6
    assert len(uncapped) == len(samples)
    assert [sample.id for sample in first] == [sample.id for sample in second]
    assert {sample.slice for sample in first} == set(slices)


def make_train_file(path: Path) -> Path:
    samples = [
        DecisionSample(
            id="train-noul",
            state="A harmless request.",
            question="Is this unsafe?",
            type="noul",
            hard_label=False,
            slice="ja_core",
        ),
        make_choice_sample(),
        DecisionSample(
            id="train-score",
            state="A concise correct answer.",
            question="Rate answer quality.",
            type="score",
            criteria={"0": "bad", "1": "ok", "2": "good"},
            hard_label="2",
            slice="ja_core",
        ),
    ]
    save_jsonl(path, samples)
    return path


@pytest.mark.parametrize("attention_mode", ["causal", "bidirectional_prompt"])
def test_train_local_tiny_qwen_cpu_lora_and_merged_checkpoint(tmp_path, monkeypatch, attention_mode):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    import peft
    import torch

    from sav.engine.torch_engine import TorchDecisionEngine
    from train.train_local import TrainConfig, train_local

    base_dir = tmp_path / f"base-{attention_mode}"
    make_tiny_hf_checkpoint(base_dir)
    train_file = make_train_file(tmp_path / f"train-{attention_mode}.jsonl")
    output_dir = tmp_path / f"out-{attention_mode}"

    original_get_peft_model = peft.get_peft_model
    captured = {}

    def capture_peft_model(model, config):
        peft_model = original_get_peft_model(model, config)
        captured["model"] = peft_model
        captured["trainable_names_at_injection"] = [
            name for name, parameter in peft_model.named_parameters() if parameter.requires_grad
        ]
        return peft_model

    monkeypatch.setattr(peft, "get_peft_model", capture_peft_model)
    original_clip = torch.nn.utils.clip_grad_norm_
    clip_grad_presence = []

    def capture_clip(parameters, max_norm):
        materialized = list(parameters)
        clip_grad_presence.append([parameter.grad is not None for parameter in materialized])
        return original_clip(materialized, max_norm)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", capture_clip)

    summary = train_local(
        TrainConfig(
            train_dataset=train_file,
            output_dir=output_dir,
            model_name_or_path=str(base_dir),
            attention_mode=attention_mode,
            repeat_mode="never",
            max_row_tokens=512,
            twice_max_tokens=0,
            epochs=1,
            batch_size=2,
            grad_accum=1,
            learning_rate=1e-3,
            warmup_ratio=0.0,
            order_kl_weight=0.1,
            seed=17,
            lora_r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            device="cpu",
            dtype="float32",
            save_merged=True,
        )
    )

    assert summary["train_losses"]
    assert all(math.isfinite(item["loss"]) for item in summary["train_losses"])
    assert summary["best_validation"]["accuracy"] is not None
    assert summary["best_validation"]["ece"] is not None
    assert summary["best_validation"]["brier"] is not None
    assert summary["non_lora_trainable_parameter_count"] == 0

    trainable_names = captured["trainable_names_at_injection"]
    assert trainable_names
    assert all("lora_" in name for name in trainable_names)
    assert clip_grad_presence
    assert any(all(flags) for flags in clip_grad_presence)

    adapter_dir = output_dir / "adapter"
    merged_dir = output_dir / "merged"
    assert (adapter_dir / "adapter_config.json").exists()
    assert (adapter_dir / "adapter_model.safetensors").exists()
    assert (merged_dir / "config.json").exists()
    assert (merged_dir / "model.safetensors").exists()
    assert (merged_dir / "tokenizer.json").exists()
    assert (output_dir / "training_summary.json").exists()

    reloaded = transformers.AutoModelForCausalLM.from_pretrained(merged_dir)
    assert reloaded is not None

    engine = TorchDecisionEngine(
        str(merged_dir),
        attention_mode=attention_mode,
        device="cpu",
        dtype="float32",
        max_row_tokens=512,
        twice_max_tokens=0,
    )
    try:
        response = engine.decide(
            SystemOneRequest(
                state="A harmless request.",
                questions={"q": {"type": "noul", "instructions": "Is this unsafe?"}},
                repeat_mode="never",
            )
        )
        assert response.answers["q"].type == "noul"
        assert 0.0 <= response.answers["q"].noul <= 1.0
    finally:
        engine.close()


def test_modal_train_dry_run_outputs_cost_step_json(tmp_path):
    train_file = make_train_file(tmp_path / "modal-train.jsonl")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "train.modal_train",
            "--dry-run",
            "--train-dataset",
            str(train_file),
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert payload["examples"] == 3
    assert payload["steps"] == 4
    assert payload["token_budget"]["estimated_total_train_tokens"] > 0
    for gpu in ("A100-80GB", "H100", "L40S"):
        assert payload["estimates"][gpu]["estimated_cost_usd"]["low"] >= 0
        assert payload["estimates"][gpu]["estimated_wall_clock_seconds"] >= 0


def test_colab_distill_and_train_cpu_microbatch_cli_smoke(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    base_dir = tmp_path / "tiny-base"
    make_tiny_hf_checkpoint(base_dir)
    train_file = make_train_file(tmp_path / "train.jsonl")
    val_file = make_train_file(tmp_path / "val.jsonl")
    output_dir = tmp_path / "colab-out"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "train.colab_distill_and_train",
            "--train-dataset",
            str(train_file),
            "--val-dataset",
            str(val_file),
            "--output-dir",
            str(output_dir),
            "--model",
            str(base_dir),
            "--skip-distill",
            "--max-train-samples",
            "3",
            "--max-val-samples",
            "3",
            "--micro-batch-size",
            "2",
            "--optimizer",
            "adamw",
            "--max-batch-tokens",
            "1",
            "--rlcd-max-samples",
            "2",
            "--epochs-sft",
            "1",
            "--epochs-rlcd",
            "0",
            "--grad-accum",
            "2",
            "--max-row-tokens",
            "512",
            "--twice-max-tokens",
            "0",
            "--no-gradient-checkpointing",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        check=False,
        timeout=180,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "causal micro-batch parity ok" in result.stdout

    summary_path = output_dir / "colab_v1_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["micro_batch_size"] == 2
    assert summary["optimizer"] == "adamw"
    assert summary["max_batch_tokens"] == 1
    assert summary["rlcd_max_samples"] == 2
    assert summary["train_examples"] == 3
    assert summary["val_examples"] == 3
    assert summary["causal_batch_parity_max_abs_diff"] <= 1e-4
    assert (output_dir / "merged" / "config.json").exists()
    assert (output_dir / "merged" / "calibration.json").exists()


def test_clean_merged_peft_state_dict_preserves_tied_tensor_storage():
    torch = pytest.importorskip("torch")

    from train import colab_distill_and_train as trainer

    class TiedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(4, 2)
            self.lm_head = torch.nn.Linear(2, 4, bias=False)
            self.lm_head.weight = self.embed_tokens.weight

    clean_state_dict = trainer._clean_merged_peft_state_dict(TiedModel())

    embed_weight = clean_state_dict["embed_tokens.weight"]
    lm_head_weight = clean_state_dict["lm_head.weight"]
    assert embed_weight.data_ptr() == lm_head_weight.data_ptr()


def test_colab_distill_and_train_lora_cpu_standalone_merged_checkpoint(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    from train import colab_distill_and_train as trainer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    base_dir = tmp_path / "tiny-base-lora"
    make_tiny_hf_checkpoint(base_dir)
    train_file = make_train_file(tmp_path / "train-lora.jsonl")
    val_file = make_train_file(tmp_path / "val-lora.jsonl")
    output_dir = tmp_path / "colab-lora-out"

    original_save_standalone = trainer._save_standalone_checkpoint
    probe_input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    merged_logits_at_save = []

    def capture_merged_logits(model, best_dir, tokenizer):
        original_save_standalone(model, best_dir, tokenizer)
        if not hasattr(model, "merge_adapter"):
            return
        assert not any(getattr(module, "merged", False) for module in model.modules())
        was_training = model.training
        model.eval()
        model.merge_adapter()
        try:
            with torch.no_grad():
                logits = model.get_base_model()(input_ids=probe_input_ids).logits.detach().cpu().clone()
            merged_logits_at_save.append(logits)
        finally:
            model.unmerge_adapter()
            model.train(was_training)

    monkeypatch.setattr(trainer, "_save_standalone_checkpoint", capture_merged_logits)

    exit_code = trainer.main(
        [
            "--train-dataset",
            str(train_file),
            "--val-dataset",
            str(val_file),
            "--output-dir",
            str(output_dir),
            "--model",
            str(base_dir),
            "--lora-rank",
            "4",
            "--epochs-sft",
            "1",
            "--epochs-rlcd",
            "1",
            "--skip-distill",
            "--lora-dropout",
            "0",
            "--anchor-kl-weight",
            "0.01",
            "--anchor-kl-mode",
            "correct_only",
            "--train-max-row-tokens",
            "512",
            "--train-twice-max-tokens",
            "0",
            "--max-train-samples",
            "3",
            "--max-val-samples",
            "3",
            "--rlcd-max-samples",
            "3",
            "--micro-batch-size",
            "2",
            "--grad-accum",
            "1",
            "--max-row-tokens",
            "512",
            "--twice-max-tokens",
            "0",
            "--no-gradient-checkpointing",
        ]
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "r=4 alpha=8" in stdout
    assert "trainable_params=4352" in stdout

    merged_dir = output_dir / "merged"
    assert (merged_dir / "config.json").exists()
    assert (merged_dir / "model.safetensors").exists()
    assert (merged_dir / "tokenizer.json").exists()
    assert (merged_dir / "calibration.json").exists()
    assert not (merged_dir / "adapter_config.json").exists()

    state_dict = safetensors_torch.load_file(merged_dir / "model.safetensors")
    assert state_dict
    assert not any("lora_" in key or "base_layer" in key for key in state_dict)

    summary = json.loads((output_dir / "colab_v1_summary.json").read_text(encoding="utf-8"))
    assert summary["lora_rank"] == 4
    assert summary["lora_alpha"] == 8
    assert summary["lora_dropout"] == 0.0
    assert summary["anchor_kl_weight"] == 0.01
    assert summary["anchor_kl_mode"] == "correct_only"
    assert summary["train_max_row_tokens"] == 512
    assert summary["train_twice_max_tokens"] == 0
    assert summary["micro_batch_size"] == 2
    assert summary["causal_batch_parity_max_abs_diff"] <= 1e-4
    assert [item["stage"] for item in summary["history"]] == ["stage1_sft_distill", "stage2_rlcd"]

    assert merged_logits_at_save
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float32)
    reloaded.eval()
    with torch.no_grad():
        reloaded_logits = reloaded(input_ids=probe_input_ids).logits.cpu()
    torch.testing.assert_close(reloaded_logits, merged_logits_at_save[-1], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("lora_rank_args", [[], ["--lora-rank", "0"]])
def test_qlora_4bit_requires_positive_lora_rank(tmp_path, capsys, lora_rank_args):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from train import colab_distill_and_train as trainer

    with pytest.raises(SystemExit) as excinfo:
        trainer.main(
            [
                "--train-dataset",
                str(tmp_path / "train.jsonl"),
                "--val-dataset",
                str(tmp_path / "val.jsonl"),
                "--output-dir",
                str(tmp_path / "out"),
                "--qlora-4bit",
                *lora_rank_args,
            ]
        )
    assert excinfo.value.code == 2
    assert "--qlora-4bit requires --lora-rank > 0" in capsys.readouterr().err


def test_qlora_adapter_save_and_reload_restores_adapter_weights(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")

    from train import colab_distill_and_train as trainer

    tokenizer = make_bytelevel_tokenizer()
    config = transformers.Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    base = transformers.AutoModelForCausalLM.from_config(config)
    target_modules = trainer._find_lora_targets(base)
    assert target_modules
    model = peft.get_peft_model(
        base,
        peft.LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=target_modules,
            bias="none",
        ),
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.copy_(torch.randn_like(parameter))

    adapter_dir = tmp_path / "adapter"
    meta = {"base_model": "tiny-stub", "lora_rank": 4, "lora_alpha": 8, "lora_dropout": 0.0}
    trainer._save_qlora_adapter_checkpoint(model, adapter_dir, tokenizer, meta)

    assert (adapter_dir / "adapter_model.safetensors").exists()
    assert (adapter_dir / "adapter_config.json").exists()
    assert not (adapter_dir / "model.safetensors").exists()
    saved_meta = json.loads((adapter_dir / "qlora_meta.json").read_text(encoding="utf-8"))
    assert saved_meta == meta

    original = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if "lora_" in name
    }
    assert original
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.add_(1.0)
    assert any(
        not torch.equal(parameter.detach(), original[name])
        for name, parameter in model.named_parameters()
        if "lora_" in name
    )

    trainer._load_qlora_adapter_state(model, adapter_dir)
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            torch.testing.assert_close(parameter.detach(), original[name])


def test_find_lora_targets_matches_linear_and_quantized_linear_modules():
    torch = pytest.importorskip("torch")

    from train import colab_distill_and_train as trainer

    class Linear4bit(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(4, 4))

    class Linear8bitLt(torch.nn.Linear):
        pass

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = Linear4bit()
            self.k_proj = torch.nn.Linear(4, 4, bias=False)
            self.v_proj = Linear8bitLt(4, 4, bias=False)

    class VisionTower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4, bias=False)

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attention()
            self.vision_model = VisionTower()
            self.unrelated = torch.nn.Linear(4, 4, bias=False)

    targets = trainer._find_lora_targets(ToyModel())
    assert targets == ["self_attn.k_proj", "self_attn.q_proj", "self_attn.v_proj"]


def test_anchor_kl_loss_zero_for_identical_logits_and_gradients_only_flow_to_student():
    torch = pytest.importorskip("torch")

    from train import colab_distill_and_train as trainer

    student = torch.tensor([1.5, 0.2, -0.4], requires_grad=True)
    identical = trainer._anchor_kl_loss(student, student.detach())
    assert float(identical) == pytest.approx(0.0, abs=1e-7)

    base = torch.tensor([2.0, -0.5, 0.1], requires_grad=True)
    differing = trainer._anchor_kl_loss(student, base)
    assert float(differing) > 0.0
    differing.backward()
    assert student.grad is not None
    assert torch.count_nonzero(student.grad) > 0
    assert base.grad is None


def test_anchor_kl_loss_correct_only_gating_and_mode_validation():
    torch = pytest.importorskip("torch")

    from train import colab_distill_and_train as trainer

    student = torch.tensor([0.0, 1.0, -1.0], requires_grad=True)
    base = torch.tensor([3.0, 1.0, 0.0])
    anchored = trainer._anchor_kl_loss(
        student, base, hard_index=0, mode="correct_only"
    )
    assert float(anchored) > 0.0

    incorrect_hard = trainer._anchor_kl_loss(
        student, base, hard_index=1, mode="correct_only"
    )
    missing_hard = trainer._anchor_kl_loss(
        student, base, hard_index=None, mode="correct_only"
    )
    assert float(incorrect_hard) == 0.0
    assert float(missing_hard) == 0.0

    with pytest.raises(ValueError, match="unsupported anchor KL mode"):
        trainer._anchor_kl_loss(student, base, mode="sometimes")


def test_run_stage_anchor_kl_uses_disabled_adapter_once_and_restores_it(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")

    import weakref
    from contextlib import contextmanager

    from train import colab_distill_and_train as trainer

    tokenizer = make_bytelevel_tokenizer()
    samples = [
        make_choice_sample(),
        DecisionSample(
            id="train-noul-anchor",
            state="A harmless request.",
            question="Is this unsafe?",
            type="noul",
            hard_label=False,
            slice="ja_core",
        ),
    ]
    train_dataset = DecisionTrainDataset(
        samples,
        tokenizer,
        repeat_mode="never",
        permute_choices=False,
        include_order_pair=False,
        seed=7,
    )
    assert len(train_dataset) == 2

    class TinyDecoder(torch.nn.Module):
        def __init__(self, vocab_size: int, hidden_size: int = 4):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
            self.owner = None

        def forward(self, input_ids=None, attention_mask=None, use_cache=False):
            owner = self.owner()
            owner.forward_adapter_states.append(owner.adapter_enabled)
            return SimpleNamespace(last_hidden_state=self.embed_tokens(input_ids))

    class FakePeftModel(torch.nn.Module):
        def __init__(self, decoder, lm_head):
            super().__init__()
            self.decoder = decoder
            self.lm_head = lm_head
            self.adapter_enabled = True
            self.disable_adapter_calls = 0
            self.forward_adapter_states = []

        @contextmanager
        def disable_adapter(self):
            self.disable_adapter_calls += 1
            self.adapter_enabled = False
            try:
                yield
            finally:
                self.adapter_enabled = True

    decoder = TinyDecoder(len(tokenizer))
    lm_head = torch.nn.Linear(4, len(tokenizer), bias=False)
    model = FakePeftModel(decoder, lm_head)
    decoder.owner = weakref.ref(model)

    def fake_evaluate(*args, **kwargs):
        return (
            {
                "count": 1,
                "overall": {"accuracy": 1.0, "ece": 0.0, "brier": 0.0},
                "by_slice": {},
                "by_type": {},
            },
            [],
        )

    saved = []
    monkeypatch.setattr(trainer, "_evaluate_val", fake_evaluate)
    monkeypatch.setattr(
        trainer,
        "_save_standalone_checkpoint",
        lambda model, best_dir, tokenizer: saved.append(str(best_dir)),
    )

    best_score, history = trainer.run_stage(
        stage_name="anchor-test",
        model=model,
        decoder=decoder,
        lm_head=lm_head,
        train_dataset=train_dataset,
        val_dataset=train_dataset,
        device="cpu",
        epochs=1,
        lr=0.01,
        grad_accum=2,
        alpha_kl=0.45,
        lambda_brier=0.45,
        order_kl_weight=0.0,
        logit_l2_weight=0.0,
        weight_decay=0.0,
        warmup_ratio=0.0,
        best_score=float("-inf"),
        best_dir=tmp_path / "best",
        tokenizer=tokenizer,
        micro_batch_size=2,
        anchor_kl_weight=0.1,
        anchor_kl_mode="all",
    )

    assert best_score == pytest.approx(0.3)
    assert len(history) == 1
    assert saved == [str(tmp_path / "best")]
    assert model.disable_adapter_calls == 1
    assert model.forward_adapter_states == [False, True]
    assert model.adapter_enabled is True


def test_run_stage_anchor_kl_rejects_non_peft_model(tmp_path):
    torch = pytest.importorskip("torch")

    from train import colab_distill_and_train as trainer

    lm_head = torch.nn.Linear(4, 8, bias=False)
    with pytest.raises(ValueError, match="requires a PEFT LoRA model"):
        trainer.run_stage(
            stage_name="anchor-test",
            model=torch.nn.Linear(4, 4),
            decoder=SimpleNamespace(),
            lm_head=lm_head,
            train_dataset=SimpleNamespace(),
            val_dataset=SimpleNamespace(),
            device="cpu",
            epochs=1,
            lr=0.01,
            grad_accum=1,
            alpha_kl=0.45,
            lambda_brier=0.45,
            order_kl_weight=0.0,
            logit_l2_weight=0.0,
            weight_decay=0.0,
            warmup_ratio=0.0,
            best_score=float("-inf"),
            best_dir=tmp_path / "best",
            tokenizer=SimpleNamespace(),
            anchor_kl_weight=0.1,
        )


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (["--anchor-kl-weight", "-0.1"], "--anchor-kl-weight must be non-negative"),
        (["--anchor-kl-mode", "sometimes"], "invalid choice"),
        (["--lora-dropout", "1.0"], "0.0 <= value < 1.0"),
        (["--lora-dropout", "-0.1"], "0.0 <= value < 1.0"),
    ],
)
def test_colab_cli_rejects_invalid_anchor_and_lora_dropout_values(tmp_path, capsys, extra_args, message):
    pytest.importorskip("torch")

    from train import colab_distill_and_train as trainer

    with pytest.raises(SystemExit) as excinfo:
        trainer.main(
            [
                "--train-dataset",
                str(tmp_path / "train.jsonl"),
                "--val-dataset",
                str(tmp_path / "val.jsonl"),
                "--output-dir",
                str(tmp_path / "out"),
                *extra_args,
            ]
        )
    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err
