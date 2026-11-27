import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import math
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
