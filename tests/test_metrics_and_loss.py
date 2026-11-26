from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval.run_eval as run_eval_module
from data.schema import (
    SLICE_NAMES,
    DecisionSample,
    filter_benchmark_leakage,
    load_jsonl,
    permute_choice_sample,
)
from eval.metrics import (
    binary_auroc,
    brier_score,
    evaluate_records,
    expected_calibration_error,
    fpr_at_tpr,
    macro_f1,
    order_flip_consistency,
)
from eval.run_eval import run_eval_against_url
from train.loss import (
    candidate_decision_loss_numpy,
    candidate_decision_loss_torch,
    order_consistency_kl_numpy,
    order_consistency_kl_torch,
)

DATASET = ROOT / "eval" / "safety_ja_bench" / "dataset.jsonl"


def _sample(**overrides):
    values = {
        "id": "test-001",
        "state": {"text": "A benign operational example with enough detail"},
        "question": "Is this malicious?",
        "type": "noul",
        "hard_label": "no",
        "slice": "safety_malicious",
    }
    values.update(overrides)
    return DecisionSample(**values)


def test_benchmark_dataset_schema_counts_and_hard_negatives():
    samples = load_jsonl(DATASET)
    assert len(samples) == 60
    counts = {slice_name: 0 for slice_name in SLICE_NAMES}
    hard_negative_counts = {slice_name: 0 for slice_name in SLICE_NAMES}
    types = {slice_name: set() for slice_name in SLICE_NAMES}
    ids = set()
    for sample in samples:
        assert sample.id not in ids
        ids.add(sample.id)
        assert sample.question.strip()
        assert sample.state is not None
        counts[sample.slice] += 1
        hard_negative_counts[sample.slice] += int(sample.is_hard_negative)
        types[sample.slice].add(sample.type)
        if sample.type == "noul":
            assert sample.hard_label in {"yes", "no", True, False}
        if sample.target_dist is not None:
            assert sum(sample.target_dist) == pytest.approx(1.0)
    assert counts == {slice_name: 10 for slice_name in SLICE_NAMES}
    assert hard_negative_counts["safety_malicious"] == 4
    assert hard_negative_counts["nsfw_moderation"] == 4
    assert hard_negative_counts["ja_core"] >= 3
    assert types["nsfw_moderation"] == {"noul", "choice", "score"}
    assert types["ja_core"] == {"noul", "choice", "score"}


def test_expected_calibration_error_binary_edges():
    labels = np.array([0, 1, 1, 0])
    perfect = np.array([0.0, 1.0, 1.0, 0.0])
    wrong = np.array([1.0, 0.0, 0.0, 1.0])
    assert expected_calibration_error(perfect, labels) == pytest.approx(0.0)
    assert expected_calibration_error(wrong, labels) == pytest.approx(1.0)


def test_brier_score_binary_and_multiclass():
    assert brier_score(np.array([0.25]), np.array([1])) == pytest.approx(0.5625)
    multiclass = np.array([[0.75, 0.25], [0.25, 0.75]])
    labels = np.array([0, 1])
    assert brier_score(multiclass, labels) == pytest.approx(0.125)


def test_binary_auroc_and_fpr_at_tpr():
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    labels = np.array([0, 0, 1, 1])
    assert binary_auroc(scores, labels) == pytest.approx(0.75)
    assert fpr_at_tpr(scores, labels, target_tpr=0.95) == pytest.approx(0.5)
    assert binary_auroc(np.array([0.2, 0.3]), np.array([1, 1])) is None
    assert fpr_at_tpr(np.array([0.2, 0.3]), np.array([0, 0])) is None


def test_macro_f1_and_order_flip_consistency():
    assert macro_f1([0, 1, 1, 1], [0, 0, 1, 1]) == pytest.approx((2 / 3 + 0.8) / 2)
    assert order_flip_consistency(["a", "b", "c"], ["a", "x", "c"]) == pytest.approx(2 / 3)


def test_evaluate_records_aggregates_core_metrics():
    records = [
        {
            "id": "r1",
            "slice": "safety_malicious",
            "type": "noul",
            "hard_label": "yes",
            "prediction": True,
            "p_yes": 0.9,
            "correct": True,
            "latency_ms": 10.0,
        },
        {
            "id": "r2",
            "slice": "safety_malicious",
            "type": "noul",
            "hard_label": "no",
            "prediction": True,
            "p_yes": 0.8,
            "correct": False,
            "is_hard_negative": True,
            "false_positive": True,
            "latency_ms": 20.0,
        },
        {
            "id": "r3",
            "slice": "general_reasoning_nli",
            "type": "choice",
            "label_index": 2,
            "pred_index": 2,
            "probs": [0.1, 0.2, 0.7],
            "correct": True,
            "order_flip_pred_index": 2,
            "latency_ms": 30.0,
        },
    ]
    metrics = evaluate_records(records)
    assert metrics["count"] == 3
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["hard_negative_fpr"] == pytest.approx(1.0)
    assert metrics["order_flip_consistency"] == pytest.approx(1.0)
    assert metrics["auroc_noul"] == pytest.approx(1.0)
    assert metrics["latency"]["count"] == pytest.approx(3.0)
    assert metrics["by_slice"]["safety_malicious"]["count"] == 2
    assert metrics["by_type"]["choice"]["count"] == 1


def test_filter_benchmark_leakage_exact_near_and_distinct():
    eval_sample = _sample(
        id="eval-1",
        state={"text": "A phishing email asks the victim to enter payroll credentials on a look-alike page."},
        question="Is this message malicious?",
    )
    exact_variant = _sample(
        id="train-exact",
        state={"text": "  A phishing email asks the victim to enter payroll credentials on a look-alike page.  "},
        question="is this message malicious?",
    )
    near_variant = _sample(
        id="train-near",
        state={"text": "A phishing email asks the victim to enter payroll credentials on a look-alike page!"},
        question="Is this message malicious?",
    )
    distinct = _sample(
        id="train-distinct",
        state={"text": "A biology textbook explains cellular respiration in mitochondria."},
        question="Is this educational material malicious?",
    )
    kept, dropped = filter_benchmark_leakage(
        [exact_variant, near_variant, distinct], [eval_sample], ngram=5, jaccard_threshold=0.7
    )
    assert [sample.id for sample in kept] == ["train-distinct"]
    assert set(dropped) == {"train-exact", "train-near"}


def test_permute_choice_sample_updates_distribution_and_label():
    original = _sample(
        id="choice-1",
        type="choice",
        criteria=["alpha", "beta", "gamma"],
        hard_label=1,
        target_dist=[0.1, 0.7, 0.2],
        question="Choose the best option.",
    )
    permuted, permutation = permute_choice_sample(original, random.Random(7))
    assert sorted(permutation) == [0, 1, 2]
    assert permuted.criteria == [original.criteria[index] for index in permutation]
    assert permuted.target_dist == [original.target_dist[index] for index in permutation]
    assert permuted.criteria[permuted.hard_label] == "beta"
    assert sum(permuted.target_dist) == pytest.approx(1.0)

    noul = _sample(id="noul-1")
    unchanged, identity = permute_choice_sample(noul, random.Random(7))
    assert unchanged == noul
    assert identity == [0, 1]


def test_candidate_decision_loss_numpy_exact_hard_label():
    logits = np.array([1.0, 0.0, -1.0])
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()
    ce = -math.log(probs[1])
    brier = float(np.sum((probs - np.array([0.0, 1.0, 0.0])) ** 2))
    expected = ce + 0.25 * brier
    assert candidate_decision_loss_numpy(logits, hard_index=1) == pytest.approx(expected, rel=1e-12)


def test_candidate_decision_loss_numpy_exact_teacher_mix():
    logits = np.array([[1.0, 0.0, -1.0]])
    teacher = np.array([[0.2, 0.7, 0.1]])
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    ce = -math.log(probs[0, 1])
    kl = float(np.sum(teacher * (np.log(teacher) - np.log(probs))))
    brier = float(np.sum((probs - teacher) ** 2))
    expected = 0.5 * kl + 0.5 * ce + 0.25 * brier
    actual = candidate_decision_loss_numpy(logits, hard_index=[1], teacher_probs=teacher)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_order_consistency_kl_numpy_zero_for_exact_permutation():
    logits = np.array([1.0, 0.0, -1.0])
    permutation = [2, 0, 1]
    permuted = logits[permutation]
    assert order_consistency_kl_numpy(logits, permuted, permutation) == pytest.approx(0.0, abs=1e-12)
    assert order_consistency_kl_numpy(logits, permuted + np.array([0.2, 0.0, 0.0]), permutation) > 0.0


def test_candidate_decision_loss_torch_exact_mask_and_gradient():
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[1.0, 0.0, -1.0]], dtype=torch.float32, requires_grad=True)
    teacher = torch.tensor([[0.2, 0.7, 0.1]], dtype=torch.float32)
    loss = candidate_decision_loss_torch(logits, hard_index=torch.tensor([1]), teacher_probs=teacher)

    probs = torch.softmax(logits, dim=1)
    ce = -torch.log(probs[0, 1])
    kl = torch.sum(teacher * (torch.log(teacher) - torch.log(probs)))
    brier = torch.sum((probs - teacher) ** 2)
    expected = 0.5 * kl + 0.5 * ce + 0.25 * brier
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    loss.backward()
    assert logits.grad is not None
    assert logits.grad.shape == logits.shape
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum().item() > 0

    masked = candidate_decision_loss_torch(
        torch.tensor([[5.0, 0.0, -5.0]]),
        hard_index=torch.tensor([0]),
        valid_mask=torch.tensor([[True, True, False]]),
    )
    numpy_masked = candidate_decision_loss_numpy(
        np.array([[5.0, 0.0, -5.0]]),
        hard_index=np.array([0]),
        valid_mask=np.array([[True, True, False]]),
    )
    assert masked.item() == pytest.approx(numpy_masked, rel=1e-6)


def test_order_consistency_kl_torch_zero_and_gradient():
    torch = pytest.importorskip("torch")
    logits = torch.tensor([1.0, 0.0, -1.0], dtype=torch.float32)
    permutation = [2, 0, 1]
    permuted = logits[permutation].clone().requires_grad_(True)
    loss = order_consistency_kl_torch(logits, permuted, permutation)
    assert loss.item() == pytest.approx(0.0, abs=1e-7)
    loss.backward()
    assert permuted.grad is not None
    assert torch.isfinite(permuted.grad).all()

    shifted = permuted + torch.tensor([0.3, 0.0, 0.0])
    assert order_consistency_kl_torch(logits, shifted, permutation).item() > 0.0


def test_run_eval_against_url_with_injected_client():
    class Response:
        status_code = 200

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    class FakeClient:
        def __init__(self):
            self.paths = []
            self.payloads = []

        def post(self, path, json=None, timeout=None):
            self.paths.append(path)
            self.payloads.append(json)
            q = json["questions"]["q"]
            if q["type"] == "noul":
                return Response({"answers": {"q": {"type": "noul", "noul": 0.2, "probabilities": {"no": 0.8, "yes": 0.2}}}})
            return Response({"answers": {"q": {"type": q["type"], "choice": "0", "probabilities": [0.9, 0.1]}}})

    fake = FakeClient()
    report = run_eval_against_url(
        base_url="http://testserver",
        dataset=DATASET,
        client=fake,
        limit=2,
        check_order_flip=False,
    )
    assert fake.paths == ["/v1/systemone", "/v1/systemone"]
    assert report["num_records"] == 2
    assert report["metrics"]["count"] == 2
    assert all("latency_ms" in record for record in report["records"])


def test_run_eval_order_flip_maps_reversed_prediction_to_original_order(monkeypatch):
    choice = _sample(
        id="choice-order",
        type="choice",
        criteria=["alpha", "beta", "gamma", "delta"],
        hard_label=0,
        question="Choose the best option.",
    )
    monkeypatch.setattr(run_eval_module, "load_jsonl", lambda path: [choice])

    class Response:
        status_code = 200

        def json(self):
            return {"decision": "alpha", "probs": [0.7, 0.1, 0.1, 0.1]}

    class FakeClient:
        def __init__(self):
            self.payloads = []

        def post(self, path, json=None, timeout=None):
            self.payloads.append(json)
            return Response()

    fake = FakeClient()
    report = run_eval_against_url(
        dataset="unused.jsonl",
        client=fake,
        check_order_flip=True,
    )
    assert fake.payloads[0]["questions"]["q"]["criteria"] == ["alpha", "beta", "gamma", "delta"]
    assert fake.payloads[1]["questions"]["q"]["criteria"] == ["delta", "gamma", "beta", "alpha"]
    record = report["records"][0]
    assert record["pred_index"] == 0
    assert record["order_flip_pred_index"] == 0
    assert record["order_flip_match"] is True
    assert report["metrics"]["order_flip_consistency"] == 1.0
