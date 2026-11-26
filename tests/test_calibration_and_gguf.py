from __future__ import annotations

import json
import math

import pytest

from jev.engine.base import DecisionEngine
from jev.engine.mock_engine import MockDecisionEngine
from jev.schema import SystemOneRequest
from scripts.export_gguf import compute_regression_vs_reference


def test_load_calibration_is_instance_isolated(tmp_path):
    calib = {"temperatures": {"noul": 1.8, "choice": 1.4, "score": 2.0}}
    (tmp_path / "calibration.json").write_text(json.dumps(calib), encoding="utf-8")

    eng_a = MockDecisionEngine()
    eng_b = MockDecisionEngine()
    eng_a.load_calibration_if_present(str(tmp_path))

    assert eng_a.default_temperatures == {"noul": 1.8, "choice": 1.4, "score": 2.0}
    assert eng_b.default_temperatures == {"noul": 1.0, "choice": 1.0, "score": 1.0}
    assert DecisionEngine.default_temperatures == {"noul": 1.0, "choice": 1.0, "score": 1.0}

    req = SystemOneRequest(
        model="mock",
        state="hello",
        questions={"q": {"type": "noul", "instructions": "test?"}},
    )
    resp_cal = eng_a.decide(req)
    resp_raw = eng_b.decide(req)
    # Higher temperature (>1.0) moves probability closer to 0.5 than raw temperature 1.0
    assert abs(resp_cal.answers["q"].noul - 0.5) <= abs(resp_raw.answers["q"].noul - 0.5) + 1e-9


def test_compute_regression_vs_reference_exact():
    ref = {
        "metrics": {"accuracy": 0.9, "ece": 0.04},
        "records": [
            {"id": "1", "prediction": True, "probs": [0.1, 0.9]},
            {"id": "2", "prediction": "a", "probs": [0.8, 0.2]},
        ],
    }
    cand = {
        "metrics": {"accuracy": 0.9, "ece": 0.05},
        "records": [
            {"id": "1", "prediction": True, "probs": [0.1, 0.9]},
            {"id": "2", "prediction": "a", "probs": [0.7, 0.3]},
        ],
    }
    reg = compute_regression_vs_reference(ref, cand)
    assert reg["compared"] == 2
    assert reg["agreement_rate"] == pytest.approx(1.0)
    assert reg["accuracy_delta"] == pytest.approx(0.0)
    assert reg["ece_delta"] == pytest.approx(0.01)
    assert reg["max_prob_diff_vs_ref"] == pytest.approx(0.1)
    expected_kl = (0.0 + (0.8 * math.log(0.8 / 0.7) + 0.2 * math.log(0.2 / 0.3))) / 2.0
    assert reg["mean_kl_vs_ref"] == pytest.approx(expected_kl)
