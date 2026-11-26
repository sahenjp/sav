"""Export a merged HF checkpoint to GGUF (BF16/Q8_0/Q4_K_M) and run quantization regression."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from eval.run_eval import DEFAULT_DATASET, run_eval_against_url
from jev.engine.llamacpp_engine import LlamaCppDecisionEngine
from jev.server import create_app


def _kl_divergence(p_ref: list[float], p_q: list[float], eps: float = 1e-12) -> float:
    total = 0.0
    for pr, pq in zip(p_ref, p_q, strict=True):
        pr_c = max(float(pr), eps)
        pq_c = max(float(pq), eps)
        total += pr_c * math.log(pr_c / pq_c)
    return max(0.0, total)


def compute_regression_vs_reference(
    ref_report: dict[str, Any],
    cand_report: dict[str, Any],
) -> dict[str, Any]:
    """Compare candidate predictions and probability distributions against a BF16 reference."""

    ref_by_id = {rec["id"]: rec for rec in ref_report["records"]}
    agreements = 0
    total = 0
    kl_values: list[float] = []
    max_prob_diffs: list[float] = []

    for rec in cand_report["records"]:
        ref = ref_by_id.get(rec["id"])
        if ref is None:
            continue
        total += 1
        if rec.get("prediction") == ref.get("prediction"):
            agreements += 1
        p_ref = ref.get("probs")
        p_cand = rec.get("probs")
        if p_ref and p_cand and len(p_ref) == len(p_cand):
            kl_values.append(_kl_divergence(p_ref, p_cand))
            max_prob_diffs.append(max(abs(a - b) for a, b in zip(p_ref, p_cand, strict=True)))

    ref_m = ref_report["metrics"]
    cand_m = cand_report["metrics"]
    return {
        "compared": total,
        "agreement_rate": agreements / total if total else None,
        "mean_kl_vs_ref": sum(kl_values) / len(kl_values) if kl_values else None,
        "max_prob_diff_vs_ref": max(max_prob_diffs) if max_prob_diffs else None,
        "accuracy_delta": (cand_m["accuracy"] - ref_m["accuracy"])
        if cand_m.get("accuracy") is not None and ref_m.get("accuracy") is not None
        else None,
        "ece_delta": (cand_m["ece"] - ref_m["ece"])
        if cand_m.get("ece") is not None and ref_m.get("ece") is not None
        else None,
    }


def _wait_llama_ready(base_url: str, proc: subprocess.Popen[bytes], timeout_s: float = 30.0) -> None:
    deadline = time.perf_counter() + timeout_s
    with httpx.Client(base_url=base_url, timeout=5.0) as client:
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                stderr = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
                raise RuntimeError(f"llama-server exited early ({proc.returncode}): {stderr[:500]}")
            try:
                if client.get("/health").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
    raise TimeoutError(f"llama-server did not become healthy at {base_url}")


def evaluate_gguf_file(
    gguf_path: Path,
    tokenizer_path: Path,
    dataset: Path,
    *,
    port: int,
    ngl: int,
    threads: int = 8,
    llama_server_bin: str = "/usr/bin/llama-server",
    extra_args: list[str] | None = None,
    check_order_flip: bool = True,
    output_json: Path | None = None,
) -> dict[str, Any]:
    cmd = [
        llama_server_bin,
        "-m",
        str(gguf_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        str(ngl),
        "-t",
        str(threads),
        "-c",
        "4096",
        "--log-disable",
    ]
    if extra_args:
        cmd.extend(extra_args)

    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        _wait_llama_ready(base_url, proc)
        engine = LlamaCppDecisionEngine(base_url, tokenizer_path=str(tokenizer_path))
        try:
            with TestClient(create_app(engine)) as client:
                # Warm up one request before timing the benchmark
                client.post(
                    "/v1/systemone",
                    json={
                        "model": gguf_path.stem,
                        "state": "warmup",
                        "questions": {"w": {"type": "noul", "instructions": "warmup?"}},
                    },
                )
                return run_eval_against_url(
                    base_url="testclient://llamacpp",
                    dataset=dataset,
                    model=gguf_path.stem,
                    layout="header",
                    repeat_mode="auto",
                    check_order_flip=check_order_flip,
                    output=output_json,
                    client=client,
                )
        finally:
            engine.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def convert_and_quantize(
    merged_dir: Path,
    out_dir: Path,
    prefix: str,
    converter_dir: Path,
    *,
    quantize_bin: str = "/usr/bin/llama-quantize",
    quants: tuple[str, ...] = ("Q8_0", "Q4_K_M"),
    skip_existing: bool = True,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bf16_path = out_dir / f"{prefix}-bf16.gguf"
    if not (skip_existing and bf16_path.exists()):
        env = dict(os.environ)
        py_paths = [str(converter_dir / "gguf-py"), str(converter_dir)]
        if env.get("PYTHONPATH"):
            py_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
        subprocess.run(
            [
                sys.executable,
                str(converter_dir / "convert_hf_to_gguf.py"),
                str(merged_dir),
                "--outfile",
                str(bf16_path),
                "--outtype",
                "bf16",
            ],
            env=env,
            check=True,
        )

    outputs: dict[str, Path] = {"BF16": bf16_path}
    for quant in quants:
        q_path = out_dir / f"{prefix}-{quant.lower()}.gguf"
        if not (skip_existing and q_path.exists()):
            subprocess.run([quantize_bin, str(bf16_path), str(q_path), quant], check=True)
        outputs[quant] = q_path
    return outputs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export GGUF and run quantization regression")
    parser.add_argument("--merged-dir", required=True, help="Merged HF checkpoint directory")
    parser.add_argument("--out-dir", default="var/gguf", help="Output directory for GGUF files")
    parser.add_argument("--prefix", default="jev-0.8b-v0", help="GGUF filename prefix")
    parser.add_argument(
        "--converter-dir",
        default="var/llama_cpp_converter",
        help="Path to llama.cpp checkout containing convert_hf_to_gguf.py and gguf-py/",
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--ref-report", default=None, help="Optional PyTorch BF16 eval_report.json")
    parser.add_argument("--port-base", type=int, default=18795)
    parser.add_argument("--include-cpu", action="store_true", help="Also benchmark Q4_K_M on CPU")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    merged_dir = Path(args.merged_dir)
    out_dir = Path(args.out_dir)
    dataset = Path(args.dataset)
    ggufs = convert_and_quantize(
        merged_dir,
        out_dir,
        args.prefix,
        Path(args.converter_dir),
        skip_existing=args.skip_existing,
    )

    ref_report = (
        json.loads(Path(args.ref_report).read_text(encoding="utf-8")) if args.ref_report else None
    )
    summary: dict[str, Any] = {"gguf_sizes_mb": {}, "runs": {}}

    targets: list[tuple[str, Path, int]] = [
        ("BF16_GPU", ggufs["BF16"], 99),
        ("Q8_0_GPU", ggufs["Q8_0"], 99),
        ("Q4_K_M_GPU", ggufs["Q4_K_M"], 99),
    ]
    if args.include_cpu:
        targets.append(("Q4_K_M_CPU", ggufs["Q4_K_M"], 0))

    for quant_name, path in ggufs.items():
        summary["gguf_sizes_mb"][quant_name] = round(path.stat().st_size / (1024 * 1024), 1)

    calib_src = merged_dir / "calibration.json"
    if calib_src.is_file():
        (out_dir / "calibration.json").write_text(
            calib_src.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    bf16_gguf_report: dict[str, Any] | None = None
    for idx, (label, path, ngl) in enumerate(targets):
        rep = evaluate_gguf_file(
            path,
            merged_dir,
            dataset,
            port=args.port_base + idx,
            ngl=ngl,
            output_json=out_dir / f"eval_{label.lower()}.json",
        )
        if label == "BF16_GPU":
            bf16_gguf_report = rep
        m = rep["metrics"]
        entry: dict[str, Any] = {
            "accuracy": m.get("accuracy"),
            "macro_f1": m.get("macro_f1"),
            "ece": m.get("ece"),
            "brier": m.get("brier"),
            "hard_negative_fpr": m.get("hard_negative_fpr"),
            "auroc_noul": m.get("auroc_noul"),
            "order_flip_consistency": m.get("order_flip_consistency"),
            "latency_p50_ms": (m.get("latency") or {}).get("p50_ms"),
            "latency_p95_ms": (m.get("latency") or {}).get("p95_ms"),
        }
        if ref_report is not None:
            entry["vs_torch_bf16"] = compute_regression_vs_reference(ref_report, rep)
        if bf16_gguf_report is not None and label != "BF16_GPU":
            entry["vs_gguf_bf16"] = compute_regression_vs_reference(bf16_gguf_report, rep)
        summary["runs"][label] = entry

    summary_path = out_dir / "quantization_regression.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "| Variant | Size (MB) | Acc | ECE | Brier | Flip | P50 ms | P95 ms | Agree vs Torch | Mean KL vs Torch |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, entry in summary["runs"].items():
        qkey = label.rsplit("_", 1)[0]
        size_mb = summary["gguf_sizes_mb"].get(qkey, 0.0)
        vt = entry.get("vs_torch_bf16") or {}
        agree = f"{vt['agreement_rate']*100:.1f}%" if vt.get("agreement_rate") is not None else "n/a"
        kl = f"{vt['mean_kl_vs_ref']:.4f}" if vt.get("mean_kl_vs_ref") is not None else "n/a"
        lines.append(
            f"| {label} | {size_mb:.1f} | {entry['accuracy']*100:.2f}% | {entry['ece']:.4f} | "
            f"{entry['brier']:.4f} | {entry['order_flip_consistency']*100:.1f}% | "
            f"{entry['latency_p50_ms']:.1f} | {entry['latency_p95_ms']:.1f} | {agree} | {kl} |"
        )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
