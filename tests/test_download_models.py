from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "download_models.sh"

DEFAULT_HF_BASE = "https://huggingface.co"
REPO_4B = "sahenjp/Sav-4B"
REPO_08B = "sahenjp/Sav-0.8B"

GGUF_08B = "var/gguf/sav-0.8b-q8_0.gguf"
GGUF_4B = "var/gguf/sav-4b-{quant}.gguf"
MERGED_08B = "var/models/sav-0.8b/merged"
MERGED_4B = "var/models/sav-4b/merged"

TOKENIZER_08B_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "calibration.json",
)
TOKENIZER_4B_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "calibration.json",
)


def make_sav_env(tmp_path: Path, json_body: str | None) -> str:
    """Create a fake sav-env executable printing the given JSON (or nothing)."""
    exe = tmp_path / "sav-env"
    lines = ["#!/usr/bin/env bash"]
    if json_body is None:
        lines.append("exit 1")
    else:
        lines.append(f"printf '%s\\n' {shlex.quote(json_body)}")
    exe.write_text("\n".join(lines) + "\n", encoding="utf-8")
    exe.chmod(0o755)
    return str(exe)


def run_script(
    args: list[str],
    tmp_path: Path,
    sav_env_json: str | None = '{"vram_free_mb": null}',
    env_override: dict[str, str] | None = None,
    script_path: Path = SCRIPT,
) -> subprocess.CompletedProcess[str]:
    """Run the downloader offline.

    Every invocation gets a controlled SAV_ENV_BIN so VRAM detection is
    hermetic regardless of the host's .venv. All tests use --help/--dry-run or
    invalid flags, so no network access ever happens.
    """
    env = os.environ.copy()
    env["SAV_ENV_BIN"] = make_sav_env(tmp_path, sav_env_json)
    if env_override:
        env.update(env_override)
    return subprocess.run(
        ["bash", str(script_path), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )


def assert_gguf_url(result: subprocess.CompletedProcess[str], repo: str, quant: str) -> None:
    assert result.returncode == 0, result.stderr
    assert (
        f"{DEFAULT_HF_BASE}/{repo}/resolve/main/gguf/sav-4b-{quant}.gguf" in result.stdout
    ), result.stdout


def test_help(tmp_path):
    result = run_script(["--help"], tmp_path)
    assert result.returncode == 0
    assert "Usage: scripts/download_models.sh" in result.stdout
    for flag in ("--model", "--quant", "--repo-4b", "--repo-08b", "--revision", "--dry-run"):
        assert flag in result.stdout


def test_dry_run_model_4b(tmp_path):
    result = run_script(
        ["--dry-run", "--model", "4b"],
        tmp_path,
        sav_env_json='{"vram_free_mb": 24000}',
    )
    assert result.returncode == 0, result.stderr
    assert_gguf_url(result, REPO_4B, "q8_0")
    assert GGUF_4B.format(quant="q8_0") in result.stdout
    for name in TOKENIZER_4B_FILES:
        assert f"resolve/main/merged/{name}" in result.stdout
        assert f"{MERGED_4B}/{name}" in result.stdout
    # A 4b-only download must not touch the 0.8b artifacts.
    assert "sav-0.8b" not in result.stdout


def test_dry_run_model_08b(tmp_path):
    result = run_script(["--dry-run", "--model", "0.8b"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert f"{DEFAULT_HF_BASE}/{REPO_08B}/resolve/main/gguf/sav-0.8b-q8_0.gguf" in result.stdout
    assert GGUF_08B in result.stdout
    for name in TOKENIZER_08B_FILES:
        assert f"resolve/main/merged/{name}" in result.stdout
        assert f"{MERGED_08B}/{name}" in result.stdout
    # The 0.8b tokenizer set has no BPE vocab/merges files.
    assert "vocab.json" not in result.stdout
    assert "merges.txt" not in result.stdout
    # A 0.8b-only download must not touch the 4b artifacts.
    assert "sav-4b" not in result.stdout


def test_dry_run_cascade(tmp_path):
    result = run_script(
        ["--dry-run", "--model", "cascade"],
        tmp_path,
        sav_env_json='{"vram_free_mb": 24000}',
    )
    assert result.returncode == 0, result.stderr
    assert f"{DEFAULT_HF_BASE}/{REPO_08B}/resolve/main/gguf/sav-0.8b-q8_0.gguf" in result.stdout
    assert_gguf_url(result, REPO_4B, "q8_0")
    assert GGUF_08B in result.stdout
    assert GGUF_4B.format(quant="q8_0") in result.stdout
    assert f"{MERGED_08B}/tokenizer.json" in result.stdout
    assert f"{MERGED_4B}/merges.txt" in result.stdout
    assert "dry-run complete" in result.stdout


def test_dry_run_cascade_explicit_quant(tmp_path):
    result = run_script(
        ["--dry-run", "--model", "cascade", "--quant", "q4_k_m"],
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    # The explicit quant applies to the 4b heavy model; the fast model stays q8_0.
    assert GGUF_4B.format(quant="q4_k_m") in result.stdout
    assert GGUF_08B in result.stdout
    assert "sav-0.8b-q4_k_m" not in result.stdout


def test_dry_run_standalone_08b_explicit_quant(tmp_path):
    result = run_script(["--dry-run", "--model", "0.8b", "--quant", "q4_k_m"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert "var/gguf/sav-0.8b-q4_k_m.gguf" in result.stdout
    assert "sav-0.8b-q8_0.gguf" not in result.stdout


@pytest.mark.parametrize("quant", ["q6_k", "q5_k_m"])
def test_model_08b_rejects_unsupported_quants(tmp_path, quant):
    # Sav-0.8B publishes only q8_0 and q4_k_m artifacts.
    result = run_script(["--model", "0.8b", "--quant", quant], tmp_path)
    assert result.returncode != 0
    assert (
        f"Sav-0.8B only supports --quant auto, q8_0, or q4_k_m (got: {quant})"
        in result.stderr
    )


@pytest.mark.parametrize("quant", ["q6_k", "q5_k_m"])
def test_model_cascade_allows_all_quants_for_4b(tmp_path, quant):
    # cascade/all keep the 0.8b fast model at q8_0, so q6_k/q5_k_m remain
    # valid for the 4b heavy model.
    result = run_script(["--dry-run", "--model", "cascade", "--quant", quant], tmp_path)
    assert result.returncode == 0, result.stderr
    assert GGUF_4B.format(quant=quant) in result.stdout
    assert GGUF_08B in result.stdout


def test_dry_run_custom_repos(tmp_path):
    result = run_script(
        [
            "--dry-run",
            "--model",
            "cascade",
            "--repo-4b",
            "custom/org-sav-4b",
            "--repo-08b",
            "custom/org-sav-08b",
            "--quant",
            "q6_k",
        ],
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert f"{DEFAULT_HF_BASE}/custom/org-sav-4b/resolve/main/gguf/sav-4b-q6_k.gguf" in (
        result.stdout
    )
    assert f"{DEFAULT_HF_BASE}/custom/org-sav-08b/resolve/main/gguf/sav-0.8b-q8_0.gguf" in (
        result.stdout
    )
    assert REPO_4B not in result.stdout
    assert REPO_08B not in result.stdout


def test_dry_run_custom_revision_and_env_base(tmp_path):
    result = run_script(
        ["--dry-run", "--model", "4b", "--revision", "v1.0", "--quant", "q8_0"],
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert f"{REPO_4B}/resolve/v1.0/gguf/sav-4b-q8_0.gguf" in result.stdout


@pytest.mark.parametrize(
    ("vram_json", "expected_quant"),
    [
        ('{"vram_free_mb": 24000}', "q8_0"),
        ('{"vram_free_mb": 5500}', "q6_k"),
        ('{"vram_free_mb": 5000}', "q5_k_m"),
        ('{"vram_free_mb": 4600}', "q4_k_m"),
        ('{"vram_free_mb": 0}', "q4_k_m"),
        ('{"vram_free_mb": null}', "q5_k_m"),
        ("{}", "q5_k_m"),
        (None, "q5_k_m"),
    ],
)
def test_vram_auto_quant_4b(tmp_path, vram_json, expected_quant):
    result = run_script(["--dry-run", "--model", "4b"], tmp_path, sav_env_json=vram_json)
    assert result.returncode == 0, result.stderr
    assert GGUF_4B.format(quant=expected_quant) in result.stdout, result.stdout
    # Exactly one 4b GGUF target is resolved.
    gguf_lines = [line for line in result.stdout.splitlines() if "sav-4b-" in line]
    gguf_targets = {line.split("-> ", 1)[1] for line in gguf_lines if "-> " in line}
    assert len(gguf_targets) == 1


@pytest.mark.parametrize(
    ("free_vram", "expected_quant"),
    [
        (24000, "q8_0"),
        (6300, "q6_k"),
        (5800, "q5_k_m"),
        (5000, "q4_k_m"),
    ],
)
def test_vram_auto_quant_cascade(tmp_path, free_vram, expected_quant):
    # Cascade reserves extra VRAM for the 0.8b fast model, so the same free
    # VRAM picks a smaller 4b quant than a standalone 4b download.
    result = run_script(
        ["--dry-run", "--model", "cascade"],
        tmp_path,
        sav_env_json=f'{{"vram_free_mb": {free_vram}}}',
    )
    assert result.returncode == 0, result.stderr
    assert GGUF_4B.format(quant=expected_quant) in result.stdout, result.stdout
    # The fast model stays at q8_0 regardless of VRAM.
    assert GGUF_08B in result.stdout


def test_vram_auto_08b_ignores_vram(tmp_path):
    result = run_script(
        ["--dry-run", "--model", "0.8b"],
        tmp_path,
        sav_env_json='{"vram_free_mb": 100}',
    )
    assert result.returncode == 0, result.stderr
    assert GGUF_08B in result.stdout
    assert "sav-0.8b-q4_k_m" not in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ["--model", "bogus"],
        ["--quant", "bogus"],
        ["--model", "4b", "--quant", "fp16"],
        ["--bogus-flag"],
        ["--model"],
        ["--model", "4b", "--quant"],
        ["--dry-run", "--model"],
    ],
)
def test_invalid_flags_exit_nonzero(tmp_path, args):
    result = run_script(args, tmp_path)
    assert result.returncode != 0
    assert "error:" in result.stderr


def copy_script_to_tmp(tmp_path: Path) -> Path:
    script_copy = tmp_path / "scripts" / "download_models.sh"
    script_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SCRIPT, script_copy)
    return script_copy


def make_fake_curl(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "fake-curl.log"
    fake = bin_dir / "curl"
    fake.write_text(
        r"""#!/usr/bin/env python3
import os
import sys
from pathlib import Path

args = sys.argv[1:]
log = Path(os.environ["FAKE_CURL_LOG"])
with log.open("a", encoding="utf-8") as handle:
    for index, arg in enumerate(args):
        handle.write(f"argv[{index}]={arg}\n")
    if "-K" in args:
        config = Path(args[args.index("-K") + 1])
        handle.write(f"config_path={config}\n")
        handle.write(f"config_exists={config.exists()}\n")
        if config.exists():
            handle.write(f"config_mode={oct(config.stat().st_mode & 0o777)}\n")
            handle.write("config_content=" + config.read_text(encoding="utf-8") + "\n")
if "-o" in args:
    Path(args[args.index("-o") + 1]).write_text("x", encoding="utf-8")
print("200", end="")
""",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    return bin_dir, log


def test_hf_token_uses_curl_config_file_not_argv_and_is_cleaned_up(tmp_path):
    script_copy = copy_script_to_tmp(tmp_path)
    bin_dir, log = make_fake_curl(tmp_path)
    token = 'tok\\en"quote'
    env = {
        "HF_TOKEN": token,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAKE_CURL_LOG": str(log),
    }

    result = run_script(
        ["--model", "0.8b", "--quant", "q8_0"],
        tmp_path,
        env_override=env,
        script_path=script_copy,
    )

    assert result.returncode == 0, result.stderr
    lines = log.read_text(encoding="utf-8").splitlines()
    argv_lines = [line for line in lines if line.startswith("argv[")]
    assert argv_lines
    assert not any(token in line for line in argv_lines)
    assert not any(line.endswith("=-H") for line in argv_lines)
    assert "config_exists=True" in lines
    assert "config_mode=0o600" in lines
    config_paths = [line.removeprefix("config_path=") for line in lines if line.startswith("config_path=")]
    assert config_paths
    assert all(not Path(config_path).exists() for config_path in config_paths)


def test_hf_token_with_newline_is_rejected_before_curl(tmp_path):
    script_copy = copy_script_to_tmp(tmp_path)
    bin_dir, log = make_fake_curl(tmp_path)
    env = {
        "HF_TOKEN": "bad\ntoken",
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAKE_CURL_LOG": str(log),
    }

    result = run_script(
        ["--model", "0.8b", "--quant", "q8_0"],
        tmp_path,
        env_override=env,
        script_path=script_copy,
    )

    assert result.returncode != 0
    assert "HF_TOKEN" in result.stderr
    assert "newline" in result.stderr
    assert not log.exists() or not log.read_text(encoding="utf-8")


def test_downloader_source_never_uses_bearer_header_argv_or_empty_auth_array():
    source = SCRIPT.read_text(encoding="utf-8")

    assert 'auth=(-H "Authorization: Bearer' not in source
    assert '"${auth[@]}"' not in source
    assert '-H "Authorization: Bearer' not in source
    assert '-K "$auth_cfg"' in source
    assert 'chmod 600 "$auth_cfg"' in source

