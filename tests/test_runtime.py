import json
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sav import runtime as runtime_module
from sav.runtime import (
    RuntimeInfo,
    collect_runtime_info,
    detect_llama_backend,
    effective_llama_backend,
    main,
    parse_llama_devices,
    recommend_llama_args,
    recommended_install_backend,
    select_gguf_for_vram,
    select_llama_release_assets,
)


def make_asset(name: str) -> dict:
    return {"name": name, "browser_download_url": f"https://example.com/{name}"}


def release_assets() -> list[dict]:
    return [
        make_asset("llama-b6475-bin-ubuntu-x64.tar.gz"),
        make_asset("llama-b6475-bin-ubuntu-vulkan-x64.tar.gz"),
        make_asset("llama-b6475-bin-ubuntu-vulkan-arm64.tar.gz"),
        make_asset("llama-b6475-bin-ubuntu-cuda-12.8-x64.tar.gz"),
        make_asset("llama-b6475-bin-ubuntu-cuda-13.5-x64.tar.gz"),
        make_asset("llama-b6475-bin-ubuntu-cuda-12.8-arm64.tar.gz"),
        make_asset("cudart-llama-b6475-bin-ubuntu-cuda-12.8-x64.tar.gz"),
        make_asset("cudart-llama-b6475-bin-ubuntu-cuda-13.5-x64.tar.gz"),
        make_asset("cudart-llama-b6475-bin-ubuntu-cuda-12.8-arm64.tar.gz"),
        make_asset("llama-b6475-bin-ubuntu-rocm-6.2-x64.tar.gz"),
        make_asset("llama-b6475-bin-ubuntu-sycl-fp16-x64.tar.gz"),
        make_asset("llama-b6475-bin-ubuntu-arm64.tar.gz"),
        make_asset("llama-b6475-bin-macos-arm64.tar.gz"),
        make_asset("llama-b6475-bin-macos-x64.tar.gz"),
        make_asset("llama-b6475-bin-win-cuda-12.8-x64.zip"),
        make_asset("cudart-llama-b6475-bin-win-cuda-12.8-x64.zip"),
        make_asset("llama-b6475-bin-win-cpu-x64.zip"),
        make_asset("llama-b6475-bin-win-vulkan-x64.zip"),
        make_asset("llama-b6475-bin-win-rocm-6.2-x64.zip"),
    ]


def selected_names(assets: list[dict]) -> list[str]:
    return [asset["name"] for asset in assets]


# ---------------------------------------------------------------------------
# select_llama_release_assets
# ---------------------------------------------------------------------------


def test_select_assets_linux_cuda_135_driver_picks_135_main_and_cudart():
    assets = select_llama_release_assets(
        release_assets(),
        system="linux",
        machine="x86_64",
        backend="cuda",
        cuda_version="13.5",
    )
    assert selected_names(assets) == [
        "llama-b6475-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "cudart-llama-b6475-bin-ubuntu-cuda-13.5-x64.tar.gz",
    ]


def test_select_assets_linux_cuda_128_driver_picks_128_main_and_cudart():
    assets = select_llama_release_assets(
        release_assets(),
        system="linux",
        machine="x86_64",
        backend="cuda",
        cuda_version="12.8",
    )
    assert selected_names(assets) == [
        "llama-b6475-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "cudart-llama-b6475-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ]


def test_select_assets_linux_cuda_130_driver_prefers_13x_toolkit():
    assets = select_llama_release_assets(
        release_assets(),
        system="linux",
        machine="x86_64",
        backend="cuda",
        cuda_version="13.0",
    )
    assert selected_names(assets) == [
        "llama-b6475-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "cudart-llama-b6475-bin-ubuntu-cuda-13.5-x64.tar.gz",
    ]


def test_select_assets_linux_cuda_118_driver_rejects_newer_major_only_assets():
    # A CUDA 11.8 driver cannot run 12.x/13.x binaries; without a CPU build
    # to fall back to, no asset may be selected.
    assets = select_llama_release_assets(
        [
            make_asset("llama-b6475-bin-ubuntu-cuda-12.4-x64.tar.gz"),
            make_asset("llama-b6475-bin-ubuntu-cuda-13.5-x64.tar.gz"),
        ],
        system="linux",
        machine="x86_64",
        backend="cuda",
        cuda_version="11.8",
    )
    assert assets == []


def test_select_assets_linux_cuda_130_driver_with_only_124_asset_picks_124():
    # A CUDA 13.x driver also runs 12.x toolkit builds (lower major wins).
    assets = select_llama_release_assets(
        [
            make_asset("llama-b6475-bin-ubuntu-cuda-12.4-x64.tar.gz"),
            make_asset("cudart-llama-b6475-bin-ubuntu-cuda-12.4-x64.tar.gz"),
        ],
        system="linux",
        machine="x86_64",
        backend="cuda",
        cuda_version="13.0",
    )
    assert selected_names(assets) == [
        "llama-b6475-bin-ubuntu-cuda-12.4-x64.tar.gz",
        "cudart-llama-b6475-bin-ubuntu-cuda-12.4-x64.tar.gz",
    ]


def test_select_assets_linux_cuda_without_driver_info_falls_back_to_highest():
    assets = select_llama_release_assets(
        release_assets(),
        system="linux",
        machine="x86_64",
        backend="cuda",
        cuda_version=None,
    )
    assert selected_names(assets) == [
        "llama-b6475-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "cudart-llama-b6475-bin-ubuntu-cuda-13.5-x64.tar.gz",
    ]


def test_select_assets_linux_rocm_sycl_vulkan_cpu():
    assets = select_llama_release_assets(
        release_assets(), system="linux", machine="x86_64", backend="rocm"
    )
    assert selected_names(assets) == ["llama-b6475-bin-ubuntu-rocm-6.2-x64.tar.gz"]
    assets = select_llama_release_assets(
        release_assets(), system="linux", machine="x86_64", backend="sycl"
    )
    assert selected_names(assets) == ["llama-b6475-bin-ubuntu-sycl-fp16-x64.tar.gz"]
    assets = select_llama_release_assets(
        release_assets(), system="linux", machine="x86_64", backend="vulkan"
    )
    assert selected_names(assets) == ["llama-b6475-bin-ubuntu-vulkan-x64.tar.gz"]
    assets = select_llama_release_assets(
        release_assets(), system="linux", machine="x86_64", backend="cpu"
    )
    assert selected_names(assets) == ["llama-b6475-bin-ubuntu-x64.tar.gz"]


def test_select_assets_linux_arm64_cuda_vulkan_cpu():
    assets = select_llama_release_assets(
        release_assets(),
        system="linux",
        machine="arm64",
        backend="cuda",
        cuda_version="12.8",
    )
    assert selected_names(assets) == [
        "llama-b6475-bin-ubuntu-cuda-12.8-arm64.tar.gz",
        "cudart-llama-b6475-bin-ubuntu-cuda-12.8-arm64.tar.gz",
    ]
    assets = select_llama_release_assets(
        release_assets(), system="linux", machine="arm64", backend="vulkan"
    )
    assert selected_names(assets) == ["llama-b6475-bin-ubuntu-vulkan-arm64.tar.gz"]
    assets = select_llama_release_assets(
        release_assets(), system="linux", machine="arm64", backend="cpu"
    )
    assert selected_names(assets) == ["llama-b6475-bin-ubuntu-arm64.tar.gz"]


def test_select_assets_macos_arm64_metal_or_cpu_pick_the_metal_build():
    for backend in ("metal", "cpu"):
        assets = select_llama_release_assets(
            release_assets(), system="darwin", machine="arm64", backend=backend
        )
        assert selected_names(assets) == ["llama-b6475-bin-macos-arm64.tar.gz"]
    assets = select_llama_release_assets(
        release_assets(), system="darwin", machine="x86_64", backend="cpu"
    )
    assert selected_names(assets) == ["llama-b6475-bin-macos-x64.tar.gz"]


def test_select_assets_windows_cuda_and_cpu():
    assets = select_llama_release_assets(
        release_assets(),
        system="windows",
        machine="x86_64",
        backend="cuda",
        cuda_version="12.8",
    )
    assert selected_names(assets) == [
        "llama-b6475-bin-win-cuda-12.8-x64.zip",
        "cudart-llama-b6475-bin-win-cuda-12.8-x64.zip",
    ]
    assets = select_llama_release_assets(
        release_assets(), system="windows", machine="x86_64", backend="cpu"
    )
    assert selected_names(assets) == ["llama-b6475-bin-win-cpu-x64.zip"]


def b12977_assets() -> list[dict]:
    """Real ggml-org/llama.cpp b12977 release asset names (verified upstream)."""
    return [
        make_asset("llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz"),
        make_asset("cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz"),
        make_asset("llama-b12977-bin-ubuntu-cuda-13.5-x64.tar.gz"),
        make_asset("cudart-llama-b12977-bin-ubuntu-cuda-13.5-x64.tar.gz"),
        make_asset("llama-b12977-bin-ubuntu-x64.tar.gz"),
        make_asset("llama-b12977-bin-win-cuda-12.4-x64.zip"),
        make_asset("cudart-llama-bin-win-cuda-12.4-x64.zip"),
        make_asset("llama-b12977-bin-win-cuda-13.5-x64.zip"),
        make_asset("cudart-llama-bin-win-cuda-13.5-x64.zip"),
        make_asset("llama-b12977-bin-win-cuda-13.5-arm64.zip"),
        make_asset("cudart-llama-bin-win-cuda-13.5-arm64.zip"),
        make_asset("llama-b12977-bin-win-cpu-x64.zip"),
        make_asset("llama-b12977-bin-win-cpu-arm64.zip"),
        make_asset("llama-b12977-bin-win-vulkan-x64.zip"),
        make_asset("llama-b12977-bin-win-vulkan-arm64.zip"),
        make_asset("llama-b12977-bin-win-rocm-10.0-x64.zip"),
        make_asset("llama-b12977-bin-win-sycl-x64.zip"),
    ]


def test_select_assets_b12977_windows_cuda_returns_untagged_cudart_too():
    assets = select_llama_release_assets(
        b12977_assets(),
        system="windows",
        machine="x86_64",
        backend="cuda",
        cuda_version="12.4",
    )
    assert selected_names(assets) == [
        "llama-b12977-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
    ]


def test_select_assets_b12977_windows_cuda_legacy_tagged_cudart_still_matches():
    assets = select_llama_release_assets(
        [
            make_asset("llama-b12977-bin-win-cuda-12.4-x64.zip"),
            make_asset("cudart-llama-b12977-bin-win-cuda-12.4-x64.zip"),
            make_asset("llama-b12977-bin-win-cpu-x64.zip"),
        ],
        system="windows",
        machine="x86_64",
        backend="cuda",
        cuda_version="12.4",
    )
    assert selected_names(assets) == [
        "llama-b12977-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-b12977-bin-win-cuda-12.4-x64.zip",
    ]


def test_select_assets_b12977_windows_arm64_cuda_cpu_vulkan():
    assets = select_llama_release_assets(
        b12977_assets(),
        system="windows",
        machine="arm64",
        backend="cuda",
        cuda_version="13.5",
    )
    assert selected_names(assets) == [
        "llama-b12977-bin-win-cuda-13.5-arm64.zip",
        "cudart-llama-bin-win-cuda-13.5-arm64.zip",
    ]
    assets = select_llama_release_assets(
        b12977_assets(), system="windows", machine="arm64", backend="cpu"
    )
    assert selected_names(assets) == ["llama-b12977-bin-win-cpu-arm64.zip"]
    assets = select_llama_release_assets(
        b12977_assets(), system="windows", machine="arm64", backend="vulkan"
    )
    assert selected_names(assets) == ["llama-b12977-bin-win-vulkan-arm64.zip"]


def test_select_assets_b12977_windows_rocm_sycl_and_linux_cudart():
    assets = select_llama_release_assets(
        b12977_assets(), system="windows", machine="x86_64", backend="rocm"
    )
    assert selected_names(assets) == ["llama-b12977-bin-win-rocm-10.0-x64.zip"]
    assets = select_llama_release_assets(
        b12977_assets(), system="windows", machine="x86_64", backend="sycl"
    )
    assert selected_names(assets) == ["llama-b12977-bin-win-sycl-x64.zip"]
    assets = select_llama_release_assets(
        b12977_assets(),
        system="linux",
        machine="x86_64",
        backend="cuda",
        cuda_version="12.8",
    )
    assert selected_names(assets) == [
        "llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ]


def test_select_assets_cuda_build_missing_falls_back_to_cpu_build():
    assets = select_llama_release_assets(
        [make_asset("llama-b6475-bin-ubuntu-x64.tar.gz")],
        system="linux",
        machine="x86_64",
        backend="cuda",
        cuda_version="12.8",
    )
    assert selected_names(assets) == ["llama-b6475-bin-ubuntu-x64.tar.gz"]


def test_select_assets_unsupported_machine_returns_empty():
    assets = select_llama_release_assets(
        release_assets(), system="linux", machine="riscv64", backend="cpu"
    )
    assert assets == []


# ---------------------------------------------------------------------------
# recommend_llama_args
# ---------------------------------------------------------------------------


def test_recommend_llama_args_cuda():
    info = RuntimeInfo(system="linux", machine="x86_64", cpu_count=16, llama_backend="cuda")
    assert recommend_llama_args(info, model_size_mb=4600, slots=2, ctx_size=8192) == [
        "-fa",
        "auto",
        "-ngl",
        "99",
        "-c",
        "8192",
        "-b",
        "2048",
        "-ub",
        "1024",
        "-np",
        "2",
    ]


def test_recommend_llama_args_cuda_tight_vram_steps_down_to_ub_512():
    info = RuntimeInfo(
        system="linux",
        machine="x86_64",
        llama_backend="cuda",
        vram_total_mb=8192,
        vram_free_mb=4963,
    )
    args = recommend_llama_args(info, model_size_mb=4600)
    assert args[args.index("-ub") + 1] == "512"
    assert args[args.index("-ngl") + 1] == "99"


def test_recommend_llama_args_cuda_ample_vram_keeps_ub_1024():
    info = RuntimeInfo(
        system="linux",
        machine="x86_64",
        llama_backend="cuda",
        vram_total_mb=24564,
        vram_free_mb=24000,
    )
    args = recommend_llama_args(info, model_size_mb=4600)
    assert args[args.index("-ub") + 1] == "1024"


def test_recommend_llama_args_vulkan_tight_vram_uses_ub_512():
    info = RuntimeInfo(
        system="linux",
        machine="x86_64",
        llama_backend="vulkan",
        vram_total_mb=8192,
        vram_free_mb=2000,
    )
    args = recommend_llama_args(info, model_size_mb=4600)
    assert args[args.index("-ub") + 1] == "512"
    assert args[args.index("-ngl") + 1] == "99"
    assert args[args.index("-fa") + 1] == "auto"


def test_recommend_llama_args_vulkan_ample_vram_uses_ub_1024():
    info = RuntimeInfo(
        system="linux",
        machine="x86_64",
        llama_backend="vulkan",
        vram_total_mb=24576,
        vram_free_mb=8192,
    )
    args = recommend_llama_args(info, model_size_mb=4600)
    assert args[args.index("-ub") + 1] == "1024"


def test_recommend_llama_args_vulkan_unknown_vram_stays_safe():
    info = RuntimeInfo(system="linux", machine="x86_64", llama_backend="vulkan")
    args = recommend_llama_args(info, model_size_mb=4600)
    assert args[args.index("-ub") + 1] == "512"


def test_recommend_llama_args_metal_and_sycl():
    metal = RuntimeInfo(system="darwin", machine="arm64", llama_backend="metal")
    args = recommend_llama_args(metal)
    assert args[args.index("-ub") + 1] == "1024"
    assert args[args.index("-ngl") + 1] == "99"
    assert "-t" not in args
    sycl_unknown = RuntimeInfo(system="linux", machine="x86_64", llama_backend="sycl")
    args = recommend_llama_args(sycl_unknown, model_size_mb=4600)
    assert args[args.index("-ub") + 1] == "512"
    sycl_ample = RuntimeInfo(
        system="linux", machine="x86_64", llama_backend="sycl", vram_free_mb=8192
    )
    args = recommend_llama_args(sycl_ample, model_size_mb=4600)
    assert args[args.index("-ub") + 1] == "1024"


def test_recommend_llama_args_cpu_uses_ngl_zero_and_half_core_threads():
    info = RuntimeInfo(system="linux", machine="x86_64", cpu_count=16, llama_backend="cpu")
    args = recommend_llama_args(info)
    assert args[args.index("-ngl") + 1] == "0"
    assert args[args.index("-t") + 1] == "8"
    assert args[args.index("-ub") + 1] == "1024"
    single = RuntimeInfo(cpu_count=1, llama_backend="cpu")
    args = recommend_llama_args(single)
    assert args[args.index("-t") + 1] == "1"


def test_recommend_llama_args_missing_backend_infers_from_gpu_vendor():
    info = RuntimeInfo(gpu_vendor="nvidia", llama_backend="missing")
    args = recommend_llama_args(info)
    assert args[args.index("-ngl") + 1] == "99"
    info = RuntimeInfo(gpu_vendor="none", llama_backend="missing")
    args = recommend_llama_args(info)
    assert args[args.index("-ngl") + 1] == "0"
    assert "-t" in args


def test_effective_llama_backend_maps_missing_to_vendor_guess():
    assert effective_llama_backend(RuntimeInfo(gpu_vendor="apple", llama_backend="missing")) == "metal"
    assert effective_llama_backend(RuntimeInfo(gpu_vendor="amd", llama_backend="missing")) == "rocm"
    assert effective_llama_backend(RuntimeInfo(llama_backend="vulkan")) == "vulkan"


def test_effective_llama_backend_gpu_hint_wins_over_vendor_guess():
    # Fresh AMD host without ROCm tools but with a hardware Vulkan device.
    info = RuntimeInfo(gpu_vendor="amd", llama_backend="missing", gpu_backend_hint="vulkan")
    assert effective_llama_backend(info) == "vulkan"
    # Backward compatibility: no hint keeps the historical vendor mapping.
    info = RuntimeInfo(gpu_vendor="amd", llama_backend="missing")
    assert effective_llama_backend(info) == "rocm"
    # An installed binary always wins over the fresh-host hint.
    info = RuntimeInfo(gpu_vendor="amd", llama_backend="cpu", gpu_backend_hint="vulkan")
    assert effective_llama_backend(info) == "cpu"


# ---------------------------------------------------------------------------
# recommended_install_backend (setup_llama_server.sh --backend auto)
# ---------------------------------------------------------------------------


def test_recommended_install_backend_fresh_amd_vulkan_host_picks_vulkan():
    # Fresh Vulkan-only AMD host: the gpu_backend_hint must win over the
    # static amd->rocm vendor map.
    info = RuntimeInfo(gpu_vendor="amd", llama_backend="missing", gpu_backend_hint="vulkan")
    assert recommended_install_backend(info) == "vulkan"


def test_recommended_install_backend_unknown_vendor_vulkan_host_picks_vulkan():
    info = RuntimeInfo(gpu_vendor="unknown", llama_backend="missing", gpu_backend_hint="vulkan")
    assert recommended_install_backend(info) == "vulkan"


def test_recommended_install_backend_fresh_amd_rocm_host_picks_rocm():
    info = RuntimeInfo(gpu_vendor="amd", llama_backend="missing", gpu_backend_hint="rocm")
    assert recommended_install_backend(info) == "rocm"


def test_recommended_install_backend_nvidia_with_vulkan_binary_upgrades_to_cuda():
    # An NVIDIA GPU upgrades to CUDA even when the existing llama-server
    # was a Vulkan (or CPU) build.
    info = RuntimeInfo(gpu_vendor="nvidia", llama_backend="vulkan")
    assert recommended_install_backend(info) == "cuda"
    info = RuntimeInfo(gpu_vendor="nvidia", llama_backend="missing", gpu_backend_hint="vulkan")
    assert recommended_install_backend(info) == "cuda"


def test_recommended_install_backend_apple_silicon_picks_metal():
    info = RuntimeInfo(gpu_vendor="apple", llama_backend="missing")
    assert recommended_install_backend(info) == "metal"


def test_recommended_install_backend_cpu_only_picks_cpu():
    info = RuntimeInfo(gpu_vendor="none", llama_backend="missing")
    assert recommended_install_backend(info) == "cpu"


def test_recommended_install_backend_keeps_installed_non_nvidia_backend():
    # Non-NVIDIA hosts keep the backend of the binary they already run.
    info = RuntimeInfo(gpu_vendor="amd", llama_backend="cpu")
    assert recommended_install_backend(info) == "cpu"
    info = RuntimeInfo(gpu_vendor="none", llama_backend="vulkan")
    assert recommended_install_backend(info) == "vulkan"


# ---------------------------------------------------------------------------
# select_gguf_for_vram
# ---------------------------------------------------------------------------


def write_gguf(path: Path, size_mb: int) -> Path:
    """Create a sparse GGUF-sized file without allocating real disk space."""
    path.touch()
    os.truncate(path, size_mb * 1024 * 1024)
    return path


def heavy_gguf_candidates(tmp_path: Path) -> list[Path]:
    """Heavy candidates in priority order: Q8_0 > Q5_K_M > Q6_K > Q4_K_M > Sav-2B."""
    return [
        write_gguf(tmp_path / "sav-4b-q8_0.gguf", 4397),
        write_gguf(tmp_path / "sav-4b-q5_k_m.gguf", 3031),
        write_gguf(tmp_path / "sav-4b-q6_k.gguf", 3398),
        write_gguf(tmp_path / "sav-4b-q4_k_m.gguf", 2608),
        write_gguf(tmp_path / "sav-2b-q4_k_m.gguf", 1520),
    ]


def test_select_gguf_ample_vram_picks_first_candidate(tmp_path):
    candidates = heavy_gguf_candidates(tmp_path)
    assert select_gguf_for_vram(candidates, vram_free_mb=12000) == str(candidates[0])


def test_select_gguf_busy_8gb_vram_skips_q8_and_q6_picks_q5_k_m(tmp_path):
    candidates = heavy_gguf_candidates(tmp_path)
    # 4900 MiB free - 1800 MiB reserved = 3100 MiB budget: Q8_0 (4397) and
    # Q6_K (3398) do not fit, Q5_K_M (3031) does.
    selected = select_gguf_for_vram(candidates, vram_free_mb=4900, reserved_mb=1800)
    assert selected == str(candidates[1])


def test_select_gguf_tiny_vram_falls_back_to_smallest_candidate(tmp_path):
    candidates = heavy_gguf_candidates(tmp_path)
    # 2500 MiB free - 1600 MiB reserved = 900 MiB budget: nothing fits, so the
    # smallest existing candidate (Sav-2B Q4_K_M) wins over None.
    selected = select_gguf_for_vram(candidates, vram_free_mb=2500)
    assert selected == str(candidates[4])


def test_select_gguf_unknown_vram_picks_first_existing_candidate(tmp_path):
    candidates = heavy_gguf_candidates(tmp_path)
    missing = tmp_path / "sav-4b-v3-q8_0.gguf"
    selected = select_gguf_for_vram([missing, *candidates], vram_free_mb=None)
    assert selected == str(candidates[0])


def test_select_gguf_without_existing_candidates_returns_none(tmp_path):
    assert select_gguf_for_vram([tmp_path / "missing.gguf"], vram_free_mb=12000) is None
    assert select_gguf_for_vram([], vram_free_mb=None) is None


# ---------------------------------------------------------------------------
# sav-env CLI --pick-gguf
# ---------------------------------------------------------------------------


def test_cli_pick_gguf_with_vram_free_mb_override(monkeypatch, capsys, tmp_path):
    candidates = heavy_gguf_candidates(tmp_path)
    main(
        [
            "--pick-gguf",
            *[str(candidate) for candidate in candidates],
            "--vram-free-mb",
            "4900",
            "--reserved-mb",
            "1800",
        ]
    )
    assert capsys.readouterr().out.strip() == str(candidates[1])


def test_cli_pick_gguf_uses_detected_vram_free_mb(monkeypatch, capsys, tmp_path):
    patch_info(monkeypatch, RuntimeInfo(vram_total_mb=8192, vram_free_mb=4900))
    candidates = heavy_gguf_candidates(tmp_path)
    main(["--pick-gguf", *[str(candidate) for candidate in candidates], "--reserved-mb", "1800"])
    assert capsys.readouterr().out.strip() == str(candidates[1])


def test_cli_pick_gguf_default_reserved_mb_picks_first_on_ample_vram(
    monkeypatch, capsys, tmp_path
):
    candidates = heavy_gguf_candidates(tmp_path)
    main(["--pick-gguf", *[str(candidate) for candidate in candidates], "--vram-free-mb", "12000"])
    assert capsys.readouterr().out.strip() == str(candidates[0])


def test_cli_pick_gguf_no_existing_candidate_exits_nonzero(monkeypatch, capsys, tmp_path):
    patch_info(monkeypatch, RuntimeInfo(vram_free_mb=4900))
    with pytest.raises(SystemExit) as exc_info:
        main(["--pick-gguf", str(tmp_path / "missing.gguf")])
    assert exc_info.value.code == 1
    assert "no existing GGUF candidate" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# setup_llama_server.sh flatten step (symlink preservation)
# ---------------------------------------------------------------------------


def extract_flatten_block() -> str:
    """Pull the real flatten block out of scripts/setup_llama_server.sh."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "setup_llama_server.sh"
    text = script.read_text(encoding="utf-8")
    start = text.index("# --- flatten-extracted begin")
    end = text.index("# --- flatten-extracted end")
    return text[start:end]


def test_setup_script_flatten_preserves_soname_symlinks(tmp_path):
    block = extract_flatten_block()
    extract = tmp_path / "extract_1" / "build" / "bin"
    extract.mkdir(parents=True)
    (extract / "libggml.so.1.2.0").write_bytes(b"ggml")
    (extract / "libggml-base.so.1.2.0").write_bytes(b"ggml-base")
    (extract / "libllama.so.1.1.1").write_bytes(b"llama")
    (extract / "libllama-common.so.1.1.1").write_bytes(b"llama-common")
    (extract / "libmtmd.so.1.1.1").write_bytes(b"mtmd")
    os.symlink("libggml.so.1.2.0", extract / "libggml.so.1")
    os.symlink("libggml.so.1", extract / "libggml.so")
    os.symlink("libggml-base.so.1.2.0", extract / "libggml-base.so.1")
    os.symlink("libllama.so.1.1.1", extract / "libllama.so.1")
    os.symlink("libllama-common.so.1.1.1", extract / "libllama-common.so.1")
    os.symlink("libmtmd.so.1.1.1", extract / "libmtmd.so.1")
    (extract / "llama-server").write_bytes(b"#!/bin/sh\nexit 0\n")
    (extract / "llama-server").chmod(0o755)
    os.symlink("does-not-exist", extract / "broken-link")

    dest = tmp_path / "bin"
    dest.mkdir()

    def run_flatten() -> None:
        subprocess.run(
            ["bash", "-c", block],
            check=True,
            env={**os.environ, "TMP_DIR": str(tmp_path), "DEST": str(dest)},
        )

    run_flatten()

    # Every SONAME symlink survives the flatten with its target intact.
    for link, target in [
        ("libggml.so.1", "libggml.so.1.2.0"),
        ("libggml.so", "libggml.so.1"),
        ("libggml-base.so.1", "libggml-base.so.1.2.0"),
        ("libllama.so.1", "libllama.so.1.1.1"),
        ("libllama-common.so.1", "libllama-common.so.1.1.1"),
        ("libmtmd.so.1", "libmtmd.so.1.1.1"),
    ]:
        assert (dest / link).is_symlink(), f"{link} lost its symlink in $DEST"
        assert os.readlink(dest / link) == target
    # The full chain resolves inside $DEST, not against system libraries.
    assert (dest / "libggml.so").resolve() == (dest / "libggml.so.1.2.0").resolve()
    # Executables are copied as regular files; broken symlinks are skipped.
    assert (dest / "llama-server").is_file() and not (dest / "llama-server").is_symlink()
    assert os.access(dest / "llama-server", os.X_OK)
    assert not (dest / "broken-link").exists()

    # Re-running is idempotent: a stale regular file in $DEST is replaced by
    # the symlink again, not merged or left behind.
    (dest / "libggml.so.1").unlink()
    (dest / "libggml.so.1").write_bytes(b"stale regular file")
    run_flatten()
    assert (dest / "libggml.so.1").is_symlink()
    assert os.readlink(dest / "libggml.so.1") == "libggml.so.1.2.0"
    assert (dest / "llama-server").is_file()


def test_setup_script_flatten_copies_non_exec_windows_exe(tmp_path):
    # Regression: upstream Windows .zip entries have Unix mode 0o0 (extracted
    # as 0o644), so the -x gate used to skip llama-server.exe entirely.
    src = tmp_path / "src" / "build" / "bin"
    src.mkdir(parents=True)
    (src / "llama-server.exe").write_bytes(b"MZ dummy exe")
    (src / "ggml.dll").write_bytes(b"dll")

    archive = tmp_path / "1_llama-b6475-bin-win-cuda-x64.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.write(src / "llama-server.exe", arcname="build/bin/llama-server.exe")
        bundle.write(src / "ggml.dll", arcname="build/bin/ggml.dll")

    extract_dir = tmp_path / "extract_1"
    run_extract_archive(archive, extract_dir)
    exe = extract_dir / "build" / "bin" / "llama-server.exe"
    assert exe.is_file()
    assert not os.access(exe, os.X_OK)  # extracted as 0o644

    dest = tmp_path / "bin"
    dest.mkdir()
    block = extract_flatten_block()
    subprocess.run(
        ["bash", "-c", block],
        check=True,
        env={**os.environ, "TMP_DIR": str(tmp_path), "DEST": str(dest)},
    )

    assert (dest / "llama-server.exe").read_bytes() == b"MZ dummy exe"
    assert os.access(dest / "llama-server.exe", os.X_OK)
    assert (dest / "ggml.dll").read_bytes() == b"dll"


# ---------------------------------------------------------------------------
# setup_llama_server.sh extract_archive (extensionless .zip detection)
# ---------------------------------------------------------------------------


def extract_archive_block() -> str:
    """Pull the real extract_archive block out of scripts/setup_llama_server.sh."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "setup_llama_server.sh"
    text = script.read_text(encoding="utf-8")
    start = text.index("# --- extract-archive begin")
    end = text.index("# --- extract-archive end") + len("# --- extract-archive end")
    return text[start:end]


def run_extract_archive(archive: Path, outdir: Path) -> None:
    probe = (
        "set -euo pipefail\n"
        + extract_archive_block()
        + f'\nextract_archive "{archive}" "{outdir}"\n'
    )
    subprocess.run(
        ["bash", "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PY": sys.executable},
    )


def test_extract_archive_handles_extensionless_zip(tmp_path):
    # Regression: downloads used to lose the .zip suffix, so Windows .zip
    # archives fell through to tar -xzf (extracting 0 files). The helper
    # must detect ZIP via PK\x03\x04 magic bytes even without the suffix.
    src = tmp_path / "src" / "build" / "bin"
    src.mkdir(parents=True)
    (src / "llama-server").write_bytes(b"#!/bin/sh\nexit 0\n")
    (src / "llama-server").chmod(0o755)
    (src / "ggml.dll").write_bytes(b"dll")

    archive = tmp_path / "asset_1"  # no .zip suffix, like the old curl -o path
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.write(src / "llama-server", arcname="build/bin/llama-server")
        bundle.write(src / "ggml.dll", arcname="build/bin/ggml.dll")

    outdir = tmp_path / "extract_1"
    run_extract_archive(archive, outdir)

    assert (outdir / "build" / "bin" / "llama-server").read_bytes() == b"#!/bin/sh\nexit 0\n"
    assert (outdir / "build" / "bin" / "ggml.dll").read_bytes() == b"dll"


def test_extract_archive_handles_zipped_suffix(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "llama-server.exe").write_bytes(b"MZ dummy exe")
    archive = tmp_path / "1_llama-b6475-bin-win-cpu-x64.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.write(src / "llama-server.exe", arcname="llama-server.exe")

    outdir = tmp_path / "extract_1"
    run_extract_archive(archive, outdir)

    assert (outdir / "llama-server.exe").read_bytes() == b"MZ dummy exe"


def test_extract_archive_still_handles_tar_gz(tmp_path):
    src = tmp_path / "src" / "build" / "bin"
    src.mkdir(parents=True)
    (src / "llama-server").write_bytes(b"#!/bin/sh\nexit 0\n")
    (src / "llama-server").chmod(0o755)
    archive = tmp_path / "1_llama-b6475-bin-ubuntu-x64.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(src / "llama-server", arcname="build/bin/llama-server")

    outdir = tmp_path / "extract_1"
    run_extract_archive(archive, outdir)

    assert (outdir / "build" / "bin" / "llama-server").read_bytes() == b"#!/bin/sh\nexit 0\n"


# ---------------------------------------------------------------------------
# serve_cascade.sh SAV_PROFILE block
# ---------------------------------------------------------------------------


def extract_sav_profile_block() -> str:
    """Pull the real SAV_PROFILE block out of scripts/serve_cascade.sh."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "serve_cascade.sh"
    text = script.read_text(encoding="utf-8")
    start = text.index("# --- sav-profile begin")
    end = text.index("# --- sav-profile end")
    return text[start:end]


def run_sav_profile_block(env: dict[str, str]) -> dict[str, str]:
    """Execute the SAV_PROFILE block in bash and report the effective values."""
    probe = (
        "set -euo pipefail\n"
        + extract_sav_profile_block()
        + '\nprintf "CASCADE_THRESHOLD=%s\\nCASCADE_MAX_FAST_TOKENS=%s\\nTWICE_MAX_TOKENS=%s\\n" '
        '"${CASCADE_THRESHOLD:-}" "${CASCADE_MAX_FAST_TOKENS:-}" "${TWICE_MAX_TOKENS:-}"\n'
    )
    full_env = dict(os.environ)
    for key in ("SAV_PROFILE", "CASCADE_THRESHOLD", "CASCADE_MAX_FAST_TOKENS", "TWICE_MAX_TOKENS"):
        full_env.pop(key, None)
    full_env.update(env)
    result = subprocess.run(
        ["bash", "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env=full_env,
    )
    return dict(line.split("=", 1) for line in result.stdout.strip().splitlines())


def test_sav_profile_balanced_sets_threshold_and_token_budgets():
    assert run_sav_profile_block({"SAV_PROFILE": "balanced"}) == {
        "CASCADE_THRESHOLD": "0.92",
        "CASCADE_MAX_FAST_TOKENS": "384",
        "TWICE_MAX_TOKENS": "6000",
    }


def test_sav_profile_fast_sets_lower_threshold_and_budgets():
    assert run_sav_profile_block({"SAV_PROFILE": "fast"}) == {
        "CASCADE_THRESHOLD": "0.85",
        "CASCADE_MAX_FAST_TOKENS": "384",
        "TWICE_MAX_TOKENS": "1536",
    }


def test_sav_profile_accurate_keeps_default_threshold_and_budget():
    assert run_sav_profile_block({"SAV_PROFILE": "accurate"}) == {
        "CASCADE_THRESHOLD": "0.80",
        "CASCADE_MAX_FAST_TOKENS": "",
        "TWICE_MAX_TOKENS": "6000",
    }


def test_sav_profile_unset_keeps_default_threshold_and_budget():
    assert run_sav_profile_block({}) == {
        "CASCADE_THRESHOLD": "0.80",
        "CASCADE_MAX_FAST_TOKENS": "",
        "TWICE_MAX_TOKENS": "6000",
    }


def test_sav_profile_explicit_env_vars_override_profile():
    assert run_sav_profile_block(
        {
            "SAV_PROFILE": "balanced",
            "CASCADE_THRESHOLD": "0.70",
            "CASCADE_MAX_FAST_TOKENS": "128",
            "TWICE_MAX_TOKENS": "2048",
        }
    ) == {
        "CASCADE_THRESHOLD": "0.70",
        "CASCADE_MAX_FAST_TOKENS": "128",
        "TWICE_MAX_TOKENS": "2048",
    }


def test_sav_profile_invalid_value_exits_nonzero():
    with pytest.raises(subprocess.CalledProcessError):
        run_sav_profile_block({"SAV_PROFILE": "turbo"})


# ---------------------------------------------------------------------------
# serve scripts THREADS extraction (-t from sav-env --llama-args)
# ---------------------------------------------------------------------------

CPU_DETECTED_ARGS = "-fa auto -ngl 0 -t 4 -c 8192 -b 2048 -ub 1024 -np 1"
GPU_DETECTED_ARGS = "-fa auto -ngl 99 -c 8192 -b 2048 -ub 1024 -np 1"
SERVE_SCRIPTS = ("serve_gguf.sh", "serve_cascade.sh")


def extract_threads_helpers(script_name: str) -> str:
    """Pull flag_value + resolve_threads out of a serve script."""
    script = Path(__file__).resolve().parents[1] / "scripts" / script_name
    text = script.read_text(encoding="utf-8")
    start = text.index("flag_value() {")
    end = text.index("# --- threads-extract end") + len("# --- threads-extract end")
    return text[start:end]


def run_threads_helpers(script_name: str, env: dict[str, str]) -> str:
    probe = (
        "set -euo pipefail\n"
        + extract_threads_helpers(script_name)
        + '\nresolve_threads\nprintf "THREADS=%s\\n" "${THREADS:-}"\n'
    )
    full_env = dict(os.environ)
    full_env.pop("THREADS", None)
    full_env.update(env)
    result = subprocess.run(
        ["bash", "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env=full_env,
    )
    return result.stdout.strip()


@pytest.mark.parametrize("script_name", SERVE_SCRIPTS)
def test_threads_extracted_from_cpu_only_sav_env_args(script_name):
    assert run_threads_helpers(script_name, {"DETECTED_ARGS": CPU_DETECTED_ARGS}) == "THREADS=4"


@pytest.mark.parametrize("script_name", SERVE_SCRIPTS)
def test_threads_explicit_env_overrides_detected_args(script_name):
    assert (
        run_threads_helpers(
            script_name, {"DETECTED_ARGS": CPU_DETECTED_ARGS, "THREADS": "8"}
        )
        == "THREADS=8"
    )


@pytest.mark.parametrize("script_name", SERVE_SCRIPTS)
def test_threads_stay_empty_when_gpu_args_have_no_t_flag(script_name):
    assert run_threads_helpers(script_name, {"DETECTED_ARGS": GPU_DETECTED_ARGS}) == "THREADS="


@pytest.mark.parametrize("script_name", SERVE_SCRIPTS)
def test_threads_empty_detected_args_stay_empty(script_name):
    assert run_threads_helpers(script_name, {"DETECTED_ARGS": ""}) == "THREADS="


@pytest.mark.parametrize("script_name", SERVE_SCRIPTS)
def test_threads_invalid_value_exits_nonzero(script_name):
    with pytest.raises(subprocess.CalledProcessError):
        run_threads_helpers(script_name, {"THREADS": "abc"})


@pytest.mark.parametrize("script_name", SERVE_SCRIPTS)
def test_threads_zero_exits_nonzero(script_name):
    with pytest.raises(subprocess.CalledProcessError):
        run_threads_helpers(script_name, {"THREADS": "0"})


# ---------------------------------------------------------------------------
# --list-devices parsing
# ---------------------------------------------------------------------------


def test_parse_llama_devices_cuda_and_vulkan_lines():
    text = (
        "Available devices:\n"
        "  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 24000 MiB free)\n"
        "  Vulkan1: AMD Radeon RX 7900 XTX (24560 MiB, 24560 MiB free)\n"
    )
    devices = parse_llama_devices(text)
    assert [(d.backend, d.name, d.vram_total_mb, d.vram_free_mb) for d in devices] == [
        ("cuda", "NVIDIA GeForce RTX 4090", 24564, 24000),
        ("vulkan", "AMD Radeon RX 7900 XTX", 24560, 24560),
    ]
    assert detect_llama_backend(text) == "cuda"


def test_parse_llama_devices_metal_line():
    text = "Available devices:\n  Metal0: Apple M2 Pro (16384 MiB, 16384 MiB free)\n"
    devices = parse_llama_devices(text)
    assert devices[0].backend == "metal"
    assert devices[0].name == "Apple M2 Pro"
    assert detect_llama_backend(text) == "metal"


def test_parse_llama_devices_empty_output_is_cpu():
    assert parse_llama_devices("") == []
    assert parse_llama_devices("Available devices:\n") == []
    assert detect_llama_backend("Available devices:\n") == "cpu"


def test_detect_llama_backend_keyword_fallback_for_old_builds():
    text = "ggml_cuda_init: found 1 CUDA devices:\n  Device 0: NVIDIA GPU, compute capability 8.6"
    assert parse_llama_devices(text) == []
    assert detect_llama_backend(text) == "cuda"


# ---------------------------------------------------------------------------
# collect_runtime_info with mocked probes
# ---------------------------------------------------------------------------


def test_collect_runtime_info_probes_nvidia_and_llama_server(monkeypatch):
    monkeypatch.setattr(
        runtime_module,
        "resolve_llama_server_bin",
        lambda: "/opt/llama.cpp/llama-server",
    )

    def fake_run(cmd, timeout=10.0):
        if "--list-devices" in cmd:
            return (
                0,
                (
                    "Available devices:\n"
                    "  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 24000 MiB free)\n"
                ),
            )
        if cmd[0] == "nvidia-smi" and any(arg.startswith("--query-gpu") for arg in cmd):
            return (0, "NVIDIA GeForce RTX 4090, 24564, 24000, 575.51.02\n")
        if cmd[0] == "nvidia-smi":
            return (0, "| NVIDIA-SMI 575.51.02   Driver Version: 575.51.02   CUDA Version: 13.5 |\n")
        return 1, ""

    monkeypatch.setattr(runtime_module, "_run", fake_run)
    monkeypatch.setattr(runtime_module, "detect_torch_device", lambda: "cuda")

    info = collect_runtime_info()
    assert info.system == "linux"
    assert info.machine == "x86_64"
    assert info.gpu_vendor == "nvidia"
    assert info.gpu_name == "NVIDIA GeForce RTX 4090"
    assert info.vram_total_mb == 24564
    assert info.vram_free_mb == 24000
    assert info.cuda_version == "13.5"
    assert info.llama_server_bin == "/opt/llama.cpp/llama-server"
    assert info.llama_backend == "cuda"
    assert info.torch_device == "cuda"


def test_probe_nvidia_smi_parses_cuda_umd_version_header(monkeypatch):
    def fake_run(cmd, timeout=10.0):
        if any(arg.startswith("--query-gpu") for arg in cmd):
            return (0, "NVIDIA GeForce RTX 4090, 24564, 24000, 620.73.04\n")
        if cmd[0] == "nvidia-smi":
            return (0, "| KMD Version: 620.73.04     CUDA UMD Version: 13.5     |\n")
        return 1, ""

    monkeypatch.setattr(runtime_module, "_run", fake_run)
    probe = runtime_module.probe_nvidia_smi()
    assert probe is not None
    assert probe["cuda_version"] == "13.5"
    assert probe["name"] == "NVIDIA GeForce RTX 4090"
    assert probe["vram_total_mb"] == 24564


def test_collect_runtime_info_broken_llama_probe_stays_missing_with_vendor_fallback(monkeypatch):
    monkeypatch.setattr(runtime_module, "resolve_llama_server_bin", lambda: "/usr/bin/llama-server")

    def fake_run(cmd, timeout=10.0):
        if "--list-devices" in cmd:
            return (1, "llama-server: libstdc++.so.6: version GLIBCXX_3.4.32 not found\n")
        if cmd[0] == "nvidia-smi" and any(arg.startswith("--query-gpu") for arg in cmd):
            return (0, "NVIDIA GeForce RTX 3070, 8192, 4963, 575.51.02\n")
        if cmd[0] == "nvidia-smi":
            return (0, "| Driver Version: 575.51.02   CUDA Version: 12.8 |\n")
        return 1, ""

    monkeypatch.setattr(runtime_module, "_run", fake_run)
    monkeypatch.setattr(runtime_module, "detect_torch_device", lambda: "cuda")

    info = collect_runtime_info()
    assert info.llama_backend == "missing"
    assert info.gpu_vendor == "nvidia"
    assert info.cuda_version == "12.8"
    # Vendor inference still recommends GPU flags for the missing binary.
    args = recommend_llama_args(info)
    assert args[args.index("-ngl") + 1] == "99"


def test_collect_runtime_info_apple_silicon(monkeypatch):
    monkeypatch.setattr(runtime_module, "normalize_system", lambda: "darwin")
    monkeypatch.setattr(runtime_module, "normalize_machine", lambda: "arm64")
    monkeypatch.setattr(runtime_module, "resolve_llama_server_bin", lambda: None)
    monkeypatch.setattr(runtime_module, "probe_nvidia_smi", lambda: None)
    monkeypatch.setattr(runtime_module, "probe_sysctl", lambda name: "17179869184" if name == "hw.memsize" else "Apple M3 Pro")
    monkeypatch.setattr(runtime_module, "detect_torch_device", lambda: "mps")

    info = collect_runtime_info()
    assert info.gpu_vendor == "apple"
    assert info.gpu_name == "Apple M3 Pro"
    assert info.vram_total_mb == 12288  # 16384 MiB RAM * 3/4
    assert info.llama_backend == "missing"
    assert info.torch_device == "mps"


# ---------------------------------------------------------------------------
# fresh-host probes (no llama-server, no nvidia-smi)
# ---------------------------------------------------------------------------

ROCM_VRAM_CSV = (
    "file,rocm_smi,GPU[0],VRAM total mem (B),17179869184\n"
    "file,rocm_smi,GPU[0],VRAM used mem (B),1616285696\n"
)

SYCL_LS_OUTPUT = (
    "[opencl:acc:0] Intel(R) FPGA Emulation Platform, Intel(R) FPGA Emulation Device, OpenCL 1.2\n"
    "[opencl:cpu:0] Intel(R) OpenCL, 13th Gen Intel(R) Core(TM) i7-13700K, OpenCL 3.0\n"
    "[level_zero:gpu:0] Intel(R) Level-Zero, Intel(R) Arc(TM) A770 Graphics, 1.3\n"
)

VULKANINFO_HARDWARE_OUTPUT = (
    "GPU0:\n"
    "        deviceName        = AMD Radeon RX 7900 XTX (radeonsi_navi31, LLVM 16.0.1, DRM 3.54, 6.7.4)\n"
    "        driverName        = radv\n"
    "        deviceType        = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n"
    "\n"
    "GPU1:\n"
    "        deviceName        = llvmpipe (LLVM 16.0.1, 256 bits)\n"
    "        driverName        = lvp\n"
    "        deviceType        = PHYSICAL_DEVICE_TYPE_CPU\n"
)

VULKANINFO_SOFTWARE_ONLY_OUTPUT = (
    "GPU0:\n"
    "        deviceName        = llvmpipe (LLVM 16.0.1, 256 bits)\n"
    "        driverName        = lvp\n"
    "        deviceType        = PHYSICAL_DEVICE_TYPE_CPU\n"
)


def test_probe_rocm_parses_vram_and_product_name(monkeypatch):
    def fake_run(cmd, timeout=10.0):
        if cmd[0] == "rocm-smi" and "--showmeminfo" in cmd:
            return (0, ROCM_VRAM_CSV)
        if cmd[0] == "rocm-smi":
            return (0, "file,rocm_smi,GPU[0],Card series,AMD Instinct MI210\n")
        return 1, ""

    monkeypatch.setattr(runtime_module, "_run", fake_run)
    probe = runtime_module.probe_rocm()
    assert probe is not None
    assert probe["name"] == "AMD Instinct MI210"
    assert probe["vram_total_mb"] == 16384
    assert probe["vram_free_mb"] == 14843  # 16384 - 1541 MiB used


def test_probe_rocm_amd_smi_fallback(monkeypatch):
    def fake_run(cmd, timeout=10.0):
        if cmd[0] == "amd-smi" and "list" in cmd:
            return (0, "gpu,0,Market name,AMD Radeon RX 7900 XTX\n")
        if cmd[0] == "amd-smi":
            return (
                0,
                (
                    "gpu,0,VRAM total memory (B),25769803776\n"
                    "gpu,0,VRAM used memory (B),2147483648\n"
                ),
            )
        return 1, ""

    monkeypatch.setattr(runtime_module, "_run", fake_run)
    probe = runtime_module.probe_rocm()
    assert probe is not None
    assert probe["name"] == "AMD Radeon RX 7900 XTX"
    assert probe["vram_total_mb"] == 24576
    assert probe["vram_free_mb"] == 22528


def test_probe_sycl_detects_level_zero_gpu(monkeypatch):
    monkeypatch.setattr(runtime_module, "_run", lambda cmd, timeout=10.0: (0, SYCL_LS_OUTPUT))
    probe = runtime_module.probe_sycl()
    assert probe is not None
    assert probe["name"] == "Intel(R) Arc(TM) A770 Graphics"
    assert probe["vendor"] == "intel"


def test_probe_sycl_detects_ext_oneapi_prefixed_gpu(monkeypatch):
    # Real oneAPI sycl-ls output: [ext_oneapi_level_zero:gpu:0] <backend>, <device>, <version>
    out = (
        "[opencl:acc:0] Intel(R) FPGA Emulation Platform, Intel(R) FPGA Emulation Device, OpenCL 1.2\n"
        "[opencl:cpu:0] Intel(R) OpenCL, 13th Gen Intel(R) Core(TM) i7-13700K, OpenCL 3.0\n"
        "[ext_oneapi_level_zero:gpu:0] Intel(R) Level-Zero, Intel(R) Arc(TM) A770 Graphics, 1.3\n"
    )
    monkeypatch.setattr(runtime_module, "_run", lambda cmd, timeout=10.0: (0, out))
    probe = runtime_module.probe_sycl()
    assert probe is not None
    assert probe["name"] == "Intel(R) Arc(TM) A770 Graphics"
    assert probe["vendor"] == "intel"


def test_probe_sycl_detects_double_bracket_unified_runtime_gpu(monkeypatch):
    # Real oneAPI sycl-ls output: [level_zero:gpu][level_zero:0] <runtime>, <device>, <version>
    out = (
        "[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero, "
        "Intel(R) Arc(TM) A770 Graphics, 1.3\n"
    )
    monkeypatch.setattr(runtime_module, "_run", lambda cmd, timeout=10.0: (0, out))
    probe = runtime_module.probe_sycl()
    assert probe is not None
    assert probe["name"] == "Intel(R) Arc(TM) A770 Graphics"
    assert probe["vendor"] == "intel"


def test_probe_sycl_detects_double_bracket_opencl_gpu(monkeypatch):
    # Real oneAPI sycl-ls output: [opencl:gpu][opencl:0] <backend>, <device>, <version>
    out = "[opencl:gpu][opencl:0] Intel(R) OpenCL Graphics, Intel(R) UHD Graphics 770, OpenCL 3.0\n"
    monkeypatch.setattr(runtime_module, "_run", lambda cmd, timeout=10.0: (0, out))
    probe = runtime_module.probe_sycl()
    assert probe is not None
    assert probe["name"] == "Intel(R) UHD Graphics 770"
    assert probe["vendor"] == "intel"


def test_probe_sycl_ignores_cpu_and_accelerator_devices(monkeypatch):
    cpu_only = "[opencl:cpu:0] Intel(R) OpenCL, 13th Gen Intel(R) Core(TM) i7-13700K, OpenCL 3.0\n"
    monkeypatch.setattr(runtime_module, "_run", lambda cmd, timeout=10.0: (0, cpu_only))
    assert runtime_module.probe_sycl() is None


def test_probe_sycl_cpu_only_and_host_lines_return_none(monkeypatch):
    out = (
        "[opencl:acc:0] Intel(R) FPGA Emulation Platform, Intel(R) FPGA Emulation Device, OpenCL 1.2\n"
        "[opencl:cpu:0] Intel(R) OpenCL, 13th Gen Intel(R) Core(TM) i7-13700K, OpenCL 3.0\n"
        "[opencl:host:0] Intel(R) OpenCL, Intel(R) Core(TM) i7 Host, OpenCL 3.0\n"
    )
    monkeypatch.setattr(runtime_module, "_run", lambda cmd, timeout=10.0: (0, out))
    assert runtime_module.probe_sycl() is None


def test_probe_vulkan_picks_hardware_gpu_over_software_rasterizer(monkeypatch):
    monkeypatch.setattr(
        runtime_module, "_run", lambda cmd, timeout=15.0: (0, VULKANINFO_HARDWARE_OUTPUT)
    )
    probe = runtime_module.probe_vulkan()
    assert probe is not None
    assert probe["vendor"] == "amd"
    assert probe["name"].startswith("AMD Radeon RX 7900 XTX")


def test_probe_vulkan_software_rasterizers_are_not_gpus(monkeypatch):
    for name, device_type in (
        ("llvmpipe (LLVM 16.0.1, 256 bits)", "PHYSICAL_DEVICE_TYPE_CPU"),
        ("llvmpipe (LLVM 16.0.1, 256 bits)", "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU"),
        ("SwiftShader (software)", "PHYSICAL_DEVICE_TYPE_CPU"),
    ):
        out = (
            "GPU0:\n"
            f"        deviceName        = {name}\n"
            f"        deviceType        = {device_type}\n"
        )
        monkeypatch.setattr(runtime_module, "_run", lambda cmd, timeout=15.0, out=out: (0, out))
        assert runtime_module.probe_vulkan() is None, name


def test_probe_vulkan_unknown_vendor_hardware_gpu_signals_vulkan(monkeypatch):
    out = (
        "GPU0:\n"
        "        deviceName        = Some Mystery Adapter X\n"
        "        deviceType        = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n"
    )
    monkeypatch.setattr(runtime_module, "_run", lambda cmd, timeout=15.0: (0, out))
    probe = runtime_module.probe_vulkan()
    assert probe is not None
    assert probe["vendor"] == "unknown"


def _patch_fresh_host(monkeypatch, fake_run) -> None:
    monkeypatch.setattr(runtime_module, "resolve_llama_server_bin", lambda: None)
    monkeypatch.setattr(runtime_module, "_run", fake_run)
    monkeypatch.setattr(runtime_module, "detect_torch_device", lambda: "cpu")


def test_collect_runtime_info_fresh_amd_rocm_host(monkeypatch):
    def fake_run(cmd, timeout=10.0):
        if cmd[0] == "nvidia-smi":
            return 1, ""
        if cmd[0] == "rocm-smi" and "--showmeminfo" in cmd:
            return (0, ROCM_VRAM_CSV)
        if cmd[0] == "rocm-smi":
            return (0, "file,rocm_smi,GPU[0],Card series,AMD Radeon RX 7900 XTX\n")
        return 1, ""

    _patch_fresh_host(monkeypatch, fake_run)
    info = collect_runtime_info()
    assert info.llama_backend == "missing"
    assert info.gpu_vendor == "amd"
    assert info.gpu_name == "AMD Radeon RX 7900 XTX"
    assert info.vram_total_mb == 16384
    assert info.vram_free_mb == 14843
    assert info.gpu_backend_hint == "rocm"
    assert effective_llama_backend(info) == "rocm"
    args = recommend_llama_args(info)
    assert args[args.index("-ngl") + 1] == "99"


def test_collect_runtime_info_fresh_intel_sycl_host(monkeypatch):
    def fake_run(cmd, timeout=10.0):
        if cmd[0] == "nvidia-smi":
            return 1, ""
        if cmd[0] == "sycl-ls":
            return (0, SYCL_LS_OUTPUT)
        return 1, ""

    _patch_fresh_host(monkeypatch, fake_run)
    info = collect_runtime_info()
    assert info.gpu_vendor == "intel"
    assert info.gpu_name == "Intel(R) Arc(TM) A770 Graphics"
    assert info.gpu_backend_hint == "sycl"
    assert effective_llama_backend(info) == "sycl"


def test_collect_runtime_info_fresh_vulkan_gpu_host(monkeypatch):
    def fake_run(cmd, timeout=10.0):
        if cmd[0] == "nvidia-smi":
            return 1, ""
        if cmd[0] == "vulkaninfo":
            return (0, VULKANINFO_HARDWARE_OUTPUT)
        return 1, ""

    _patch_fresh_host(monkeypatch, fake_run)
    info = collect_runtime_info()
    assert info.gpu_vendor == "amd"
    assert info.gpu_name.startswith("AMD Radeon RX 7900 XTX")
    assert info.gpu_backend_hint == "vulkan"
    assert effective_llama_backend(info) == "vulkan"


def test_collect_runtime_info_software_vulkan_only_stays_cpu(monkeypatch):
    def fake_run(cmd, timeout=10.0):
        if cmd[0] == "nvidia-smi":
            return 1, ""
        if cmd[0] == "vulkaninfo":
            return (0, VULKANINFO_SOFTWARE_ONLY_OUTPUT)
        return 1, ""

    _patch_fresh_host(monkeypatch, fake_run)
    info = collect_runtime_info()
    assert info.gpu_vendor == "none"
    assert info.gpu_backend_hint == ""
    assert effective_llama_backend(info) == "cpu"
    args = recommend_llama_args(info)
    assert args[args.index("-ngl") + 1] == "0"


# ---------------------------------------------------------------------------
# sav-env CLI
# ---------------------------------------------------------------------------


def patch_info(monkeypatch, info: RuntimeInfo) -> None:
    monkeypatch.setattr(runtime_module, "collect_runtime_info", lambda: info)


def test_cli_json_output(monkeypatch, capsys):
    patch_info(
        monkeypatch,
        RuntimeInfo(
            system="linux",
            machine="x86_64",
            cpu_count=8,
            gpu_vendor="nvidia",
            gpu_name="NVIDIA GeForce RTX 4090",
            vram_total_mb=24564,
            vram_free_mb=24000,
            cuda_version="13.5",
            llama_server_bin="/opt/llama.cpp/llama-server",
            llama_backend="cuda",
            torch_device="cuda",
        ),
    )
    main(["--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "system": "linux",
        "machine": "x86_64",
        "cpu_count": 8,
        "gpu_vendor": "nvidia",
        "gpu_name": "NVIDIA GeForce RTX 4090",
        "vram_total_mb": 24564,
        "vram_free_mb": 24000,
        "cuda_version": "13.5",
        "llama_server_bin": "/opt/llama.cpp/llama-server",
        "llama_backend": "cuda",
        "torch_device": "cuda",
        "gpu_backend_hint": "",
    }


def test_cli_llama_args_output(monkeypatch, capsys):
    patch_info(
        monkeypatch,
        RuntimeInfo(
            system="linux",
            machine="x86_64",
            llama_backend="vulkan",
            vram_total_mb=8192,
            vram_free_mb=2000,
        ),
    )
    main(["--llama-args", "--model-size-mb", "4600", "--slots", "3", "--ctx-size", "4096"])
    out = capsys.readouterr().out.strip()
    assert out == "-fa auto -ngl 99 -c 4096 -b 2048 -ub 512 -np 3"


def test_cli_llama_bin_output(monkeypatch, capsys):
    patch_info(monkeypatch, RuntimeInfo(llama_server_bin="/opt/llama.cpp/llama-server"))
    main(["--llama-bin"])
    assert capsys.readouterr().out.strip() == "/opt/llama.cpp/llama-server"


def test_cli_llama_bin_missing_exits_nonzero(monkeypatch, capsys):
    patch_info(monkeypatch, RuntimeInfo(llama_server_bin=None))
    with pytest.raises(SystemExit) as exc_info:
        main(["--llama-bin"])
    assert exc_info.value.code == 1
    assert "llama-server" in capsys.readouterr().err


def test_cli_install_backend_output(monkeypatch, capsys):
    # NVIDIA always upgrades to CUDA even when the existing binary is Vulkan.
    patch_info(monkeypatch, RuntimeInfo(gpu_vendor="nvidia", llama_backend="vulkan"))
    main(["--install-backend"])
    assert capsys.readouterr().out.strip() == "cuda"
    # Fresh Vulkan-only AMD host honors gpu_backend_hint over the vendor map.
    patch_info(
        monkeypatch,
        RuntimeInfo(gpu_vendor="amd", llama_backend="missing", gpu_backend_hint="vulkan"),
    )
    main(["--install-backend"])
    assert capsys.readouterr().out.strip() == "vulkan"


def test_cli_select_assets_from_file(monkeypatch, capsys, tmp_path):
    patch_info(
        monkeypatch,
        RuntimeInfo(
            system="linux", machine="x86_64", llama_backend="cuda", cuda_version="13.5"
        ),
    )
    assets_file = tmp_path / "assets.json"
    assets_file.write_text(json.dumps({"assets": release_assets()}), encoding="utf-8")
    main(["--select-assets-from", str(assets_file)])
    out = capsys.readouterr().out.strip().splitlines()
    assert out == [
        "https://example.com/llama-b6475-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "https://example.com/cudart-llama-b6475-bin-ubuntu-cuda-13.5-x64.tar.gz",
    ]


def test_cli_select_assets_no_match_exits_nonzero(monkeypatch, capsys, tmp_path):
    patch_info(monkeypatch, RuntimeInfo(system="linux", machine="riscv64"))
    assets_file = tmp_path / "assets.json"
    assets_file.write_text(json.dumps(release_assets()), encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        main(["--select-assets-from", str(assets_file)])
    assert exc_info.value.code == 1
    assert "no llama.cpp release assets matched" in capsys.readouterr().err


def test_cli_human_output_warns_about_nvidia_vulkan(monkeypatch, capsys):
    patch_info(
        monkeypatch,
        RuntimeInfo(
            system="linux",
            machine="x86_64",
            gpu_vendor="nvidia",
            gpu_name="NVIDIA GeForce RTX 4090",
            llama_server_bin="/usr/bin/llama-server",
            llama_backend="vulkan",
        ),
    )
    main([])
    out = capsys.readouterr().out
    assert "llama_backend:    vulkan" in out
    assert "WARNING" in out
    assert "setup_llama_server.sh" in out


def test_cli_human_output_no_warning_for_cuda(monkeypatch, capsys):
    patch_info(monkeypatch, RuntimeInfo(gpu_vendor="nvidia", llama_backend="cuda"))
    main([])
    assert "WARNING" not in capsys.readouterr().out
