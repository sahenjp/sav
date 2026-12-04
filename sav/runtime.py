"""Cross-platform runtime detection for Sav.

Pure stdlib plus optional torch / subprocess probes. Works on Linux, macOS and
Windows so the serving scripts can pick zero-config llama.cpp flags and official
release assets for CUDA, ROCm, Metal, Vulkan, SYCL and CPU-only environments.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

GPU_BACKEND_PRIORITY = ("cuda", "metal", "rocm", "sycl", "vulkan")
_VRAM_UBATCH_HEADROOM_MB = 1800


@dataclass
class RuntimeInfo:
    """Snapshot of the local hardware / llama.cpp runtime."""

    system: str = "unknown"
    machine: str = "unknown"
    cpu_count: int = 1
    gpu_vendor: str = "none"
    gpu_name: str = ""
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    cuda_version: str | None = None
    llama_server_bin: str | None = None
    llama_backend: str = "missing"
    torch_device: str = "cpu"
    gpu_backend_hint: str = ""


@dataclass
class LlamaDevice:
    """One device reported by ``llama-server --list-devices``."""

    backend: str
    name: str
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None


def _run(cmd: Sequence[str], timeout: float = 10.0) -> tuple[int, str]:
    """Run a probe command, returning (returncode, combined output). Never raises."""
    try:
        completed = subprocess.run(
            list(cmd), check=False, capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError):
        return 1, ""
    output = ""
    if completed.stdout:
        output += completed.stdout
    if completed.stderr:
        output += "\n" + completed.stderr
    return completed.returncode, output


def normalize_system() -> str:
    system = (platform.system() or "").lower()
    if not system:
        system = sys.platform.split("-", 1)[0]
    return system or "unknown"


def normalize_machine() -> str:
    raw = (platform.machine() or "").lower()
    if raw in ("amd64", "x86_64", "x64"):
        return "x86_64"
    if raw in ("arm64", "aarch64"):
        return "arm64"
    return raw or "unknown"


def probe_nvidia_smi() -> dict[str, Any] | None:
    """Probe the first NVIDIA GPU via nvidia-smi; return None without an NVIDIA driver."""
    code, out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ],
        timeout=10.0,
    )
    if code != 0 or not out.strip():
        return None
    line = out.strip().splitlines()[0]
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 3 or not parts[0]:
        return None
    try:
        vram_total_mb = int(float(parts[1]))
        vram_free_mb = int(float(parts[2]))
    except ValueError:
        return None
    cuda_version = None
    _code, full = _run(["nvidia-smi"], timeout=10.0)
    match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9]+(?:\.[0-9]+)?)", full)
    if match:
        cuda_version = match.group(1)
    return {
        "name": parts[0],
        "vram_total_mb": vram_total_mb,
        "vram_free_mb": vram_free_mb,
        "driver_version": parts[3] if len(parts) > 3 else "",
        "cuda_version": cuda_version,
    }


def probe_sysctl(name: str) -> str | None:
    code, out = _run(["sysctl", "-n", name], timeout=5.0)
    if code != 0 or not out.strip():
        return None
    return out.strip().splitlines()[0] or None


_GPU_NAME_CSV_KEYS = ("card series", "card model", "device name", "market name", "product name")


def _bytes_or_mib_to_mb(value: float) -> int:
    """Treat values above 1 MiB as byte counts, smaller ones as MiB counts."""
    return int(value / (1024 * 1024)) if value >= 1024 * 1024 else int(value)


def _parse_vram_mb(text: str) -> tuple[int | None, int | None]:
    """Best-effort (total, free) VRAM in MiB from rocm-smi / amd-smi CSV output."""
    total_mb: int | None = None
    used_mb: int | None = None
    for line in text.splitlines():
        lowered = line.lower()
        if "vram" not in lowered:
            continue
        numbers = re.findall(r"[0-9]+(?:\.[0-9]+)?", line)
        if not numbers:
            continue
        value = float(numbers[-1])
        if value <= 0:
            continue
        if "total" in lowered:
            total_mb = _bytes_or_mib_to_mb(value)
        elif "used" in lowered:
            used_mb = _bytes_or_mib_to_mb(value)
    free_mb = (
        total_mb - used_mb
        if total_mb is not None and used_mb is not None and used_mb <= total_mb
        else None
    )
    return total_mb, free_mb


def _parse_gpu_name_csv(text: str) -> str:
    """Extract a GPU product name from CSV probe output (rocm-smi / amd-smi)."""
    for line in text.splitlines():
        lowered = line.lower()
        if not any(key in lowered for key in _GPU_NAME_CSV_KEYS):
            continue
        fields = [field.strip() for field in line.split(",")]
        if fields and fields[-1]:
            return fields[-1]
    return ""


def probe_rocm() -> dict[str, Any] | None:
    """Probe the first AMD GPU via rocm-smi (or amd-smi); None without a ROCm runtime."""
    code, out = _run(["rocm-smi", "--showmeminfo", "vram", "--csv"], timeout=10.0)
    if code == 0 and out.strip():
        vram_total_mb, vram_free_mb = _parse_vram_mb(out)
        _code, names = _run(["rocm-smi", "--showproductname", "--csv"], timeout=10.0)
        return {
            "name": _parse_gpu_name_csv(names) or "AMD GPU",
            "vram_total_mb": vram_total_mb,
            "vram_free_mb": vram_free_mb,
        }
    code, out = _run(["amd-smi", "metric", "--csv"], timeout=10.0)
    if code == 0 and out.strip():
        vram_total_mb, vram_free_mb = _parse_vram_mb(out)
        _code, names = _run(["amd-smi", "list", "--csv"], timeout=10.0)
        return {
            "name": _parse_gpu_name_csv(names) or "AMD GPU",
            "vram_total_mb": vram_total_mb,
            "vram_free_mb": vram_free_mb,
        }
    return None


# Real oneAPI sycl-ls GPU lines come in three shapes:
#   [level_zero:gpu:0] Intel(R) Level-Zero, Intel(R) Arc(TM) A770 Graphics, 1.3
#   [ext_oneapi_level_zero:gpu:0] Intel(R) Level-Zero, Intel(R) Arc(TM) A770 ...
#   [level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over ...
# The first bracket must say ":gpu" so :cpu / :acc / host lines never match.
_SYCL_GPU_LINE = re.compile(
    r"(?m)^\s*\[(?:ext_oneapi_)?(?:level_zero|opencl):gpu(?::\d+)?\]"
    r"(?:\s*\[(?:ext_oneapi_)?(?:level_zero|opencl)(?::\d+)?\])?"
    r"\s*(.*)$"
)


def probe_sycl() -> dict[str, Any] | None:
    """Probe a GPU via sycl-ls; None without a oneAPI runtime or GPU device."""
    code, out = _run(["sycl-ls"], timeout=10.0)
    if code != 0 or not out.strip():
        return None
    for line in out.splitlines():
        match = _SYCL_GPU_LINE.match(line)
        if match is None:
            continue
        fields = [field.strip() for field in match.group(1).split(",")]
        name = next((field for field in fields[1:] if field), fields[0] if fields else "")
        vendor = "intel" if "intel" in name.lower() else "unknown"
        return {"name": name or "Intel GPU", "vendor": vendor}
    return None


_VULKAN_GPU_BLOCK = re.compile(r"(?im)^GPU\d+\s*:")
_VULKAN_DEVICE_NAME = re.compile(r"(?im)^\s*deviceName\s*=\s*(.+?)\s*$")
_VULKAN_SOFTWARE_MARKERS = ("llvmpipe", "lavapipe", "swiftshader")


def probe_vulkan() -> dict[str, Any] | None:
    """Probe the first hardware Vulkan GPU via ``vulkaninfo --summary``.

    Software rasterizers (llvmpipe / lavapipe / SwiftShader / CPU device types)
    are excluded so they never masquerade as a hardware accelerator.
    """
    code, out = _run(["vulkaninfo", "--summary"], timeout=15.0)
    if code != 0 or not out.strip():
        return None
    blocks = _VULKAN_GPU_BLOCK.split(out)[1:]
    for block in blocks:
        name_match = _VULKAN_DEVICE_NAME.search(block)
        if name_match is None:
            continue
        name = name_match.group(1).strip()
        lowered = block.lower()
        if any(marker in lowered for marker in _VULKAN_SOFTWARE_MARKERS):
            continue
        if "physical_device_type_cpu" in lowered:
            continue
        hardware = (
            "physical_device_type_discrete_gpu" in lowered
            or "physical_device_type_integrated_gpu" in lowered
        )
        if not hardware:
            continue
        vendor = infer_gpu_vendor(name, "vulkan", normalize_system(), normalize_machine())
        if vendor == "none":
            vendor = "unknown"
        return {"name": name, "vendor": vendor}
    return None


_DEVICE_LINE = re.compile(
    r"(?im)^\s*(cuda|metal|rocm|hip|vulkan|sycl|opencl)\s*\d*\s*:\s*([^()]+?)\s*"
    r"\(\s*([0-9]+)\s*MiB\s*,\s*([0-9]+)\s*MiB\s*free\s*\)"
)

_BACKEND_KEYWORDS = (
    ("cuda", ("cuda",)),
    ("metal", ("metal",)),
    ("rocm", ("rocm", "hip")),
    ("sycl", ("sycl",)),
    ("vulkan", ("vulkan",)),
)


def parse_llama_devices(text: str) -> list[LlamaDevice]:
    """Parse ``llama-server --list-devices`` output into device records."""
    devices: list[LlamaDevice] = []
    for match in _DEVICE_LINE.finditer(text):
        backend = match.group(1).lower()
        if backend == "hip":
            backend = "rocm"
        devices.append(
            LlamaDevice(
                backend=backend,
                name=match.group(2).strip(),
                vram_total_mb=int(match.group(3)),
                vram_free_mb=int(match.group(4)),
            )
        )
    return devices


def detect_llama_backend(text: str) -> str:
    """Pick the best llama.cpp backend advertised in ``--list-devices`` output."""
    devices = parse_llama_devices(text)
    for backend in GPU_BACKEND_PRIORITY:
        if any(device.backend == backend for device in devices):
            return backend
    lowered = text.lower()
    for backend, keywords in _BACKEND_KEYWORDS:
        if any(keyword in lowered for keyword in keywords):
            return backend
    return "cpu"


def infer_gpu_vendor(name: str, backend: str, system: str, machine: str) -> str:
    lowered = name.lower()
    if any(token in lowered for token in ("nvidia", "geforce", "quadro", "tesla", "rtx")):
        return "nvidia"
    if any(token in lowered for token in ("amd", "radeon")):
        return "amd"
    if system == "darwin" and machine == "arm64":
        return "apple"
    if "apple" in lowered:
        return "apple"
    if "intel" in lowered or backend == "sycl":
        return "intel"
    return "none"


def detect_torch_device() -> str:
    """Best torch device: cuda, mps, or cpu (torch probe with subprocess fallback)."""
    torch = None
    try:
        import torch
    except Exception:  # noqa: BLE001 - torch is optional in lightweight environments
        torch = None
    if torch is not None:
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    if probe_nvidia_smi() is not None:
        return "cuda"
    if normalize_system() == "darwin" and normalize_machine() == "arm64":
        return "mps"
    return "cpu"


def resolve_llama_server_bin() -> str | None:
    """Resolve the llama-server binary: LLAMA_SERVER_BIN, repo var/bin, then PATH."""
    env_value = os.environ.get("LLAMA_SERVER_BIN")
    if env_value and Path(env_value).is_file():
        return env_value
    suffix = ".exe" if normalize_system() == "windows" else ""
    local_bin = REPO_ROOT / "var" / "bin" / f"llama-server{suffix}"
    if local_bin.is_file():
        return str(local_bin)
    which = shutil.which("llama-server")
    if which:
        return which
    return env_value or None


def collect_runtime_info() -> RuntimeInfo:
    """Probe the local machine and assemble a RuntimeInfo snapshot."""
    system = normalize_system()
    machine = normalize_machine()
    cpu_count = os.cpu_count() or 1

    llama_bin = resolve_llama_server_bin()
    llama_backend = "missing"
    devices: list[LlamaDevice] = []
    if llama_bin is not None:
        code, out = _run([llama_bin, "--list-devices"], timeout=20.0)
        devices = parse_llama_devices(out)
        candidate = detect_llama_backend(out)
        # A probe that crashed without device evidence stays "missing" so GPU
        # vendor inference can still recommend accelerator flags.
        if code == 0 or devices or candidate != "cpu":
            llama_backend = candidate

    gpu_vendor = "none"
    gpu_name = ""
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    cuda_version: str | None = None
    gpu_backend_hint = ""

    nvidia = probe_nvidia_smi()
    if nvidia is not None:
        gpu_vendor = "nvidia"
        gpu_name = str(nvidia["name"])
        vram_total_mb = int(nvidia["vram_total_mb"])
        vram_free_mb = int(nvidia["vram_free_mb"])
        cuda_version = nvidia["cuda_version"]
    else:
        if devices:
            best = max(devices, key=lambda device: device.vram_total_mb or 0)
            gpu_name = best.name
            vram_total_mb = best.vram_total_mb
            vram_free_mb = best.vram_free_mb
            gpu_vendor = infer_gpu_vendor(gpu_name, llama_backend, system, machine)
        if system == "darwin" and machine == "arm64":
            gpu_vendor = "apple"
            if not gpu_name:
                gpu_name = probe_sysctl("machdep.cpu.brand_string") or "Apple Silicon"
            if vram_total_mb is None:
                memsize = probe_sysctl("hw.memsize")
                if memsize and memsize.isdigit():
                    vram_total_mb = (int(memsize) // 1048576) * 3 // 4
            if vram_free_mb is None:
                vram_free_mb = vram_total_mb
        elif not devices:
            # Fresh host without llama-server: probe AMD/Intel/Vulkan runtimes so
            # setup can still pick an accelerated build instead of plain cpu.
            rocm = probe_rocm()
            if rocm is not None:
                gpu_vendor = "amd"
                gpu_name = str(rocm["name"])
                vram_total_mb = rocm["vram_total_mb"]
                vram_free_mb = rocm["vram_free_mb"]
                gpu_backend_hint = "rocm"
            else:
                sycl = probe_sycl()
                if sycl is not None:
                    gpu_vendor = str(sycl["vendor"])
                    gpu_name = str(sycl["name"])
                    gpu_backend_hint = "sycl"
                else:
                    vulkan = probe_vulkan()
                    if vulkan is not None:
                        gpu_vendor = str(vulkan["vendor"])
                        gpu_name = str(vulkan["name"])
                        gpu_backend_hint = "vulkan"

    return RuntimeInfo(
        system=system,
        machine=machine,
        cpu_count=cpu_count,
        gpu_vendor=gpu_vendor,
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        cuda_version=cuda_version,
        llama_server_bin=llama_bin,
        llama_backend=llama_backend,
        torch_device=detect_torch_device(),
        gpu_backend_hint=gpu_backend_hint,
    )


def effective_llama_backend(info: RuntimeInfo) -> str:
    """Backend used for recommendations: fall back to GPU vendor when no binary."""
    if info.llama_backend != "missing":
        return info.llama_backend
    if info.gpu_backend_hint:
        return info.gpu_backend_hint
    return {"nvidia": "cuda", "apple": "metal", "amd": "rocm", "intel": "sycl"}.get(
        info.gpu_vendor, "cpu"
    )


def recommended_install_backend(info: RuntimeInfo) -> str:
    """Backend ``setup_llama_server.sh`` should install for this runtime.

    NVIDIA GPUs always upgrade to CUDA even when the existing llama-server
    was a Vulkan/CPU build (native CUDA FlashAttention beats Vulkan). Any
    other already-installed binary keeps its backend; a fresh host without
    llama-server falls back to ``effective_llama_backend``, which honors
    ``gpu_backend_hint`` before the static vendor map.
    """
    if info.gpu_vendor == "nvidia":
        return "cuda"
    if info.llama_backend != "missing":
        return info.llama_backend
    return effective_llama_backend(info)


def recommend_llama_args(
    info: RuntimeInfo,
    *,
    model_size_mb: int = 4600,
    slots: int = 1,
    ctx_size: int = 16384,
) -> list[str]:
    """Zero-config llama-server flags that stay fast and never OOM tight VRAM."""
    backend = effective_llama_backend(info)
    args = ["-fa", "auto"]
    if backend in ("cuda", "metal", "rocm", "vulkan", "sycl"):
        args += ["-ngl", "99"]
    else:
        args += ["-ngl", "0", "-t", str(max(1, info.cpu_count // 2))]
    args += ["-c", str(ctx_size), "-b", "2048"]
    if backend == "cpu":
        ubatch = 1024
    elif info.vram_free_mb is None:
        # Unknown VRAM: trust CUDA/Metal/ROCm to have headroom, stay OOM-safe
        # on Vulkan/SYCL where oversubscription is common.
        ubatch = 1024 if backend in ("cuda", "metal", "rocm") else 512
    elif info.vram_free_mb < model_size_mb + _VRAM_UBATCH_HEADROOM_MB:
        # Tight VRAM (e.g. a busy 8 GB GPU with 4.8 GB free for a 4.6 GB model):
        # step -ub down to 512 across CUDA/ROCm/Vulkan/Metal/SYCL to avoid OOM.
        ubatch = 512
    else:
        ubatch = 1024
    args += ["-ub", str(ubatch), "-np", str(slots)]
    return args


def select_gguf_for_vram(
    candidates: Sequence[str | Path],
    *,
    vram_free_mb: int | None,
    reserved_mb: int = 1600,
) -> str | None:
    """Pick the highest-priority GGUF that fits the GPU's free VRAM.

    ``candidates`` are in caller priority order (best quality first); missing
    files are skipped. Unknown VRAM (``vram_free_mb is None``, e.g. CPU-only)
    keeps the first existing candidate. With known VRAM, the first candidate
    whose file size fits ``vram_free_mb - reserved_mb`` wins; if none fits,
    the smallest existing candidate is returned so serving still starts.
    """
    existing = [path for path in map(Path, candidates) if path.is_file()]
    if not existing:
        return None
    if vram_free_mb is None:
        return str(existing[0])
    budget_mb = vram_free_mb - reserved_mb
    for path in existing:
        if path.stat().st_size / (1024 * 1024) <= budget_mb:
            return str(path)
    return str(min(existing, key=lambda path: path.stat().st_size))


def _version_tuple(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in version.split("."):
        try:
            parts.append(int(piece))
        except ValueError:
            break
    return tuple(parts) or (0,)


def _asset_patterns(system: str, arch: str, backend: str) -> tuple[re.Pattern, re.Pattern | None]:
    """Regexes matching official ggml-org/llama.cpp release asset names."""
    tag = r"[^/]+"
    ver = r"(\d+(?:\.\d+)*)"
    if system == "linux":
        base = rf"^llama-{tag}-bin-ubuntu"
        if backend == "cuda":
            main = re.compile(rf"{base}-cuda-{ver}-{arch}\.tar\.gz$")
            cudart = re.compile(
                rf"^cudart-llama-(?:{tag}-)?bin-ubuntu-cuda-{ver}-{arch}\.tar\.gz$"
            )
            return main, cudart
        if backend == "rocm":
            return re.compile(rf"{base}-rocm(?:-{ver})?-{arch}\.tar\.gz$"), None
        if backend == "sycl":
            return re.compile(rf"{base}-sycl(?:-fp16)?-{arch}\.tar\.gz$"), None
        if backend == "vulkan":
            return re.compile(rf"{base}-vulkan-{arch}\.tar\.gz$"), None
        return re.compile(rf"{base}-{arch}\.tar\.gz$"), None
    if system == "darwin":
        return re.compile(rf"^llama-{tag}-bin-macos-{arch}\.(?:tar\.gz|zip)$"), None
    if system == "windows":
        win_arch = "arm64" if arch == "arm64" else "x64"
        base = rf"^llama-{tag}-bin-win"
        if backend == "cuda":
            main = re.compile(rf"{base}-cuda-{ver}-{win_arch}\.zip$")
            # Current releases drop the tag from the Windows cudart archive
            # (cudart-llama-bin-win-cuda-12.4-x64.zip); legacy ones keep it.
            cudart = re.compile(
                rf"^cudart-llama-(?:{tag}-)?bin-win-cuda-{ver}-{win_arch}\.zip$"
            )
            return main, cudart
        if backend == "rocm":
            return re.compile(rf"{base}-rocm(?:-{ver})?-{win_arch}\.zip$"), None
        if backend == "sycl":
            return re.compile(rf"{base}-sycl-{win_arch}\.zip$"), None
        if backend == "vulkan":
            return re.compile(rf"{base}-vulkan-{win_arch}\.zip$"), None
        return re.compile(rf"{base}-cpu-{win_arch}\.zip$"), None
    return re.compile(r"(?!x)x"), None


def _cuda_version_of(name: str, pattern: re.Pattern) -> str | None:
    match = pattern.match(name)
    if match is None:
        return None
    groups = match.groups()
    return groups[-1] if groups else None


def _pick_cuda_main(
    mains: list[tuple[dict[str, Any], str]], cuda_version: str | None
) -> dict[str, Any] | None:
    ordered = sorted(mains, key=lambda item: _version_tuple(item[1]))
    if not ordered:
        return None
    if cuda_version:
        driver = _version_tuple(cuda_version)
        exact = [item for item in ordered if _version_tuple(item[1]) == driver]
        if exact:
            return exact[-1][0]
        driver_major = driver[0]
        same_major = [item for item in ordered if _version_tuple(item[1])[:1] == (driver_major,)]
        if same_major:
            # CUDA minor-version compatibility: a driver runs toolkits of the
            # same major with toolkit <= driver; prefer the highest such build,
            # else the lowest same-major build (best odds under minor compat).
            compatible = [item for item in same_major if _version_tuple(item[1]) <= driver]
            return (compatible[-1] if compatible else same_major[0])[0]
        lower_major = [item for item in ordered if _version_tuple(item[1])[0] < driver_major]
        # A CUDA 13.x driver also runs 12.x builds, etc.
        if lower_major:
            return lower_major[-1][0]
        # Every available asset needs a newer driver major; picking any of
        # them would install an incompatible binary, so report "none".
        return None
    return ordered[-1][0]


def select_llama_release_assets(
    assets: Sequence[dict[str, Any]],
    *,
    system: str,
    machine: str,
    backend: str,
    cuda_version: str | None = None,
) -> list[dict[str, Any]]:
    """Select official llama.cpp release assets for this platform/backend.

    Matches ggml-org/llama.cpp release naming, e.g.
    ``llama-b6475-bin-ubuntu-cuda-12.8-x64.tar.gz`` plus the matching
    ``cudart-llama-b6475-bin-ubuntu-cuda-12.8-x64.tar.gz`` for CUDA.
    Falls back to the CPU build when a GPU build is unavailable.
    """
    arch = {"x86_64": "x64", "arm64": "arm64"}.get(machine)
    if arch is None or system not in ("linux", "darwin", "windows"):
        return []

    if backend == "cuda":
        main_pattern, cudart_pattern = _asset_patterns(system, arch, "cuda")
        mains = [
            (asset, _cuda_version_of(str(asset.get("name", "")), main_pattern))
            for asset in assets
        ]
        mains = [(asset, version) for asset, version in mains if version is not None]
        chosen = _pick_cuda_main(mains, cuda_version)
        if chosen is None:
            cpu_pattern, _ = _asset_patterns(system, arch, "cpu")
            fallback = sorted(
                (asset for asset in assets if cpu_pattern.match(str(asset.get("name", "")))),
                key=lambda asset: str(asset.get("name", "")),
            )
            return fallback[-1:] if fallback else []
        result = [chosen]
        if cudart_pattern is not None:
            cudarts = [
                asset
                for asset in assets
                if cudart_pattern.match(str(asset.get("name", "")))
            ]
            chosen_version = _cuda_version_of(str(chosen.get("name", "")), main_pattern)
            same_version = [
                asset
                for asset in cudarts
                if _cuda_version_of(str(asset.get("name", "")), cudart_pattern) == chosen_version
            ]
            pick_from = same_version or cudarts
            if pick_from:
                result.append(
                    max(pick_from, key=lambda asset: str(asset.get("name", "")))
                )
        return result

    pattern, _ = _asset_patterns(system, arch, backend)
    matches = sorted(
        (asset for asset in assets if pattern.match(str(asset.get("name", "")))),
        key=lambda asset: str(asset.get("name", "")),
    )
    if matches:
        return [matches[-1]]
    cpu_pattern, _ = _asset_patterns(system, arch, "cpu")
    fallback = sorted(
        (asset for asset in assets if cpu_pattern.match(str(asset.get("name", "")))),
        key=lambda asset: str(asset.get("name", "")),
    )
    return fallback[-1:] if fallback else []


def _load_assets(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("assets")
    if not isinstance(payload, list):
        raise ValueError(  # noqa: TRY004 - malformed input files are value errors
            f"{path} does not contain a release asset list"
        )
    return [asset for asset in payload if isinstance(asset, dict)]


def _print_human(info: RuntimeInfo) -> None:
    vram_total = "unknown" if info.vram_total_mb is None else f"{info.vram_total_mb} MiB"
    vram_free = "unknown" if info.vram_free_mb is None else f"{info.vram_free_mb} MiB"
    print("Sav runtime environment:")
    print(f"  system:           {info.system}")
    print(f"  machine:          {info.machine}")
    print(f"  cpu_count:        {info.cpu_count}")
    print(f"  gpu_vendor:       {info.gpu_vendor}")
    print(f"  gpu_name:         {info.gpu_name or '(unknown)'}")
    print(f"  vram_total_mb:    {vram_total}")
    print(f"  vram_free_mb:     {vram_free}")
    print(f"  cuda_version:     {info.cuda_version or '(unknown)'}")
    print(f"  llama_server_bin: {info.llama_server_bin or '(not found)'}")
    print(f"  llama_backend:    {info.llama_backend}")
    print(f"  torch_device:     {info.torch_device}")
    print(f"  recommended llama-server flags: {' '.join(recommend_llama_args(info))}")
    if info.gpu_vendor == "nvidia" and info.llama_backend == "vulkan":
        print()
        print(
            "WARNING: an NVIDIA GPU is present but llama-server reports a Vulkan backend."
        )
        print(
            "Vulkan cannot use native CUDA FlashAttention here. Run "
            "./scripts/setup_llama_server.sh to install the CUDA build instead."
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="sav-env", description="Detect the Sav runtime environment and recommend flags"
    )
    parser.add_argument("--json", action="store_true", help="Print runtime info as JSON")
    parser.add_argument(
        "--llama-args", action="store_true", help="Print recommended llama-server flags"
    )
    parser.add_argument(
        "--llama-bin", action="store_true", help="Print the resolved llama-server binary path"
    )
    parser.add_argument(
        "--install-backend",
        action="store_true",
        help="Print the backend setup_llama_server.sh should install for this runtime",
    )
    parser.add_argument("--model-size-mb", type=int, default=4600)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--ctx-size", type=int, default=16384)
    parser.add_argument(
        "--select-assets-from",
        metavar="JSON_FILE",
        help="Select llama.cpp release assets from a GitHub API assets JSON file",
    )
    parser.add_argument(
        "--pick-gguf",
        nargs="+",
        metavar="GGUF",
        help="Pick the best GGUF candidate for the detected free VRAM and print it",
    )
    parser.add_argument(
        "--reserved-mb",
        type=int,
        default=1600,
        help="VRAM reserved for KV caches and runtime overhead in MiB (default: 1600)",
    )
    parser.add_argument(
        "--vram-free-mb",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--backend",
        choices=("cuda", "rocm", "sycl", "vulkan", "metal", "cpu"),
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    if args.pick_gguf:
        vram_free_mb = args.vram_free_mb
        if vram_free_mb is None:
            vram_free_mb = collect_runtime_info().vram_free_mb
        selected = select_gguf_for_vram(
            args.pick_gguf, vram_free_mb=vram_free_mb, reserved_mb=args.reserved_mb
        )
        if selected is None:
            print("no existing GGUF candidate found", file=sys.stderr)
            raise SystemExit(1)
        print(selected)
        return

    if args.select_assets_from is not None:
        info = collect_runtime_info()
        try:
            assets = _load_assets(args.select_assets_from)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"cannot read assets from {args.select_assets_from}: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        backend = args.backend or effective_llama_backend(info)
        selected = select_llama_release_assets(
            assets,
            system=info.system,
            machine=info.machine,
            backend=backend,
            cuda_version=info.cuda_version,
        )
        if not selected:
            print(
                f"no llama.cpp release assets matched backend {backend!r} "
                f"on {info.system}/{info.machine}",
                file=sys.stderr,
            )
            raise SystemExit(1)
        for asset in selected:
            print(asset.get("browser_download_url") or asset.get("name"))
        return

    info = collect_runtime_info()
    if args.llama_bin:
        if not info.llama_server_bin:
            print(
                "llama-server binary not found (set LLAMA_SERVER_BIN, install it on PATH, "
                "or run ./scripts/setup_llama_server.sh)",
                file=sys.stderr,
            )
            raise SystemExit(1)
        print(info.llama_server_bin)
        return
    if args.install_backend:
        print(recommended_install_backend(info))
        return
    if args.llama_args:
        flags = recommend_llama_args(
            info,
            model_size_mb=args.model_size_mb,
            slots=args.slots,
            ctx_size=args.ctx_size,
        )
        print(" ".join(flags))
        return
    if args.json:
        print(json.dumps(asdict(info), indent=2))
        return
    _print_human(info)


if __name__ == "__main__":
    main()
