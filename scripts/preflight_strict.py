#!/usr/bin/env python3
"""Strict preflight checks for provisioning and runtime phases."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

EXPECTED_MODEL_IDS = {
    "ACOUSTIC_MODEL_ID": "meta-llama/Llama-3.2-3B-Instruct",
    "REFLEX_MODEL_ID": "meta-llama/Llama-3.2-3B-Instruct",
    "DELIBERATION_MODEL_ID": "local/Llama-3.3-8B-Instruct-128k-abliterated-Q4_K_M.gguf",
}

MODEL_ROLE_BY_ENV = {
    "ACOUSTIC_MODEL_ID": "acoustic",
    "REFLEX_MODEL_ID": "reflex",
    "DELIBERATION_MODEL_ID": "deliberation",
}

DISCORD_PLACEHOLDERS = {
    "",
    "DISCORD_TOKEN_PLACEHOLDER",
    "replace-with-discord-bot-token",
    "changeme",
}


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(cmd, check=False, text=True, capture_output=True)
    except FileNotFoundError as exc:
        return subprocess.CompletedProcess(cmd, returncode=127, stdout="", stderr=str(exc))


def _load_env() -> None:
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv

            load_dotenv(env_path)
        except Exception:
            pass


def _required_env(phase: str) -> list[str]:
    common = [*EXPECTED_MODEL_IDS.keys(), "VLLM_QUANTIZATION", "VLLM_DTYPE", "VLLM_CPU_OFFLOAD_GB"]
    if phase == "provisioning":
        return [*common, "HF_TOKEN"]
    return [*common, "DISCORD_TOKEN"]


def _check_required_env(phase: str) -> list[CheckResult]:
    results: list[CheckResult] = []
    for key in _required_env(phase):
        value = os.getenv(key)
        results.append(CheckResult(f"env:{key}", bool(value), "set" if value else "missing"))

    if phase == "runtime":
        token = os.getenv("DISCORD_TOKEN", "")
        results.append(
            CheckResult(
                "runtime:discord_token_non_placeholder",
                token not in DISCORD_PLACEHOLDERS,
                "DISCORD_TOKEN must be a real token for runtime.",
            )
        )

    return results


def _check_exact_model_ids() -> list[CheckResult]:
    results: list[CheckResult] = []
    for key, expected in EXPECTED_MODEL_IDS.items():
        actual = os.getenv(key, "")
        ok = actual == expected
        detail = f"expected={expected!r} actual={actual!r}"
        results.append(CheckResult(f"strict_model_id:{key}", ok, detail))
    return results


def _check_runtime_policy_flags() -> list[CheckResult]:
    quantization = os.getenv("VLLM_QUANTIZATION", "")
    dtype = os.getenv("VLLM_DTYPE", "")
    cpu_offload = os.getenv("VLLM_CPU_OFFLOAD_GB", "")

    return [
        CheckResult(
            "runtime:quantization",
            quantization.lower() == "gguf",
            "VLLM_QUANTIZATION must be 'gguf' for local GGUF artifacts.",
        ),
        CheckResult(
            "runtime:dtype",
            dtype.lower() in {"float16", "half"},
            "VLLM_DTYPE must be 'float16' for GGUF runtime compatibility.",
        ),
        CheckResult(
            "runtime:cpu_offload",
            cpu_offload.strip() in {"0", "0.0"},
            "VLLM_CPU_OFFLOAD_GB must be 0.",
        ),
    ]


def _parse_cuda_version(nvidia_smi_text: str) -> str | None:
    match = re.search(r"CUDA Version:\s*([0-9.]+)", nvidia_smi_text)
    return match.group(1) if match else None


def _format_nvml_cuda_version(version_int: int) -> str | None:
    if version_int <= 0:
        return None
    major = version_int // 1000
    minor = (version_int % 1000) // 10
    return f"{major}.{minor}"


def _check_gpu_target_nvml() -> list[CheckResult]:
    try:
        from pynvml import (  # type: ignore
            nvmlDeviceGetCount,
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetMemoryInfo,
            nvmlDeviceGetName,
            nvmlInit,
            nvmlShutdown,
            nvmlSystemGetCudaDriverVersion,
            nvmlSystemGetCudaDriverVersion_v2,
        )
    except Exception as exc:  # noqa: BLE001
        return [CheckResult("gpu:nvml_import", False, str(exc))]

    results: list[CheckResult] = []
    try:
        nvmlInit()
        count = nvmlDeviceGetCount()
        if count < 1:
            return [CheckResult("gpu:nvml_device_count", False, f"device_count={count}")]

        handle = nvmlDeviceGetHandleByIndex(0)
        gpu_name = nvmlDeviceGetName(handle)
        if isinstance(gpu_name, bytes):
            gpu_name = gpu_name.decode("utf-8", errors="replace")

        mem_info = nvmlDeviceGetMemoryInfo(handle)
        memory_mib = int(mem_info.total // (1024 * 1024))

        results.append(
            CheckResult(
                "gpu:name",
                "NVIDIA GeForce RTX 5090 Laptop GPU" in str(gpu_name),
                f"detected={gpu_name!r}",
            )
        )
        results.append(CheckResult("gpu:memory", memory_mib >= 24000, f"memory_mib={memory_mib}"))

        cuda_version_text: str | None = None
        try:
            cuda_version_text = _format_nvml_cuda_version(int(nvmlSystemGetCudaDriverVersion_v2()))
        except Exception:
            try:
                cuda_version_text = _format_nvml_cuda_version(int(nvmlSystemGetCudaDriverVersion()))
            except Exception:
                cuda_version_text = None

        if cuda_version_text is None:
            results.append(CheckResult("gpu:cuda_version", False, "unable to query CUDA driver version via NVML"))
        else:
            major_minor = tuple(int(x) for x in cuda_version_text.split(".")[:2])
            results.append(
                CheckResult(
                    "gpu:cuda_version",
                    major_minor >= (13, 0),
                    f"cuda_version={cuda_version_text}",
                )
            )

        return results
    except Exception as exc:  # noqa: BLE001
        return [CheckResult("gpu:nvml_query", False, str(exc))]
    finally:
        try:
            nvmlShutdown()
        except Exception:
            pass


def _check_gpu_target() -> list[CheckResult]:
    results: list[CheckResult] = []

    query = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if query.returncode != 0:
        fallback_results = _check_gpu_target_nvml()
        fallback_ok = all(item.ok for item in fallback_results)
        detail = query.stderr.strip() or "nvidia-smi query failed"
        if fallback_ok:
            return [CheckResult("gpu:nvidia-smi-query", True, f"{detail}; validated with NVML fallback"), *fallback_results]
        return [CheckResult("gpu:nvidia-smi-query", False, detail), *fallback_results]

    first_line = query.stdout.strip().splitlines()[0] if query.stdout.strip() else ""
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) != 2:
        return [CheckResult("gpu:format", False, f"unexpected nvidia-smi output: {first_line!r}")]

    gpu_name, memory_mib_s = parts
    try:
        memory_mib = int(memory_mib_s)
    except ValueError:
        memory_mib = 0

    results.append(
        CheckResult(
            "gpu:name",
            "NVIDIA GeForce RTX 5090 Laptop GPU" in gpu_name,
            f"detected={gpu_name!r}",
        )
    )
    results.append(CheckResult("gpu:memory", memory_mib >= 24000, f"memory_mib={memory_mib}"))

    full = _run(["nvidia-smi"])
    cuda_version = _parse_cuda_version(full.stdout)
    if cuda_version is None:
        results.append(CheckResult("gpu:cuda_version", False, "unable to parse CUDA version from nvidia-smi"))
    else:
        major_minor = tuple(int(x) for x in cuda_version.split(".")[:2])
        results.append(
            CheckResult(
                "gpu:cuda_version",
                major_minor >= (13, 0),
                f"cuda_version={cuda_version}",
            )
        )

    return results


def _check_vllm_flags() -> list[CheckResult]:
    results: list[CheckResult] = []

    try:
        import vllm  # type: ignore

        results.append(CheckResult("python:vllm_import", True, f"version={getattr(vllm, '__version__', 'unknown')}"))
    except Exception as exc:  # noqa: BLE001
        return [CheckResult("python:vllm_import", False, str(exc))]

    help_cmd = _run([sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--help"])
    if help_cmd.returncode != 0:
        return [
            CheckResult(
                "vllm:help",
                False,
                help_cmd.stderr.strip() or "unable to query vllm api_server --help",
            )
        ]

    help_text = help_cmd.stdout
    for flag in ["--enable-prefix-caching", "--cpu-offload-gb", "--quantization"]:
        results.append(CheckResult(f"vllm:flag:{flag}", flag in help_text, "present" if flag in help_text else "missing"))
    return results


def _check_model_access() -> list[CheckResult]:
    token = os.getenv("HF_TOKEN")
    has_remote_models = any(not model_id.startswith("local/") for model_id in EXPECTED_MODEL_IDS.values())
    if has_remote_models and not token:
        return [CheckResult("hf:token", False, "HF_TOKEN missing for provisioning")]

    try:
        from huggingface_hub import HfApi
    except Exception as exc:  # noqa: BLE001
        if has_remote_models:
            return [CheckResult("hf:huggingface_hub_import", False, str(exc))]
        return [CheckResult("hf:huggingface_hub_import", True, "not required for local-only models")]

    api = HfApi(token=token) if token else None
    results: list[CheckResult] = []
    for env_key, model_id in EXPECTED_MODEL_IDS.items():
        if model_id.startswith("local/"):
            results.append(CheckResult(f"hf:model_access:{env_key}", True, "local model id; HF check skipped"))
            continue
        try:
            assert api is not None
            api.model_info(model_id)
            results.append(CheckResult(f"hf:model_access:{env_key}", True, "reachable"))
        except Exception as exc:  # noqa: BLE001
            results.append(CheckResult(f"hf:model_access:{env_key}", False, str(exc)))
    return results


def _resolve_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def _model_artifact_error() -> CheckResult:
    return CheckResult("runtime:model_artifacts", False, "Model artifacts missing. Re-run provisioning.")


def _check_model_artifacts() -> list[CheckResult]:
    model_root = _resolve_path(os.getenv("MODEL_ROOT", "./models"))
    manifest_path = _resolve_path(os.getenv("MODEL_MANIFEST_PATH", "./models/manifest.json"))

    if not model_root.exists() or not model_root.is_dir():
        return [_model_artifact_error()]

    for role in MODEL_ROLE_BY_ENV.values():
        role_dir = model_root / role
        if not role_dir.exists() or not role_dir.is_dir():
            return [_model_artifact_error()]
        if not any(role_dir.rglob("*")):
            return [_model_artifact_error()]

    if not manifest_path.exists():
        return [_model_artifact_error()]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return [_model_artifact_error()]

    models_meta = manifest.get("models")
    if not isinstance(models_meta, dict):
        return [_model_artifact_error()]

    results: list[CheckResult] = []
    for env_key, expected_id in EXPECTED_MODEL_IDS.items():
        role = MODEL_ROLE_BY_ENV[env_key]
        role_meta = models_meta.get(role)
        if not isinstance(role_meta, dict):
            return [_model_artifact_error()]

        model_id = str(role_meta.get("model_id", ""))
        if model_id != expected_id:
            return [_model_artifact_error()]

        files = role_meta.get("files")
        if not isinstance(files, list) or not files:
            return [_model_artifact_error()]

        role_dir = model_root / role
        for entry in files:
            if not isinstance(entry, dict):
                return [_model_artifact_error()]
            rel = entry.get("path")
            size = entry.get("size")
            if not isinstance(rel, str) or not isinstance(size, int):
                return [_model_artifact_error()]
            target = role_dir / rel
            if not target.exists() or not target.is_file():
                return [_model_artifact_error()]
            if target.stat().st_size != size:
                return [_model_artifact_error()]

            # Optional hash verification for files captured with digests.
            expected_sha = entry.get("sha256")
            if expected_sha:
                actual_sha = _sha256_file(target)
                if actual_sha != expected_sha:
                    return [_model_artifact_error()]

        results.append(CheckResult(f"runtime:model_artifacts:{role}", True, "validated"))

    return results


def _sha256_file(path: Path) -> str:
    import hashlib

    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _check_endpoints() -> list[CheckResult]:
    try:
        import httpx
    except Exception as exc:  # noqa: BLE001
        return [CheckResult("runtime:httpx_import", False, str(exc))]

    endpoint_env_map = {
        "ACOUSTIC_MODEL_ID": os.getenv("VLLM_ACOUSTIC_ENDPOINT", "http://127.0.0.1:8001"),
        "REFLEX_MODEL_ID": os.getenv("VLLM_REFLEX_ENDPOINT", "http://127.0.0.1:8002"),
        "DELIBERATION_MODEL_ID": os.getenv("VLLM_DELIBERATION_ENDPOINT", "http://127.0.0.1:8003"),
    }

    results: list[CheckResult] = []
    with httpx.Client(timeout=8.0) as client:
        for env_key, endpoint in endpoint_env_map.items():
            expected = os.getenv(env_key, EXPECTED_MODEL_IDS[env_key])
            health_url = endpoint.rstrip("/") + "/health"
            models_url = endpoint.rstrip("/") + "/v1/models"

            try:
                health_resp = client.get(health_url)
                results.append(CheckResult(f"endpoint:health:{env_key}", health_resp.is_success, f"status={health_resp.status_code}"))
            except Exception as exc:  # noqa: BLE001
                results.append(CheckResult(f"endpoint:health:{env_key}", False, str(exc)))
                continue

            try:
                models_resp = client.get(models_url)
                if not models_resp.is_success:
                    results.append(CheckResult(f"endpoint:model_list:{env_key}", False, f"status={models_resp.status_code}"))
                    continue

                payload = models_resp.json()
                model_ids = {item.get("id", "") for item in payload.get("data", [])}
                results.append(
                    CheckResult(
                        f"endpoint:model_match:{env_key}",
                        expected in model_ids,
                        f"expected={expected!r} available={sorted(model_ids)}",
                    )
                )
            except Exception as exc:  # noqa: BLE001
                results.append(CheckResult(f"endpoint:model_list:{env_key}", False, str(exc)))

    return results


def _print_results(results: Iterable[CheckResult]) -> bool:
    failed = False
    for result in results:
        status = "PASS" if result.ok else "FAIL"
        print(f"[{status}] {result.name}: {result.detail}")
        if not result.ok:
            failed = True
    return not failed


def main() -> int:
    parser = argparse.ArgumentParser(description="Strict preflight checks")
    parser.add_argument("--phase", choices=["provisioning", "runtime"], default="runtime")
    parser.add_argument("--check-model-access", action="store_true")
    parser.add_argument("--check-endpoints", action="store_true")
    parser.add_argument("--check-model-artifacts", action="store_true")
    parser.add_argument("--skip-vllm-flags", action="store_true")
    args = parser.parse_args()

    _load_env()

    all_results: list[CheckResult] = []
    all_results.extend(_check_required_env(args.phase))
    all_results.extend(_check_exact_model_ids())
    all_results.extend(_check_runtime_policy_flags())
    all_results.extend(_check_gpu_target())

    if not args.skip_vllm_flags:
        all_results.extend(_check_vllm_flags())

    if args.phase == "provisioning" and args.check_model_access:
        all_results.extend(_check_model_access())

    if args.phase == "runtime" or args.check_model_artifacts:
        all_results.extend(_check_model_artifacts())

    if args.phase == "runtime" and args.check_endpoints:
        all_results.extend(_check_endpoints())

    success = _print_results(all_results)
    if not success:
        print("\nStrict preflight failed. Resolve all FAIL lines before running the stack.")
        return 1

    print("\nStrict preflight passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
