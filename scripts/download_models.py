#!/usr/bin/env python3
"""Provision strict model set to local disk for fully offline runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

EXPECTED_MODEL_IDS = {
    "acoustic": "meta-llama/Llama-3.2-3B-Instruct",
    "reflex": "meta-llama/Llama-3.2-3B-Instruct",
    "deliberation": "local/Llama-3.3-8B-Instruct-128k-abliterated-Q4_K_M.gguf",
}

HASH_FILE_MAX_BYTES = 16 * 1024 * 1024


def _resolve_models_from_env() -> dict[str, str]:
    env_map = {
        "acoustic": os.getenv("ACOUSTIC_MODEL_ID", ""),
        "reflex": os.getenv("REFLEX_MODEL_ID", ""),
        "deliberation": os.getenv("DELIBERATION_MODEL_ID", ""),
    }
    resolved: dict[str, str] = {}
    for role, expected in EXPECTED_MODEL_IDS.items():
        actual = env_map[role] or expected
        if actual != expected:
            raise ValueError(f"Strict model ID mismatch for {role}: expected {expected!r}, got {actual!r}")
        resolved[role] = actual
    return resolved


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _collect_file_manifest(model_dir: Path) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    for file_path in sorted(p for p in model_dir.rglob("*") if p.is_file()):
        rel = file_path.relative_to(model_dir).as_posix()
        # Cache internals are not runtime artifacts and are intentionally excluded.
        if rel.startswith(".cache/"):
            continue
        size = file_path.stat().st_size
        item: dict[str, object] = {"path": rel, "size": size}
        if size <= HASH_FILE_MAX_BYTES:
            item["sha256"] = _sha256_file(file_path)
        entries.append(item)
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description="Download all strict models to local cache")
    parser.add_argument("--models-dir", default="./models", help="Directory to store model snapshots")
    parser.add_argument("--cache-dir", default="./hf-cache", help="HF cache directory")
    parser.add_argument("--manifest-path", default="./models/manifest.json", help="Output manifest path")
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Do not download. Build manifest from existing local model artifacts.",
    )
    args = parser.parse_args()

    load_dotenv()

    models = _resolve_models_from_env()
    remote_models = {role: model_id for role, model_id in models.items() if not model_id.startswith("local/")}
    hf_token = os.getenv("HF_TOKEN")
    if remote_models and not hf_token and not args.manifest_only:
        print("HF_TOKEN missing. Provisioning requires HF_TOKEN for remote model downloads.")
        return 1

    HfApi = None
    snapshot_download = None
    if remote_models and not args.manifest_only:
        try:
            from huggingface_hub import HfApi, snapshot_download  # type: ignore[assignment]
        except Exception as exc:  # noqa: BLE001
            print(f"Unable to import huggingface_hub: {exc}")
            return 1

    models_dir = Path(args.models_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    manifest_path = Path(args.manifest_path).resolve()

    models_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=hf_token) if HfApi and hf_token else None

    failures: list[tuple[str, str, str]] = []
    manifest_models: dict[str, dict[str, object]] = {}

    for role, model_id in models.items():
        target_dir = models_dir / role
        target_dir.mkdir(parents=True, exist_ok=True)

        print(f"[download] role={role} model={model_id}")
        try:
            if model_id.startswith("local/"):
                model_info = None
            elif args.manifest_only:
                model_info = None
            else:
                assert api is not None
                assert snapshot_download is not None
                model_info = api.model_info(model_id)
                snapshot_download(
                    repo_id=model_id,
                    local_dir=str(target_dir),
                    cache_dir=str(cache_dir),
                    local_dir_use_symlinks=False,
                    token=hf_token,
                    resume_download=True,
                )
            files = _collect_file_manifest(target_dir)
            if not files:
                raise RuntimeError("No local model artifacts found.")

            manifest_models[role] = {
                "model_id": model_id,
                "revision": getattr(model_info, "sha", None),
                "file_count": len(files),
                "files": files,
            }
            print(f"[ok] role={role} files={len(files)}")
        except Exception as exc:  # noqa: BLE001
            failures.append((role, model_id, str(exc)))
            print(f"[fail] role={role} model={model_id}: {exc}")

    if failures:
        print("\nOne or more downloads failed:")
        for role, model_id, reason in failures:
            print(f"- role={role} model={model_id}: {reason}")
        return 1

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "models": manifest_models,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[ok] manifest={manifest_path}")
    print("All strict models downloaded successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
