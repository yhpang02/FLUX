"""Validation and command construction for manifest-driven FLUX benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from CrowdSim.utils.config_loader import load_config


MANIFEST_SCHEMA = "crowdsim.flux-benchmark/v1"


def _required(mapping: dict[str, Any], key: str, location: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing {location}.{key}")
    return mapping[key]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def git_is_clean(path: Path) -> bool:
    output = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain"], text=True
    )
    return not output.strip()


def episode_batches(episodes: int, batch_size: int) -> list[tuple[int, int]]:
    if episodes <= 0 or batch_size <= 0:
        raise ValueError("episodes and batch_size must be positive")
    return [
        (start, min(batch_size, episodes - start))
        for start in range(0, episodes, batch_size)
    ]


@dataclass(frozen=True)
class ValidatedManifest:
    path: Path
    values: dict[str, Any]
    checkpoint: Path
    runtime_repo: Path
    flux_repo: Path
    isaaclab_repo: Path

    @property
    def name(self) -> str:
        return str(self.values["name"])

    def snapshot(self) -> dict[str, Any]:
        return {
            "manifest": str(self.path),
            "manifest_schema": MANIFEST_SCHEMA,
            "name": self.name,
            "checkpoint": str(self.checkpoint),
            "checkpoint_sha256": sha256_file(self.checkpoint),
            "runtime_repo": str(self.runtime_repo),
            "runtime_commit": git_revision(self.runtime_repo),
            "flux_repo": str(self.flux_repo),
            "flux_commit": git_revision(self.flux_repo),
            "isaaclab_repo": str(self.isaaclab_repo),
            "isaaclab_commit": git_revision(self.isaaclab_repo),
            "configuration": self.values,
        }


def load_and_validate_manifest(path: str | Path) -> ValidatedManifest:
    manifest_path = Path(path).expanduser().resolve()
    values = load_config(manifest_path)
    if values.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(
            f"manifest schema must be {MANIFEST_SCHEMA!r}, got {values.get('schema')!r}"
        )
    name = str(_required(values, "name", "manifest"))
    if not name or not all(char.isalnum() or char in "_-" for char in name):
        raise ValueError("manifest.name may contain only letters, digits, '_' and '-'")

    checkpoint_config = _required(values, "checkpoint", "manifest")
    checkpoint = Path(_required(checkpoint_config, "path", "checkpoint")).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    expected_hash = str(_required(checkpoint_config, "sha256", "checkpoint")).lower()
    actual_hash = sha256_file(checkpoint)
    if actual_hash != expected_hash:
        raise ValueError(
            f"checkpoint SHA256 mismatch: expected {expected_hash}, got {actual_hash}"
        )

    code = _required(values, "code", "manifest")
    runtime_repo = _validate_repo(code, "runtime")
    flux_repo = _validate_repo(code, "flux")
    isaaclab_repo = _validate_repo(code, "isaaclab")

    server = _required(values, "server", "manifest")
    entrypoint = runtime_repo / str(_required(server, "entrypoint", "server"))
    if not entrypoint.is_file():
        raise FileNotFoundError(entrypoint)
    if int(_required(server, "port", "server")) <= 0:
        raise ValueError("server.port must be positive")
    mode_decision = str(_required(server, "mode_decision", "server"))
    if mode_decision not in {"cost", "prior_argmax"}:
        raise ValueError("server.mode_decision must be cost or prior_argmax")

    evaluation = _required(values, "evaluation", "manifest")
    episode_batches(
        int(_required(evaluation, "episodes", "evaluation")),
        int(_required(evaluation, "batch_size", "evaluation")),
    )
    if not flux_repo.joinpath(
        str(_required(evaluation, "entrypoint", "evaluation"))
    ).is_file():
        raise FileNotFoundError(flux_repo / str(evaluation["entrypoint"]))

    docker = _required(values, "docker", "manifest")
    _required(docker, "image", "docker")
    _required(docker, "image_id", "docker")
    _required(docker, "container", "docker")
    mounts = _required(docker, "mounts", "docker")
    if not isinstance(mounts, dict) or not mounts:
        raise ValueError("docker.mounts must be a non-empty mapping")
    for host_path in mounts:
        if not Path(host_path).expanduser().exists():
            raise FileNotFoundError(host_path)

    return ValidatedManifest(
        path=manifest_path,
        values=values,
        checkpoint=checkpoint,
        runtime_repo=runtime_repo,
        flux_repo=flux_repo,
        isaaclab_repo=isaaclab_repo,
    )


def _validate_repo(code: dict[str, Any], key: str) -> Path:
    config = _required(code, key, "code")
    path = Path(_required(config, "path", f"code.{key}")).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    expected = str(_required(config, "commit", f"code.{key}"))
    actual = git_revision(path)
    if actual != expected:
        raise ValueError(f"{key} commit mismatch: expected {expected}, got {actual}")
    if bool(config.get("require_clean", True)) and not git_is_clean(path):
        raise ValueError(f"{key} worktree is dirty: {path}")
    return path


def write_snapshot(manifest: ValidatedManifest, destination: Path) -> None:
    destination.write_text(
        json.dumps(manifest.snapshot(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
