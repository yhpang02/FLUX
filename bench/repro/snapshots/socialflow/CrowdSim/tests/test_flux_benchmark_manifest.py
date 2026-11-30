from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from CrowdSim.benchmarking.flux_manifest import (
    episode_batches,
    load_and_validate_manifest,
    sha256_file,
)


def test_episode_batches_cover_requested_range_once():
    assert episode_batches(25, 10) == [(0, 10), (10, 10), (20, 5)]


def test_episode_batches_reject_non_positive_values():
    with pytest.raises(ValueError, match="positive"):
        episode_batches(0, 10)
    with pytest.raises(ValueError, match="positive"):
        episode_batches(10, 0)


def test_sha256_file(tmp_path: Path):
    payload = tmp_path / "checkpoint.pt"
    payload.write_bytes(b"fixed checkpoint")
    assert sha256_file(payload) == (
        "5186699cfb853e8396f1e4b38e612525c891ab07559d52a1bf80a87d013ffb91"
    )


def _git_repo(path: Path, filename: str) -> str:
    path.mkdir()
    (path / filename).write_text("placeholder\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "add", filename], check=True)
    subprocess.run(
        [
            "git", "-C", str(path), "-c", "user.name=Test",
            "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture",
        ],
        check=True,
    )
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def test_manifest_locks_checkpoint_and_both_git_revisions(tmp_path: Path):
    runtime = tmp_path / "runtime"
    flux = tmp_path / "flux"
    isaaclab = tmp_path / "isaaclab"
    runtime_commit = _git_repo(runtime, "server.py")
    flux_commit = _git_repo(flux, "eval.py")
    isaaclab_commit = _git_repo(isaaclab, "app.kit")
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"model")
    manifest = tmp_path / "benchmark.yaml"
    manifest.write_text(
        f"""
schema: crowdsim.flux-benchmark/v1
name: fixture
checkpoint:
  path: {checkpoint}
  sha256: {sha256_file(checkpoint)}
code:
  runtime:
    path: {runtime}
    commit: {runtime_commit}
  flux:
    path: {flux}
    commit: {flux_commit}
  isaaclab:
    path: {isaaclab}
    commit: {isaaclab_commit}
docker:
  image: fixture:latest
  image_id: sha256:fixture
  container: fixture
  mounts:
    {tmp_path}: /workspace
server:
  entrypoint: server.py
  port: 8890
  mode_decision: prior_argmax
evaluation:
  entrypoint: eval.py
  episodes: 25
  batch_size: 10
output:
  root: {tmp_path}
""",
        encoding="utf-8",
    )
    validated = load_and_validate_manifest(manifest)
    assert validated.checkpoint == checkpoint
    checkpoint.write_bytes(b"different")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_and_validate_manifest(manifest)
