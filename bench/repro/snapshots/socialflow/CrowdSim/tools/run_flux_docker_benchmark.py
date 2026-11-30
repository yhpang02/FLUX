"""Launch a reproducible FLUX/DynBench evaluation from a model manifest."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CrowdSim.benchmarking.flux_manifest import (  # noqa: E402
    ValidatedManifest,
    episode_batches,
    load_and_validate_manifest,
    write_snapshot,
)


def _run(command: list[str], *, capture: bool = False) -> str:
    result = subprocess.run(
        command, check=True, text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout.strip() if capture else ""


def _docker_exists(container: str) -> bool:
    result = subprocess.run(
        ["docker", "inspect", container], stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def _ensure_container(manifest: ValidatedManifest) -> None:
    docker = manifest.values["docker"]
    container = str(docker["container"])
    image = str(docker["image"])
    expected_image_id = str(docker["image_id"])
    actual_image_id = _run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        capture=True,
    )
    if actual_image_id != expected_image_id:
        raise RuntimeError(
            f"Docker image ID mismatch: expected {expected_image_id}, "
            f"got {actual_image_id}"
        )
    if _docker_exists(container):
        actual_image = _run(
            ["docker", "inspect", "--format", "{{.Config.Image}}", container],
            capture=True,
        )
        if actual_image != image:
            raise RuntimeError(
                f"container {container} uses {actual_image}, expected {image}"
            )
        actual_mounts = json.loads(_run(
            ["docker", "inspect", "--format", "{{json .Mounts}}", container],
            capture=True,
        ))
        mounted = {
            (str(Path(item["Source"]).resolve()), item["Destination"])
            for item in actual_mounts
        }
        expected = {
            (str(Path(host).expanduser().resolve()), str(target))
            for host, target in docker["mounts"].items()
        }
        missing = sorted(expected - mounted)
        if missing:
            raise RuntimeError(
                f"container {container} is missing required mounts: {missing}"
            )
        _run(["docker", "start", container])
        return
    command = [
        "docker", "run", "-d", "--name", container, "--gpus", "all",
        "--network", "host", "--ipc", "host", "--entrypoint", "/bin/bash",
    ]
    for host, target in docker["mounts"].items():
        command.extend(["-v", f"{Path(host).expanduser().resolve()}:{target}"])
    command.extend([image, "-lc", "sleep infinity"])
    _run(command)


def _container_path(manifest: ValidatedManifest, host_path: Path) -> str:
    resolved = host_path.resolve()
    matches = []
    for host, target in manifest.values["docker"]["mounts"].items():
        host_root = Path(host).expanduser().resolve()
        try:
            relative = resolved.relative_to(host_root)
        except ValueError:
            continue
        matches.append((len(host_root.parts), Path(str(target)) / relative))
    if not matches:
        raise ValueError(f"path is not covered by docker.mounts: {resolved}")
    return str(max(matches, key=lambda item: item[0])[1])


def _write_server_script(manifest: ValidatedManifest, output: Path) -> Path:
    values = manifest.values
    server = values["server"]
    docker = values["docker"]
    runtime = _container_path(manifest, manifest.runtime_repo)
    checkpoint = _container_path(manifest, manifest.checkpoint)
    flux = _container_path(manifest, manifest.flux_repo)
    command = [
        "docker", "exec", "-e", f"CUDA_VISIBLE_DEVICES={server['gpu']}",
        "-e", "PYTHONUNBUFFERED=1", "-e", f"PYTHONPATH={runtime}:{flux}",
        str(docker["container"]), "/bin/bash", "-lc",
        " ".join(shlex.quote(value) for value in [
            "cd", runtime, "&&", str(server.get("python", "/isaac-sim/kit/python/bin/python3")),
            "-u", f"{runtime}/{server['entrypoint']}", "--port", str(server["port"]),
            "--device", "cuda:0", "--algorithm", str(server["algorithm"]),
            "--checkpoint", checkpoint, "--flux-root", flux, "--candidates",
            str(server["candidates"]), "--flow-steps", str(server["flow_steps"]),
            "--mode-decision", str(server["mode_decision"]),
        ]).replace("'&&'", "&&"),
    ]
    script = output / "server.sh"
    script.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\nexec "
        + " ".join(shlex.quote(part) for part in command)
        + "\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _wait_for_health(manifest: ValidatedManifest, output: Path) -> dict:
    server = manifest.values["server"]
    url = f"http://127.0.0.1:{server['port']}/health"
    deadline = time.monotonic() + float(server.get("startup_timeout_s", 180))
    last_error = None
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=3) as response:
                health = json.load(response)
            break
        except Exception as error:
            last_error = error
            time.sleep(2)
    else:
        raise RuntimeError(f"model server health timeout: {last_error}")
    for key, expected in server.get("health", {}).items():
        value = health
        for component in str(key).split("."):
            value = value[component]
        if value != expected:
            raise RuntimeError(
                f"health mismatch for {key}: expected {expected!r}, got {value!r}"
            )
    (output / "server_health.json").write_text(
        json.dumps(health, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return health


def _write_evaluation_script(manifest: ValidatedManifest, output: Path) -> Path:
    values = manifest.values
    evaluation = values["evaluation"]
    docker = values["docker"]
    flux = _container_path(manifest, manifest.flux_repo)
    output_container = _container_path(manifest, output)
    scene_dir = str(evaluation["scene_dir"])
    script = output / "evaluate.sh"
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for start, count in episode_batches(
        int(evaluation["episodes"]), int(evaluation["batch_size"])
    ):
        end = start + count - 1
        batch = f"batch_{start:03d}_{end:03d}"
        log = output / batch / "eval.log"
        lines.extend([
            f"mkdir -p {shlex.quote(str(log.parent))}",
            f"echo {shlex.quote('BATCH_START ' + batch)} $(date -Is) | tee -a {shlex.quote(str(output / 'progress.log'))}",
            " ".join(shlex.quote(part) for part in [
                "docker", "exec", "-e", f"CUDA_VISIBLE_DEVICES={evaluation['gpu']}",
                "-e", "PYTHONUNBUFFERED=1", "-e", f"PYTHONPATH={flux}",
                "-e", f"FLUX_ISAAC_EXPERIENCE={evaluation['experience']}",
                str(docker["container"]), "/bin/bash", "-lc",
                " ".join(shlex.quote(value) for value in [
                    "cd", flux, "&&", str(evaluation.get("python", "/isaac-sim/python.sh")),
                    "-u", f"{flux}/{evaluation['entrypoint']}", "--port", str(values["server"]["port"]),
                    "--gpu_id", "0", "--scene_dir", scene_dir, "--scene_index",
                    str(evaluation["scene_index"]), "--scene_scale", str(evaluation["scene_scale"]),
                    "--num_envs", "1", "--num_episodes", str(count), "--episode_start",
                    str(start), "--speed", str(evaluation["speed"]), "--stop_threshold",
                    str(evaluation["stop_threshold"]), "--output_dir", f"{output_container}/{batch}",
                ]).replace("'&&'", "&&"),
            ]) + f" > {shlex.quote(str(log))} 2>&1",
            f"echo {shlex.quote('BATCH_DONE ' + batch)} $(date -Is) | tee -a {shlex.quote(str(output / 'progress.log'))}",
        ])
    lines.append(
        f"echo RUN_DONE $(date -Is) | tee -a {shlex.quote(str(output / 'progress.log'))}"
    )
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    script.chmod(0o755)
    return script


def launch(manifest: ValidatedManifest) -> Path:
    if shutil.which("docker") is None or shutil.which("tmux") is None:
        raise RuntimeError("docker and tmux are required")
    output_root = Path(manifest.values["output"]["root"]).expanduser().resolve()
    for required_path in (
        manifest.runtime_repo, manifest.flux_repo, manifest.isaaclab_repo,
        manifest.checkpoint, output_root
    ):
        _container_path(manifest, required_path)
    _ensure_container(manifest)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = output_root / f"{manifest.name}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    write_snapshot(manifest, output / "resolved_manifest.json")
    server_script = _write_server_script(manifest, output)
    server_session = f"{manifest.name}_server_{stamp}"[:80]
    eval_session = f"{manifest.name}_eval_{stamp}"[:80]
    _run([
        "tmux", "new-session", "-d", "-s", server_session,
        f"{server_script} > {output / 'server.log'} 2>&1",
    ])
    _wait_for_health(manifest, output)
    evaluation_script = _write_evaluation_script(manifest, output)
    _run(["tmux", "new-session", "-d", "-s", eval_session, str(evaluation_script)])
    (output / "sessions.json").write_text(json.dumps({
        "server": server_session, "evaluation": eval_session,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output), "server_session": server_session,
        "evaluation_session": eval_session,
    }, indent=2))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("action", choices=("validate", "launch"))
    args = parser.parse_args()
    manifest = load_and_validate_manifest(args.manifest)
    if args.action == "validate":
        print(json.dumps(manifest.snapshot(), indent=2, sort_keys=True))
    else:
        launch(manifest)


if __name__ == "__main__":
    main()
