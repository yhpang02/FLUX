"""Download ready randomized RGB/trajectory bundles and update the local gallery."""

import argparse
import fcntl
import io
import json
import os
import shlex
import subprocess
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

from plot_pedestrian_predictions import render
from watch_pedestrian_predictions import atomic_text, publish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "remote-output", "run", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".watcher.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    atomic_text(root / "watcher.pid", str(os.getpid()))
    state_path = root / "watcher_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if state.get("mode") != "random" or state.get("run") != args.run:
        state = {"mode": "random", "run": args.run, "host": args.host, "done": []}
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", args.host]
    while True:
        try:
            script = (
                "from pathlib import Path\nimport json\nprint(json.dumps([p.name for p in sorted(Path("
                + repr(args.remote_output)
                + ').glob("step_*.tar.gz"))]))\n'
            )
            listing = subprocess.run(
                ssh + ["python3 -"],
                input=script,
                text=True,
                capture_output=True,
                timeout=30,
                check=True,
            )
            for name in json.loads(listing.stdout):
                if Path(name).name != name:
                    raise ValueError("Unexpected archive name")
                key = "random_" + name.removesuffix(".tar.gz")
                if key in state["done"]:
                    continue
                result = subprocess.run(
                    ssh + ["cat " + shlex.quote(args.remote_output + "/" + name)],
                    capture_output=True,
                    timeout=45,
                    check=True,
                )
                directory = root / "runs" / Path(args.run).name / key
                directory.mkdir(parents=True, exist_ok=True)
                with tarfile.open(
                    fileobj=io.BytesIO(result.stdout), mode="r:gz"
                ) as archive:
                    for member in archive:
                        target = (directory / member.name).resolve()
                        if (
                            not member.isfile()
                            or directory.resolve() not in target.parents
                        ):
                            raise ValueError("Invalid bundle path")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(archive.extractfile(member).read())
                render(directory / "before.json", directory / "after.json", directory)
                record = json.loads((directory / "after.json").read_text())
                state["done"].append(key)
                state["latest_step"] = record["step"]
                state["latest_directory"] = key
                state["sample_ids"] = [s["sample_id"] for s in record["samples"]]
                publish(root, directory, state, args.run)
                print(
                    json.dumps({"published": key, "samples": state["sample_ids"]}),
                    flush=True,
                )
            state["error"] = None
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            KeyError,
            tarfile.TarError,
        ) as error:
            state["error"] = str(error)
            print("RETRY", str(error), flush=True)
        state["last_check"] = datetime.now(timezone.utc).isoformat()
        atomic_text(state_path, json.dumps(state, indent=2))
        time.sleep(30)


if __name__ == "__main__":
    main()
