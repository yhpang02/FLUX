"""Materialize and run the eight-method DynBench package from this branch."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH = "/mnt/data8t/yizhong"
SIM = "isaacnav_dynbench_gpu1_20261025"

# Old directory name, source remote (None = this FLUX repository), pinned commit,
# and optional committed overlay. Never use a floating branch for a dependency.
SOURCES = {
    "FLUX_multimethod_repeat_6bf7c0d_20261107": (None, "6bf7c0d3964329b3afd3b145513ac3a6c6c002a0", "main"),
    "FLUX_full_lookahead_c68fe13_20261108": (None, "c68fe13d77f4a15a0e75846e40a85b2dba20c82c", "lookahead"),
    "FLUX_continuous_suite_v1_20261021": (None, "6bf7c0d3964329b3afd3b145513ac3a6c6c002a0", None),
    "FLUX_native_guard_6f5b4ff": (None, "6f5b4ff6205c8c314083ab10da8444c7c63b0b3a", None),
    "FLUX_dc5a4b4_20261014_220943": (None, "dc5a4b405673f4de7c335eeb6e76c01c3effe963", None),
    "NavDP_xnavdp_forward16_20261114": ("https://github.com/InternRobotics/NavDP.git", "bff5eb8857f50e082243fb455d312409daabc3aa", "navdp"),
    "NavOL_e14c963_20261101": ("https://github.com/LogosIntelligenceLab/NavOL.git", "e14c963bd10f7b2fd6e1c1317bf57f439682a554", "navol"),
}
SNAPSHOT = "a6b6_avoid_u100_3c220b3_20261016_165154"
GROUPS = (
    ("lookahead", "iplanner_viplanner_full_lookahead_2x3x100_gpu1_20261108", ("iplanner", "viplanner")),
    ("standard", "navdp_sft_flux_xnavdp_navol_5x3x100_gpu1_r2_20261109", ("navdp", "sft", "flux", "navol")),
    ("forward16", "xnavdp_forward16_2x300_gpu0_20261115_v2", ("xnavdp_forward16_round1",)),
    ("ranger", "ranger_safe_positive_rms020_u100_3x100_gpu1_20261029_031205", ("safe_positive_rms020_u100",)),
)


def git(path, *args, capture=False):
    return subprocess.run(["git", "-C", str(path), *args], check=True,
                          text=True, stdout=subprocess.PIPE if capture else None).stdout


def materialize(work):
    code = work / "code"
    code.mkdir(parents=True, exist_ok=True)
    revision = git(ROOT, "rev-parse", "HEAD", capture=True).strip()
    marker = code / ".package-revision"
    if marker.exists():
        if marker.read_text().strip() != revision:
            raise SystemExit("Package revision changed; use a new work directory")
        for name in SOURCES:
            if git(code / name, "status", "--porcelain", capture=True).strip():
                raise SystemExit(f"Generated checkout has local changes: {name}")
        return
    if any(code.iterdir()):
        raise SystemExit("Incomplete source preparation; use a new work directory")
    for name, (remote, ref, overlay) in SOURCES.items():
        target = code / name
        git(code, "clone", "--quiet", "--no-checkout", remote or str(ROOT), str(target))
        git(target, "checkout", "--quiet", "--detach", ref)
        if overlay:
            shutil.copytree(HERE / "snapshots" / overlay, target, dirs_exist_ok=True)
            git(target, "add", "--force", "--", *[str(p.relative_to(HERE / "snapshots" / overlay))
                                                 for p in (HERE / "snapshots" / overlay).iterdir()])
            git(target, "-c", "user.name=Bench Reproduction",
                "-c", "user.email=bench-repro@localhost", "commit", "--quiet",
                "-m", f"Apply committed bench snapshot {revision[:12]} ({overlay})")
    shutil.copytree(HERE / "snapshots" / "socialflow", code / SNAPSHOT)
    marker.write_text(revision + "\n")


def remap(obj, replacements):
    if isinstance(obj, str):
        for old, new in replacements:
            obj = obj.replace(old, new)
        return obj
    if isinstance(obj, list):
        return [remap(e, replacements) for e in obj]
    if isinstance(obj, dict):
        return {remap(k, replacements): remap(v, replacements) for k, v in obj.items()}
    return obj


def configs(args):
    replacements = [(f"{BENCH}/projects/{name}", str(args.work / "code" / name))
                    for name in (*SOURCES, SNAPSHOT)]
    replacements += [(SIM, args.container)]
    for group, original, names in GROUPS:
        manifest = json.loads((HERE / "manifests" / original / "manifest.json").read_text())
        cfg = remap(manifest["config"], replacements)
        cfg["output"] = str(args.work / "runs" / group)
        cfg["models"] = {name: cfg["models"][name] for name in names}
        for key in ("dependencies", "wait_for_complete", "allowed_resident_commands"):
            cfg[key] = []
        cfg.pop("on_complete_command", None)
        if args.gpu is not None:
            cfg["gpus"] = [args.gpu]
            for model in cfg["models"].values():
                model["server_command"] = [
                    re.sub(r"^CUDA_VISIBLE_DEVICES=\d+$", f"CUDA_VISIBLE_DEVICES={args.gpu}", arg)
                    for arg in model["server_command"]
                ]
        # The original suite may hash inputs for omitted methods too. Keep only
        # hashes that belong to the chosen method commands, plus the evaluator.
        if group in ("standard", "forward16"):
            argv = {arg for m in cfg["models"].values() for arg in m["server_command"]}
            suite_files = ("runtime_fix/eval_render_safe.py", "tools/run_continuous_suite.py")
            def keep(p):
                return (p in argv or p.endswith(suite_files)
                        or (group == "forward16" and p.endswith(
                            ("/policy_agent.py", "/policy_server.py"))))

            cfg["provenance_files"] = [p for p in cfg.get("provenance_files", []) if keep(p)]
            cfg["required_sha256"] = {
                p: h for p, h in cfg.get("required_sha256", {}).items()
                if keep(p)
            }
        yield group, cfg


def smoke_dataset(source, dest, scene):
    """Keep original scene assets and a byte-identical episode 0."""
    if not (dest / "manifest.json").exists():
        manifest = json.loads((source / "manifest.json").read_text())
        records = [r for r in manifest["records"] if r["scene"] == scene and r["episode"] == 0]
        if len(records) != 1:
            raise SystemExit(f"Expected exactly one episode-0 record for {scene}")
        folder = dest / scene
        folder.mkdir(parents=True)
        for entry in (source / scene).iterdir():
            if entry.name.startswith("episode_") and entry.name != "episode_0.json":
                continue
            (folder / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
        view = dest / "scene_views" / scene
        view.mkdir(parents=True)
        (view / scene).symlink_to(folder, target_is_directory=True)
        manifest.update(records=records, count_per_scene=1, total_episodes=1,
                        scenes={scene: dict(manifest["scenes"][scene], episodes=1)})
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dest


def preflight(cfg):
    missing = []
    runner = Path(cfg["code_root"]) / "tools" / "run_continuous_suite.py"
    for p in (runner, Path(cfg["dataset"]) / "manifest.json",
              *map(Path, cfg.get("provenance_files", [])),
              *map(Path, cfg.get("required_sha256", {}))):
        if not p.is_file():
            missing.append(str(p))
    for model in cfg["models"].values():
        for arg in model["server_command"]:
            if arg.startswith("/") and not arg.startswith(("/isaac-sim/", "/workspace/")):
                if not Path(arg).exists():
                    missing.append(arg)
    if missing:
        raise SystemExit("Missing bench inputs:\n" + "\n".join(sorted(set(missing))))
    for path, expected in cfg.get("required_sha256", {}).items():
        with open(path, "rb") as stream:
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != expected:
            raise SystemExit(f"Pinned input changed: {path}")
    return runner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "prepare", "check", "run", "smoke"))
    p.add_argument("--work", type=Path, required=True,
                   help="Fresh work directory under the Docker-shared /mnt/data8t mount")
    p.add_argument("--gpu", type=int, choices=(0, 1), help="Override recorded host GPUs")
    p.add_argument("--container", default=SIM)
    p.add_argument("--group", choices=tuple(row[0] for row in GROUPS))
    p.add_argument("--scene", choices=("Full_Warehouse", "Hospital", "Office"),
                   default="Full_Warehouse", help="Scene for smoke (episode 0 only)")
    args = p.parse_args()
    args.work = args.work.resolve()
    selected = [(g, c) for g, c in configs(args) if args.group in (None, g)]
    if args.action == "plan":
        for group, cfg in selected:
            print(group, ", ".join(cfg["models"]), f"({len(cfg['scenes']) * cfg['episodes']} ep/method)")
        return
    if args.action in ("prepare", "run", "smoke"):
        materialize(args.work)
    if args.action == "prepare":
        return
    for group, cfg in selected:
        runner = preflight(cfg)
        if args.action == "check":
            print(group, "file and configured checksum checks passed")
            continue
        if args.action == "smoke":
            cfg["dataset"] = str(smoke_dataset(Path(cfg["dataset"]),
                                              args.work / "smoke-inputs" / args.scene,
                                              args.scene))
            cfg["scenes"] = [args.scene]
            cfg["episodes"] = 1
            cfg.pop("episode_ids", None)
            cfg["output"] = str(args.work / "smoke-runs" / args.scene / group)
        config = args.work / f"{args.action}-{group}.json"
        config.write_text(json.dumps(cfg, indent=2) + "\n")
        subprocess.run([sys.executable, str(runner), "--config", str(config)], check=True)
        if not (Path(cfg["output"]) / "COMPLETE").is_file():
            raise SystemExit(f"Incomplete group: {group}; inspect {cfg['output']}")


if __name__ == "__main__":
    main()
