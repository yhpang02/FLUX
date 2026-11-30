# DynBench handoff: eight methods, three scenes

Use this one FLUX branch. The committed snapshots replace the former
hand-edited bench copies. The launcher uses pinned historical evaluator
revisions rather than merging their behavioral differences:

| Execution group | Methods | Evaluator baseline |
| --- | --- | --- |
| lookahead | iPlanner, ViPlanner | c68fe13, with the recorded runner snapshot |
| standard | NavDP, SFT (6+6), FLUX, NavOL | 6bf7c0d, with the recorded runner snapshot |
| forward16 | X-NavDP forward-16, first repeat | 6bf7c0d, with the recorded runner snapshot |
| ranger | RANGER safe-positive u100 | 6bf7c0d, original continuous runner |

Each method runs 100 episodes in each of Full Warehouse, Hospital, and
Office (2,400 episodes total). Grouped execution preserves the existing
controller settings. This is one run per method, not a regeneration of
all historical repeats used for paper averages.

## On bench

The checkout can live anywhere; use a **new work directory under the bench
Docker bind mount** `/mnt/data8t`. Commands run from the FLUX checkout:

```bash
python3 bench/repro/run.py plan --work /mnt/data8t/yizhong/bench-repro-run
python3 bench/repro/run.py prepare --work /mnt/data8t/yizhong/bench-repro-run
python3 bench/repro/run.py check --work /mnt/data8t/yizhong/bench-repro-run
python3 bench/repro/run.py run --work /mnt/data8t/yizhong/bench-repro-run
```

`prepare` creates isolated, pinned checkouts and commits the checked-in
overlays to those checkouts; it does not copy or edit the old bench
working trees and does not start the simulator. `check` checks declared
inputs and pinned checkpoint/config hashes, not closed-loop behavior.
The launcher accepts `--group` to run a single group, and `--gpu 0` or
`--gpu 1` to override the recorded host GPU. Outputs are under
`<work>/runs/`, separate from the historical result directories.

The checkpoints, environment directories, episode assets, and Docker
image are external inputs, not embedded in Git. Use the exact paths and
versions in the source manifests. The existing container
`isaacnav_dynbench_gpu1_20261025` uses image `flux:v1-local` (image ID
`sha256:176db1c48d3e3acee4f1f8fe7ec17df6d6e9d2ed22e88a81acab91cb92051681`),
`/mnt/data8t` as a same-path mount, the Isaac Sim 4.5.0 asset mount at
`/workspace/NavDP/assets/isaacsim_assets`, and IsaacLab commit
`138c1eb6d102386edb88cdb50f0f24ae7c857850` mounted at
`/workspace/IsaacLab`. Preserve the container's `/workspace/FLUX`
working-directory bind and resolve the symlinks in the canonical
`main_three_scenes_20261020` asset set. The manifests name the required
Python environments and weight files. This branch covers the closed-loop
evaluation, not training, open-loop ablations, or optional video tooling.
