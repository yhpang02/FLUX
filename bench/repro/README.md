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
python3 bench/repro/run.py smoke --work /mnt/data8t/yizhong/bench-repro-run --gpu 0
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

## GPU smoke and container recovery

`smoke` runs one complete episode per method (Full Warehouse episode 0
by default) and writes separately to `<work>/smoke-runs/`. A terminal
collision or timeout is distinct from an infrastructure failure.

Check container GPU access with `docker exec <container> nvidia-smi -L`.
If the host sees the GPUs but the existing container shows
`Failed to initialize NVML`, start a separate container. From the FLUX
checkout on bench, with a free GPU and unoccupied policy ports:

```bash
B=/mnt/data8t/yizhong
C=isaacnav_bench_repro
docker run -d --name "$C" --gpus all --network host --ipc host --shm-size 8g \
  -e DISPLAY= -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -e NVIDIA_DRIVER_CAPABILITIES=all -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json \
  -v /mnt/data8t:/mnt/data8t \
  -v "$B/projects/IsaacLab_zeying_138c1eb:/workspace/IsaacLab" \
  -v "$B/datasets/isaac-sim-assets-1-4.5.0:/workspace/NavDP/assets/isaacsim_assets" \
  -v "$B/datasets:/workspace/datasets" \
  -v "$(pwd):/workspace/FLUX" \
  --entrypoint /bin/bash flux:v1-local -c 'sleep infinity'
docker exec "$C" nvidia-smi -L
python3 bench/repro/run.py smoke --work "$B/bench-repro-fresh" --container "$C" --gpu 0
```

If Kit starts but scene initialization stalls in
`ViewportAPI.updates_enabled`, the headless GUI viewport toggle can be
bypassed without disabling offscreen robot cameras. Apply
`isaaclab-headless-viewport.patch` only to a dedicated checkout at the
pinned IsaacLab revision:

```bash
git clone --no-checkout "$B/projects/IsaacLab_zeying_138c1eb" "$B/IsaacLab-bench-offscreen"
git -C "$B/IsaacLab-bench-offscreen" checkout --detach 138c1eb6d102386edb88cdb50f0f24ae7c857850
git -C "$B/IsaacLab-bench-offscreen" apply "$(pwd)/bench/repro/isaaclab-headless-viewport.patch"
git -C "$B/IsaacLab-bench-offscreen" commit -am 'Apply bench headless viewport workaround'
```

In the fresh container command, mount this checkout at
`/workspace/IsaacLab` in place of the original, and use the newly
created container name with `--container`. Record the workaround with
the run; leave the original IsaacLab checkout untouched.

Passing `prepare`, `check`, or `nvidia-smi` is not an end-to-end
smoke pass. Verify a per-method `COMPLETE` marker and the corresponding
episode output. On the 2026-11-30 bench, the old container lost NVML,
and a fresh container passed CUDA and reached scene initialization.
The viewport workaround then reached camera initialization, where Kit
stalled in `HydraTexture.create_hydra_texture`; this run did not validate
episode completion. Do not treat the workaround as a verified fix for
the camera stall.

### Bench recovery confirmed on 2026-11-30

The original container `isaacnav_dynbench_gpu1_20261025` had lost
NVML access. Once confirmed idle, restarting **only that container**
restored GPU access and allowed the unmodified packaged evaluator to
complete iPlanner Hospital episode 0 on GPU0 with a per-method
`COMPLETE` marker and `summary.json`. This did not require the viewport
patch. Do not restart an active or shared container without coordinating
with the job owners.

The successful iPlanner smoke is under
`/mnt/data8t/yizhong/bench-repro-restored.J8MZD0/smoke-runs/Hospital/lookahead/iplanner/`.
This confirms that the packaged runner can complete a closed-loop
episode in the restored container; it does not by itself validate all
eight methods or a freshly recreated container.
