"""Run official closed-loop batches, recovering only verified post-cleanup hangs."""
import argparse
import csv
import pathlib
import re
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--container', default='bench_anchor5_grpo')
p.add_argument('--port', type=int, default=8976)
p.add_argument('--start', type=int, default=0)
p.add_argument('--episodes', type=int, default=100)
p.add_argument('--batch-size', type=int, default=10)
p.add_argument('--sim-gpu', type=int, default=1)
p.add_argument('--evaluator', default='eval_socialnav_wheeled.py')
p.add_argument('--scene-dir', default='/mnt/data8t/yizhong/datasets/DynBench/isaacsim_scene')
a = p.parse_args()
root = pathlib.Path(a.output)

def complete(folder, start):
    count = min(a.batch_size, a.episodes - start)
    metric = folder / 'metric.csv'
    log = folder / 'eval.log'
    if not metric.exists() or not log.exists():
        return False
    with metric.open() as f:
        rows = list(csv.DictReader(f))
    return (len(rows) == count
            and sorted(int(r['episode']) for r in rows) == list(range(start, start + count))
            and len(list(folder.rglob('*.mp4'))) == count
            and '[INFO] Cleanup complete' in log.read_text(errors='replace'))

for start in range(a.start, a.episodes, a.batch_size):
    count = min(a.batch_size, a.episodes - start)
    folder = root / f'batch_{start:03d}_{start+count-1:03d}'
    if complete(folder, start):
        print(f'BATCH_VERIFIED_SKIP {start}', flush=True)
        continue
    if folder.exists():
        raise RuntimeError(f'Refusing to overwrite incomplete batch {folder}')
    folder.mkdir()
    inside = '/workspace/FLUX/' + root.name + '/' + folder.name
    cmd = ['docker', 'exec', '-e', f'CUDA_VISIBLE_DEVICES={a.sim_gpu}', '-e', 'PYTHONUNBUFFERED=1',
           '-e', 'PYTHONPATH=/workspace/FLUX', '-e',
           'FLUX_ISAAC_EXPERIENCE=/workspace/IsaacLab/apps/isaacsim_4_5/isaaclab.python.dyn.kit',
           a.container, '/bin/bash', '-lc',
           f'cd /workspace/FLUX && exec /isaac-sim/python.sh -u {a.evaluator} '
           f'--port {a.port} --gpu_id 0 --scene_dir {a.scene_dir} '
           f'--scene_index 0 --scene_scale 1.0 --num_envs 1 --num_episodes {count} --episode_start {start} '
           f'--speed 0.5 --stop_threshold -3.0 --output_dir {inside}']
    print(f'BATCH_START {start}', flush=True)
    with (folder / 'eval.log').open('w') as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        done_since = None
        while process.poll() is None:
            time.sleep(5)
            if not complete(folder, start):
                continue
            done_since = done_since or time.monotonic()
            if time.monotonic() - done_since < 60:
                continue
            print(f'POST_CLEANUP_HANG {start}: metrics and {count} videos verified', flush=True)
            pattern = '^/isaac-sim/kit/python/bin/python3 .*--output_dir ' + re.escape(inside) + '$'
            for signal in ('TERM', 'KILL'):
                subprocess.run(['docker', 'exec', a.container, 'pkill', '-'+signal, '-f', pattern], check=False)
                try:
                    process.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    pass
            if process.poll() is None:
                raise RuntimeError('Simulator did not terminate after verified completion')
        if not complete(folder, start):
            raise RuntimeError(f'Batch {start} failed, exit={process.returncode}')
    print(f'BATCH_DONE {start}', flush=True)
print('RUN_DONE', flush=True)
