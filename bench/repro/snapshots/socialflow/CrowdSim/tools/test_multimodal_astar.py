"""Plan and visualize sparse left/center/right A* route topologies on a map."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from CrowdSim.scene_setup import resolve_repo_path
from CrowdSim.utils.config_loader import cfg_path, load_config
from CrowdSim.utils.map_metadata import load_occupancy_map_metadata
from CrowdSim.world.builder import _make_nav_config, _resolve_scene
from CrowdSim.world.map import NavigationTask

def sparse(path, spacing):
    path = np.asarray(path, dtype=np.float32)
    if len(path) <= 2: return path
    keep = [0]; acc = 0.0
    for i in range(1, len(path)):
        acc += float(np.linalg.norm(path[i] - path[i-1]))
        if acc >= spacing or i == len(path)-1:
            keep.append(i); acc = 0.0
    return path[np.asarray(keep)]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='CrowdSim/config/collect/ppo.yaml')
    p.add_argument('--output', default='output/analysis/multimodal_astar.png')
    p.add_argument('--spacing', type=float, default=0.8)
    p.add_argument('--offset', type=float, default=1.5)
    args = p.parse_args()
    cfg = load_config(cfg_path(args.config, ROOT)); scene = _resolve_scene(cfg['scene'])
    meta = load_occupancy_map_metadata(resolve_repo_path(scene['scene_map']))
    nav = _make_nav_config(meta, 1, 'cpu', cfg, scene)
    nav.num_humanoids = 0; nav.num_robots = 1
    task = NavigationTask(nav, 1)
    start, goal = task.starts_xy[0], task.goals_xy[0]
    delta = goal - start; norm = max(float(np.linalg.norm(delta)), 1e-6)
    left = np.array([-delta[1], delta[0]], dtype=np.float32) / norm
    paths = []
    for name, sign in [('right', -1.0), ('center', 0.0), ('left', 1.0)]:
        found = None
        for frac in (.35, .5, .65):
            for scale in (1.0, .75, 1.25, .5, 1.5):
                via = start + frac * delta + sign * args.offset * scale * left
                a = task.planner.get_astar_path(task.world_to_pixel(start), task.world_to_pixel(via))
                b = task.planner.get_astar_path(task.world_to_pixel(via), task.world_to_pixel(goal))
                if a is not None and b is not None:
                    first = np.asarray([task.pixel_to_world(x) for x in a], np.float32)
                    second = np.asarray([task.pixel_to_world(x) for x in b], np.float32)
                    found = np.vstack((first[:-1], second)); break
            if found is not None: break
        if found is not None: paths.append((name, sparse(found, args.spacing)))
    image = plt.imread(meta.image_path)
    fig, ax = plt.subplots(figsize=(10, 8)); ax.imshow(image, cmap='gray', origin='upper')
    colors = {'left':'tab:blue','center':'tab:green','right':'tab:red'}
    for name, path in paths:
        px = np.asarray([task.world_to_pixel(x) for x in path]); ax.plot(px[:,1], px[:,0], '-o', ms=4, lw=2, label=f'{name} ({len(path)} pts)')
        for i, (y,x) in enumerate(px): ax.text(x+3,y, str(i), color=colors[name], fontsize=8)
    s = task.world_to_pixel(start); g = task.world_to_pixel(goal)
    ax.scatter([s[1],g[1]],[s[0],g[0]], c=['black','gold'], s=70, edgecolors='white', label='start / goal')
    ax.set_title('Multimodal A* routes with sparse topology points'); ax.legend(); ax.set_axis_off()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True); fig.savefig(args.output, dpi=160, bbox_inches='tight'); print(f'Saved {args.output}; routes={[(n,len(p)) for n,p in paths]}')

if __name__ == '__main__': main()
