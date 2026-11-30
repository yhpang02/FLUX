"""Read-only audit of embedded pedestrian GT; mmap leaves RGB-D storage untouched."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import torch


def audit(root):
    files = sorted(Path(root).glob("**/navdp_offline_*.pt"))
    if not files:
        raise FileNotFoundError(root)
    groups = defaultdict(lambda: defaultdict(int))
    errors, identities = [], []
    for path in files:
        group = path.name.split("_speed_")[0].removeprefix("navdp_offline_")
        stats = groups[group]
        stats["shards"] += 1
        try:
            data = torch.load(
                str(path), map_location="cpu", weights_only=False, mmap=True
            )
            meta = data["metadata"]
            stride = int(meta["camera_local_action_stride"])
            dt = float(meta["camera_local_trajectory_prediction_dt"])
            assert stride > 0 and math.isclose(stride / float(meta["source_hz"]), dt), (
                "clock mismatch"
            )
            assert meta["camera_profile_id"] == "world060_pitch0_hfov69_v1", (
                "camera contract"
            )
            assert meta["camera_local_action_steps"] == 24
            idx = data["sample_index"].long()
            identities.append(
                (path.name, len(idx), hashlib.sha256(idx.numpy().tobytes()).hexdigest())
            )
            for ei, ep in enumerate(data["episodes"]):
                required = (
                    "people_xy",
                    "people_id",
                    "world_camera_position_xy",
                    "world_camera_yaw",
                    "people_visible",
                )
                assert all(k in ep for k in required), "missing GT"
                xy, ids = ep["people_xy"], ep["people_id"]
                cam, yaw, vis = (
                    ep["world_camera_position_xy"],
                    ep["world_camera_yaw"],
                    ep["people_visible"].bool(),
                )
                T, P, _ = xy.shape
                assert (
                    xy.shape == (T, P, 2)
                    and ids.shape == (P,)
                    and len(ids.unique()) == P
                )
                assert cam.shape == (T, 2) and yaw.shape == (T,) and vis.shape == (T, P)
                assert len(ep["rgb"]) == T and len(ep["depth"]) == T
                assert all(bool(torch.isfinite(x).all()) for x in (xy, cam, yaw)), (
                    "nonfinite GT"
                )
                rel = xy - cam[:, None]
                forward = (
                    yaw.cos()[:, None] * rel[..., 0] + yaw.sin()[:, None] * rel[..., 1]
                )
                left = (
                    -yaw.sin()[:, None] * rel[..., 0] + yaw.cos()[:, None] * rel[..., 1]
                )
                geometric = (
                    (forward > 0)
                    & (
                        torch.atan2(left, forward).abs()
                        <= math.radians(
                            float(meta["pedestrian_visibility_fov_degrees"]) / 2
                        )
                    )
                    & (
                        rel.norm(dim=-1)
                        <= float(meta["pedestrian_visibility_max_distance_m"])
                    )
                )
                assert not bool((vis & ~geometric).any()), (
                    "visibility outside FOV/range"
                )
                steps = idx[idx[:, 0] == ei, 1]
                assert bool(((steps >= 0) & (steps < T)).all())
                counts = vis[steps].sum(-1)
                future_len = ((T - 1 - steps) // stride).clamp(0, 24)
                selected = counts.clamp(max=4)
                stats["samples"] += len(steps)
                stats["with_people"] += int((counts > 0).sum())
                stats["with_future_supervision"] += int(
                    ((counts > 0) & (future_len > 0)).sum()
                )
                stats["without_future_frames"] += int((future_len == 0).sum())
                stats["over_four_people"] += int((counts > 4).sum())
                stats["selected_tracks"] += int((selected * (future_len > 0)).sum())
                stats["valid_future_points"] += int((selected * future_len).sum())
                stats["full_future_tracks"] += int(
                    (selected * (future_len == 24)).sum()
                )
                stats["static_tracks"] += (
                    int(((xy[1:] - xy[:-1]).norm(dim=-1).amax(0) < 1e-5).sum())
                    if T > 1
                    else 0
                )
                stats["tracks"] += P
        except (
            AssertionError,
            KeyError,
            ValueError,
            IndexError,
            RuntimeError,
            OSError,
            TypeError,
        ) as exc:
            errors.append({"shard": str(path), "error": str(exc)})
    return {
        "dataset": str(root),
        "shards": len(files),
        "groups": dict(groups),
        "errors": errors,
        "sample_index_manifest_sha256": hashlib.sha256(
            json.dumps(identities).encode()
        ).hexdigest(),
        "visibility_definition": "current horizontal FOV and range; occlusion not verified",
        "target_frame": "current camera forward/left, metres; future samples at action stride",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = audit(args.dataset)
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result["errors"]))
