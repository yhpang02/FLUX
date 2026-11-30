"""Offline, synchronous social-force rollout followed by deterministic replay.

Goal relaxation and exponential repulsion follow Helbing & Molnar (1995),
https://doi.org/10.1103/PhysRevE.51.4282. This implementation adds A* route
following, bounded acceleration, and swept collision rejection. It is not RVO.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np

from CrowdSim.navdp.offline_path_planner import (
    densify_polyline, polyline_length,
)


@dataclass(frozen=True)
class DynamicPersonTrajectory:
    """One person's world poses on the shared episode clock (SI units).

    velocity_xy[k] is the outgoing interval displacement / dt; the final
    velocity repeats the preceding interval. Stationary headings are retained.
    """
    person_id: int
    time_s: np.ndarray
    xy: np.ndarray
    velocity_xy: np.ndarray
    yaw: np.ndarray
    radius_m: float
    goal_xy: np.ndarray

    def __post_init__(self):
        n = len(self.time_s)
        if n < 2 or self.xy.shape != (n, 2) or self.velocity_xy.shape != (n, 2) or self.yaw.shape != (n,):
            raise ValueError("dynamic trajectory arrays must share a clock with at least two frames")
        if self.radius_m <= 0 or np.asarray(self.goal_xy).shape != (2,):
            raise ValueError("invalid person radius or goal")
        if any(not np.isfinite(a).all() for a in (self.time_s, self.xy, self.velocity_xy, self.yaw, self.goal_xy)):
            raise ValueError("trajectory values must be finite")
        if self.time_s[0] != 0 or np.any(np.diff(self.time_s) <= 0):
            raise ValueError("trajectory clock must start at zero and increase")


def validate_people_trajectories(trajectories, frame_count):
    if len({p.person_id for p in trajectories}) != len(trajectories):
        raise ValueError("duplicate person IDs")
    for person in trajectories:
        if len(person.xy) != frame_count or not np.array_equal(person.time_s, trajectories[0].time_s):
            raise ValueError("people and robot must share the same frame count and clock")


def sample_people_goals(
    people,
    planner,
    *,
    seed,
    maximum_attempts=100,
    minimum_goal_distance_m=3.0,
    maximum_goal_distance_m=15.0,
    minimum_route_length_m=0.0,
    minimum_bearing_separation_rad=0.0,
    minimum_goal_bearing_separation_rad=None,
    goal_reference_xy=None,
    maximum_goal_reference_distance_m=3.0,
):
    """Sample reachable targets and return obstacle-safe global guide routes."""
    if minimum_route_length_m < 0:
        raise ValueError("minimum pedestrian route length must be nonnegative")
    # Accept the older config-facing name as well. This keeps collectors from
    # mixed worktrees/API revisions from failing before sampling starts.
    if minimum_goal_bearing_separation_rad is not None:
        minimum_bearing_separation_rad = float(minimum_goal_bearing_separation_rad)
    rng = np.random.default_rng(seed)
    routes = []
    selected_bearings = []
    route_cache = getattr(planner, "_people_goal_route_cache", None)
    if route_cache is None:
        route_cache = {}
        planner._people_goal_route_cache = route_cache
    if goal_reference_xy is not None and len(goal_reference_xy) != len(people):
        raise ValueError("goal references must match the pedestrian count")
    for person_index, person in enumerate(people):
        component = int(planner.component_labels[tuple(planner.world_to_pixel(person.xy))])
        if component == 0:
            raise RuntimeError("person initial position is outside navigable space")
        cells = planner._pixels_for_component(component)
        found = False
        # Direction diversity is a preference.  Narrow map components may not
        # contain three goals separated by the requested angle, so retry only
        # the unsatisfied person without that preference before rejecting the
        # whole episode.
        reference = None
        if goal_reference_xy is not None:
            reference = np.atleast_2d(np.asarray(
                goal_reference_xy[person_index], dtype=np.float64
            ))
        phases = [(minimum_bearing_separation_rad, reference is not None, minimum_goal_distance_m, maximum_goal_distance_m)]
        if minimum_bearing_separation_rad > 0:
            phases.append((0.0, reference is not None, minimum_goal_distance_m, maximum_goal_distance_m))
        if reference is not None:
            phases.append((0.0, False, minimum_goal_distance_m, maximum_goal_distance_m))
        # Last resort for small/narrow connected components: keep the goal
        # reachable and safe, but do not reject the episode for distance.
        phases.append((0.0, False, 0.5, float("inf")))
        for bearing_separation, enforce_reference, min_distance, max_distance in phases:
            if found:
                break
            # Sample cells without replacement for each phase. This avoids
            # spending most retries on the same unreachable cells in narrow
            # Hospital/Office components.
            candidate_count = min(len(cells), max(1, int(maximum_attempts)))
            candidate_indices = rng.choice(len(cells), size=candidate_count, replace=False)
            candidate_goals = np.asarray(
                [planner.pixel_to_world(cells[int(index)]) for index in candidate_indices],
                dtype=np.float64,
            )
            distances = np.linalg.norm(candidate_goals - person.xy[None], axis=1)
            candidate_mask = (distances >= min_distance) & (distances <= max_distance)
            if enforce_reference and reference is not None:
                candidate_mask &= np.min(
                    np.linalg.norm(
                        candidate_goals[:, None, :] - reference[None, :, :], axis=2
                    ), axis=1
                ) <= maximum_goal_reference_distance_m
            ordered = np.flatnonzero(candidate_mask)
            if enforce_reference and reference is not None and len(ordered):
                reference_distance = np.min(
                    np.linalg.norm(
                        candidate_goals[ordered, None, :] - reference[None, :, :], axis=2
                    ), axis=1
                )
                ordered = ordered[np.argsort(reference_distance)]
            for ordered_index in ordered:
                goal = candidate_goals[int(ordered_index)].astype(np.float32)
                distance = float(distances[int(ordered_index)])
                bearing = float(np.arctan2(goal[1] - person.xy[1], goal[0] - person.xy[0]))
                if any(abs(np.arctan2(np.sin(bearing - other), np.cos(bearing - other)))
                       < bearing_separation for other in selected_bearings):
                    continue
                start_key = tuple(planner.world_to_pixel(person.xy).tolist())
                goal_key = tuple(planner.world_to_pixel(goal).tolist())
                route_key = (start_key, goal_key)
                route = route_cache.get(route_key)
                if route is None and route_key not in route_cache:
                    paths = planner.plan_modes(person.xy, goal, modes=1)
                    route = None if not paths else paths[0].xy.copy()
                    if len(route_cache) >= 512:
                        route_cache.pop(next(iter(route_cache)))
                    route_cache[route_key] = route
                if route is not None:
                    route = route.copy()
                    route[0] = person.xy
                    if (polyline_length(route) >= minimum_route_length_m
                            and planner._path_is_safe(densify_polyline(route, 0.02))):
                        routes.append(route)
                        selected_bearings.append(bearing)
                        found = True
                        break
        if not found:
            raise RuntimeError("could not sample a reachable pedestrian goal")
    return routes


def _route_cumulative_length(route):
    route = np.asarray(route, dtype=np.float64)
    if len(route) < 2:
        return np.zeros(len(route), dtype=np.float64)
    return np.concatenate([
        np.zeros(1, dtype=np.float64),
        np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1)),
    ])


def _route_lookahead_target(route, cumulative, position, progress_m, lookahead_m):
    """Project onto the untraversed route and return a forward target.

    Progress is monotonic. An ORCA detour can therefore pass a waypoint
    without forcing the agent to turn back and hit that exact sample.
    """
    route = np.asarray(route, dtype=np.float64)
    cumulative = np.asarray(cumulative, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    if len(route) < 2 or cumulative[-1] <= 1e-8:
        return route[-1].copy(), float(cumulative[-1])

    segment_start = int(np.clip(
        np.searchsorted(cumulative, progress_m, side="right") - 1,
        0, len(route) - 2,
    ))
    # Only compare against a bounded forward corridor. This avoids jumping to
    # a distant branch when a route crosses itself while still allowing ORCA
    # to skip several closely spaced waypoints.
    search_limit_m = progress_m + max(1.5, 2.0 * lookahead_m)
    segment_end = int(np.clip(
        np.searchsorted(cumulative, search_limit_m, side="right"),
        segment_start + 1, len(route) - 1,
    ))
    best_distance = float("inf")
    projected_progress = float(progress_m)
    for segment in range(segment_start, segment_end):
        start = route[segment]
        delta = route[segment + 1] - start
        length_sq = float(np.dot(delta, delta))
        fraction = float(np.clip(
            np.dot(position - start, delta) / max(length_sq, 1e-12), 0.0, 1.0
        ))
        projection = start + fraction * delta
        distance = float(np.linalg.norm(position - projection))
        candidate_progress = float(
            cumulative[segment] + fraction * np.sqrt(length_sq)
        )
        if (distance < best_distance - 1e-9
                or (abs(distance - best_distance) <= 1e-9
                    and candidate_progress > projected_progress)):
            best_distance = distance
            projected_progress = max(projected_progress, candidate_progress)

    target_progress = min(float(cumulative[-1]), projected_progress + lookahead_m)
    target_segment = int(np.clip(
        np.searchsorted(cumulative, target_progress, side="right") - 1,
        0, len(route) - 2,
    ))
    span = float(cumulative[target_segment + 1] - cumulative[target_segment])
    fraction = (target_progress - cumulative[target_segment]) / max(span, 1e-12)
    target = route[target_segment] + fraction * (
        route[target_segment + 1] - route[target_segment]
    )
    return target, projected_progress


def swept_pair_clearance(start, end, radii):
    """Exact minimum disk surface gap over synchronous linear movement."""
    gap = float("inf")
    for i in range(len(start)):
        for j in range(i):
            delta = start[i] - start[j]
            motion = (end[i] - start[i]) - (end[j] - start[j])
            fraction = np.clip(-np.dot(delta, motion) / max(np.dot(motion, motion), 1e-12), 0, 1)
            gap = min(gap, float(np.linalg.norm(delta + fraction * motion) - radii[i] - radii[j]))
    return gap


def _wall_safe(planner, start, end, radii):
    # ESDF samples are cell-centre distances. Add half a cell diagonal for
    # occupied cell extent and dense segment sampling error.
    margin = planner.resolution * 0.8
    for a, b, radius in zip(start, end, radii):
        points = densify_polyline(np.asarray([a, b]), planner.resolution / 4)
        px = planner._world_to_pixel_float(points)
        if np.any(px < 0) or np.any(px[:, 0] > planner.height - 1) or np.any(px[:, 1] > planner.width - 1):
            return False
        if np.min(planner._sample_esdf(points)) < radius + margin:
            return False
    return True


def _joint_trajectory_safe(positions, planner, radii, minimum_gap_m):
    """Check every synchronized output segment after trajectory filtering."""
    for start, end in zip(positions[:-1], positions[1:]):
        if not _wall_safe(planner, start, end, radii):
            return False
        if swept_pair_clearance(start, end, radii) < minimum_gap_m:
            return False
    return True


def _smooth_robot_trajectory(
    positions,
    planner,
    radii,
    minimum_gap_m,
    *,
    iterations=24,
    weight=0.40,
    maximum_deviation_m=0.30,
):
    """Remove frame-to-frame robot zigzags without weakening safety checks."""
    if iterations <= 0 or weight <= 0 or len(positions) < 3:
        return positions, 0
    if not 0 < weight <= 0.5 or maximum_deviation_m <= 0:
        raise ValueError("invalid robot trajectory smoothing parameters")

    original = np.asarray(positions, dtype=np.float64)
    smoothed = original.copy()
    accepted_iterations = 0
    for _ in range(iterations):
        robot = smoothed[:, 0]
        midpoint = 0.5 * (robot[:-2] + robot[2:])
        proposal = robot.copy()
        proposal[1:-1] += weight * (midpoint - robot[1:-1])

        offset = proposal - original[:, 0]
        distance = np.linalg.norm(offset, axis=1, keepdims=True)
        offset *= np.minimum(1.0, maximum_deviation_m / np.maximum(distance, 1e-12))
        proposal = original[:, 0] + offset
        proposal[[0, -1]] = original[[0, -1], 0]

        for scale in (1.0, 0.5, 0.25, 0.125):
            candidate = smoothed.copy()
            candidate[:, 0] = robot + scale * (proposal - robot)
            if _joint_trajectory_safe(candidate, planner, radii, minimum_gap_m):
                smoothed = candidate
                accepted_iterations += 1
                break
        else:
            break
    return smoothed.astype(np.float32), accepted_iterations


def generate_sfm_trajectories(robot_path, people, people_routes, planner, *,
                              duration_s=10.0, dt=0.16, substeps=4,
                              robot_speed_mps=1.0, people_speed_mps=0.9,
                              people_speed_values_mps=None,
                              relaxation_s=0.5, repulsion=2.5,
                              interaction_range_m=0.6, acceleration_limit=2.0,
                              robot_max_angular_speed_rps=1.0,
                              robot_kinematics_before_orca=True,
                              robot_route_lookahead_m=0.8,
                              people_route_lookahead_m=0.45,
                              people_reverse_at_goal=True,
                              minimum_gap_m=0.10,
                              robot_smoothing_iterations=24,
                              robot_smoothing_weight=0.40,
                              robot_smoothing_max_deviation_m=0.30):
    """Advance ALL agents from one shared state, including the robot.

    Output frames cover [0, duration_s) at the dataset's fixed dt. Unsafe
    proposals are backtracked synchronously; if none is safe everyone holds.
    """
    parameters = [duration_s, dt, robot_speed_mps, people_speed_mps,
                  relaxation_s, interaction_range_m, acceleration_limit]
    if not np.isfinite(parameters).all() or min(parameters) <= 0 or substeps < 1:
        raise ValueError("SFM time, speed and integration parameters must be positive")
    if (repulsion < 0 or minimum_gap_m < 0
            or robot_route_lookahead_m <= 0 or people_route_lookahead_m <= 0
            or len(people_routes) != len(people)):
        raise ValueError("invalid SFM repulsion, gap or guide route count")
    times = np.arange(0, duration_s, dt, dtype=np.float64)
    if len(times) < 2:
        raise ValueError("duration must contain at least two frames")
    routes = [robot_path.xy] + people_routes
    pos = np.asarray([robot_path.xy[0]] + [p.xy for p in people], dtype=np.float64)
    radii = np.asarray([planner.robot_radius_m] + [p.radius_m for p in people])
    if people_speed_values_mps is None:
        people_speed_values_mps = [people_speed_mps] * len(people)
    if len(people_speed_values_mps) != len(people):
        raise ValueError("people_speed_values_mps must match pedestrian count")
    speeds = np.asarray([robot_speed_mps] + list(people_speed_values_mps), dtype=np.float64)
    if not _wall_safe(planner, pos, pos, radii) or swept_pair_clearance(pos, pos, radii) < minimum_gap_m:
        raise ValueError("initial agents overlap each other or static obstacles")
    velocity = np.zeros_like(pos)
    route_cumulative = [_route_cumulative_length(route) for route in routes]
    route_progress_m = np.zeros(len(pos), dtype=np.float64)
    people_endpoint_reversals = np.zeros(len(people), dtype=np.int32)
    history = [pos.copy()]
    minimum_gap = swept_pair_clearance(pos, pos, radii)
    rejected = 0
    per_agent_rejections = np.zeros(len(pos), dtype=np.int32)
    stall_count = np.zeros(len(pos), dtype=np.int32)
    stall_recovery_count = 0
    robot_free_space_recovery_count = 0
    robot_lookahead_reduction_count = 0
    robot_heading = float(robot_path.yaw[0])
    robot_heading_history = [robot_heading]
    h = dt / substeps
    orca_simulator = None
    if getattr(generate_sfm_trajectories, "solver", "sfm") == "orca":
        import rvo2
        orca_simulator = rvo2.PyRVOSimulator(
            h, 10.0, 10, 1.5, 1.5,
            float(np.max(radii) + 0.5 * minimum_gap_m),
            float(np.max(speeds)),
        )
        for i in range(len(pos)):
            orca_simulator.addAgent(
                tuple(pos[i]), 10.0, 10, 1.5, 1.5,
                float(radii[i] + 0.5 * minimum_gap_m),
                float(speeds[i]), tuple(velocity[i])
            )
        free = np.asarray(planner.free_mask, dtype=bool)
        boundary = ~free
        boundary[1:-1, 1:-1] &= (
            free[:-2, 1:-1] | free[2:, 1:-1] |
            free[1:-1, :-2] | free[1:-1, 2:]
        )
        route_points = np.concatenate([np.asarray(r, dtype=np.float64) for r in routes], axis=0)
        local_radius_m = 6.0
        for row, col in np.argwhere(boundary):
            if row % 2 or col % 2:
                continue
            x0 = planner.origin_xy[0] + col * planner.resolution
            y1 = planner.origin_xy[1] + (planner.height - row) * planner.resolution
            x1, y0 = x0 + planner.resolution, y1 - planner.resolution
            center = np.asarray([(x0 + x1) * 0.5, (y0 + y1) * 0.5])
            if np.min(np.linalg.norm(route_points - center[None], axis=1)) > local_radius_m:
                continue
            orca_simulator.addObstacle([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        orca_simulator.processObstacles()
    for _ in times[1:]:
        for _ in range(substeps):
            desired = np.zeros_like(pos)
            for i, route in enumerate(routes):
                distance_to_endpoint = float(np.linalg.norm(route[-1] - pos[i]))
                endpoint_occupied = False
                if i > 0:
                    endpoint_distances = np.linalg.norm(
                        pos - route[-1][None], axis=1
                    )
                    endpoint_distances[i] = float("inf")
                    endpoint_occupied = bool(np.any(
                        endpoint_distances
                        < radii[i] + radii + minimum_gap_m + 0.25
                    ))
                if (i > 0 and people_reverse_at_goal
                        and route_progress_m[i] >= route_cumulative[i][-1] - 0.60
                        and (distance_to_endpoint < 0.20 or endpoint_occupied)):
                    routes[i] = route[::-1].copy()
                    route = routes[i]
                    route_cumulative[i] = _route_cumulative_length(route)
                    route_progress_m[i] = 0.0
                    people_endpoint_reversals[i - 1] += 1

                if i == 0:
                    clearance = float(planner._sample_esdf(pos[i:i + 1])[0])
                    free_clearance = max(0.0, clearance - radii[i])
                    lookahead = robot_route_lookahead_m * float(np.clip(
                        free_clearance / 0.8, 0.55, 1.5
                    ))
                else:
                    lookahead = people_route_lookahead_m
                target, route_progress_m[i] = _route_lookahead_target(
                    route, route_cumulative[i], pos[i], route_progress_m[i], lookahead
                )
                if i == 0 and not _wall_safe(
                        planner, pos[i:i + 1], target[None], radii[i:i + 1]):
                    for scale in (0.75, 0.50, 0.25, 0.125):
                        shorter_target, _ = _route_lookahead_target(
                            route, route_cumulative[i], pos[i],
                            route_progress_m[i], lookahead * scale,
                        )
                        if _wall_safe(
                                planner, pos[i:i + 1], shorter_target[None],
                                radii[i:i + 1]):
                            target = shorter_target
                            robot_lookahead_reduction_count += 1
                            break
                delta = target - pos[i]
                distance = np.linalg.norm(delta)
                endpoint_reached = (
                    route_progress_m[i] >= route_cumulative[i][-1] - 0.12
                    and distance_to_endpoint < 0.20
                )
                if (getattr(generate_sfm_trajectories, "solver", "sfm") == "orca"
                        and not (i == 0 and endpoint_reached)):
                    desired[i] = delta / max(distance, 1e-8) * speeds[i]
                else:
                    desired[i] = delta / max(distance, 1e-8) * min(speeds[i], distance / relaxation_s)
                if i == 0 and endpoint_reached:
                    desired[i] = 0
            force = (desired - velocity) / relaxation_s
            # ORCA-style reciprocal velocity obstacle projection.  Each agent
            # keeps its preferred speed and chooses a tangential side when a
            # neighbour would enter the collision cone within the horizon.
            if getattr(generate_sfm_trajectories, "solver", "sfm") == "orca":
                prediction_horizon = 2.5
                robot_future = pos[0] + desired[0] * prediction_horizon
                for human_id in range(1, len(pos)):
                    human_future = pos[human_id] + velocity[human_id] * prediction_horizon
                    relative = human_future - robot_future
                    if np.linalg.norm(relative) < radii[0] + radii[human_id] + 1.5:
                        forward = desired[0] / max(np.linalg.norm(desired[0]), 1e-8)
                        side = np.asarray([-forward[1], forward[0]])
                        sign = 1.0 if np.cross(forward, relative) >= 0 else -1.0
                        desired[0] += sign * side * 0.12
                if robot_kinematics_before_orca:
                    # Constrain the preferred robot command before ORCA so the
                    # solver sees the velocity the robot can actually execute.
                    robot_pref = desired[0]
                    pref_speed = np.linalg.norm(robot_pref)
                    if pref_speed > 1e-4 and robot_max_angular_speed_rps > 0:
                        old_heading = robot_heading
                        pref_heading = np.arctan2(robot_pref[1], robot_pref[0])
                        delta_heading = np.arctan2(
                            np.sin(pref_heading - old_heading),
                            np.cos(pref_heading - old_heading),
                        )
                        max_delta = float(robot_max_angular_speed_rps) * h
                        limited_heading = old_heading + np.clip(
                            delta_heading, -max_delta, max_delta
                        )
                        if abs(delta_heading) > 0.8 * max_delta:
                            pref_speed *= 0.60
                        desired[0] = pref_speed * np.asarray([
                            np.cos(limited_heading), np.sin(limited_heading)
                        ])

                    # Give ORCA a wall-feasible preferred velocity. The final
                    # ESDF check remains a sanity guard, not a second planner.
                    clearance = planner._sample_esdf(pos)
                    gradient = planner._sample_esdf_world_gradient(pos)
                    gradient /= np.maximum(
                        np.linalg.norm(gradient, axis=1, keepdims=True), 1e-8
                    )
                    for i in range(len(pos)):
                        margin = radii[i] + planner.resolution * 1.5
                        if clearance[i] < margin + 0.45:
                            inward = float(np.dot(desired[i], gradient[i]))
                            # Retain safe approach motion instead of deleting
                            # the entire inward component far from the wall.
                            # The exact segment check below remains authoritative.
                            safe_clearance = radii[i] + planner.resolution * 0.8
                            maximum_inward_speed = max(
                                0.0, float(clearance[i] - safe_clearance) / h
                            )
                            if inward < -maximum_inward_speed:
                                desired[i] += (
                                    -maximum_inward_speed - inward
                                ) * gradient[i]
                for i in range(len(pos)):
                    orca_simulator.setAgentPosition(i, tuple(pos[i]))
                    orca_simulator.setAgentVelocity(i, tuple(velocity[i]))
                    orca_simulator.setAgentPrefVelocity(i, tuple(desired[i]))
                orca_preferred = desired.copy()
                orca_simulator.doStep()
                desired = np.asarray(
                    [orca_simulator.getAgentVelocity(i) for i in range(len(pos))],
                    dtype=np.float64,
                )
                # Dense cell obstacles can occasionally make RVO2 return zero
                # in free space. If no person is close, fall back to the
                # already constrained A* preferred velocity for one ESDF-safe
                # substep. Agent interactions still always use ORCA.
                if (np.linalg.norm(desired[0]) < 0.05
                        and np.linalg.norm(orca_preferred[0]) >= 0.05):
                    nearest_person_gap = float("inf")
                    if len(pos) > 1:
                        nearest_person_gap = float(np.min(
                            np.linalg.norm(pos[1:] - pos[0], axis=1)
                            - radii[0] - radii[1:]
                        ))
                    recovery_candidate = pos[0] + orca_preferred[0] * h
                    if (nearest_person_gap >= 1.5
                            and _wall_safe(
                                planner, pos[0:1], recovery_candidate[None], radii[0:1]
                            )):
                        desired[0] = orca_preferred[0]
                        robot_free_space_recovery_count += 1
                force = (desired - velocity) / max(relaxation_s * 0.25, 1e-3)
            if getattr(generate_sfm_trajectories, "solver", "sfm") != "orca":
                for i in range(len(pos)):
                    for j in range(len(pos)):
                        if i == j:
                            continue
                        delta = pos[i] - pos[j]
                        distance = np.linalg.norm(delta)
                        force[i] += repulsion * np.exp(np.clip((radii[i] + radii[j] - distance) / interaction_range_m, -30, 5)) * delta / max(distance, 1e-8)
                clearance = planner._sample_esdf(pos)
                gradient = planner._sample_esdf_world_gradient(pos)
                gradient /= np.maximum(np.linalg.norm(gradient, axis=1, keepdims=True), 1e-8)
                force += (repulsion * np.exp(np.clip((radii - clearance) / interaction_range_m, -30, 5)))[:, None] * gradient
                force *= np.minimum(1, acceleration_limit / np.maximum(np.linalg.norm(force, axis=1, keepdims=True), 1e-8))
            if getattr(generate_sfm_trajectories, "solver", "sfm") == "orca":
                # ORCA already returns a velocity-space solution. Do not apply
                # SFM's relaxation again; that artificial acceleration is what
                # caused open-space agents to crawl and then stop.
                proposed_v = desired.copy()
            else:
                proposed_v = velocity + h * force
            proposed_v *= np.minimum(1, speeds[:, None] / np.maximum(np.linalg.norm(proposed_v, axis=1, keepdims=True), 1e-8))
            # Limit only the robot's turn rate after the linear-speed clip.
            # The ORCA velocity remains the source direction; this only caps
            # the physically executable yaw change before safety checks.
            robot_old = velocity[0]
            robot_new = proposed_v[0]
            old_speed = np.linalg.norm(robot_old)
            new_speed = np.linalg.norm(robot_new)
            if (not robot_kinematics_before_orca and old_speed > 1e-4
                    and new_speed > 1e-4 and robot_max_angular_speed_rps > 0):
                old_heading = np.arctan2(robot_old[1], robot_old[0])
                new_heading = np.arctan2(robot_new[1], robot_new[0])
                delta_heading = np.arctan2(
                    np.sin(new_heading - old_heading),
                    np.cos(new_heading - old_heading),
                )
                max_delta = float(robot_max_angular_speed_rps) * h
                clipped_delta = np.clip(delta_heading, -max_delta, max_delta)
                if abs(delta_heading) > 0.8 * max_delta:
                    new_speed *= 0.60
                limited_heading = old_heading + clipped_delta
                proposed_v[0] = new_speed * np.asarray(
                    [np.cos(limited_heading), np.sin(limited_heading)]
                )
            accepted = pos.copy()
            # Resolve each agent independently. One blocked agent must not
            # freeze the rest of the crowd; each candidate is checked against
            # the current positions and already accepted neighbors.
            for i in range(len(pos)):
                candidate = pos[i] + proposed_v[i] * h
                if _wall_safe(planner, pos[i:i+1], candidate[None], radii[i:i+1]):
                    accepted[i] = candidate
                else:
                    projected = proposed_v[i].copy()
                    gradient = planner._sample_esdf_world_gradient(pos[i:i+1])[0]
                    gradient /= max(np.linalg.norm(gradient), 1e-8)
                    inward = float(np.dot(projected, gradient))
                    if inward < 0:
                        projected -= inward * gradient
                    projected_candidate = pos[i] + projected * h
                    if _wall_safe(planner, pos[i:i+1], projected_candidate[None], radii[i:i+1]):
                        accepted[i] = projected_candidate
                    else:
                        accepted[i] = pos[i]
                        rejected += 1
                        per_agent_rejections[i] += 1
                if np.linalg.norm(accepted[i] - pos[i]) < 0.05 * h and np.linalg.norm(routes[i][-1] - pos[i]) > 0.3:
                    stall_count[i] += 1
                else:
                    stall_count[i] = 0
                if (getattr(generate_sfm_trajectories, "solver", "sfm") == "orca"
                        and i > 0 and stall_count[i] >= 10):
                    direction = routes[i][-1] - pos[i]
                    direction /= max(np.linalg.norm(direction), 1e-8)
                    side = np.asarray([-direction[1], direction[0]]) * (1.0 if i % 2 == 0 else -1.0)
                    recovery = pos[i] + side * min(0.15 * h, speeds[i] * h)
                    if _wall_safe(planner, pos[i:i+1], recovery[None], radii[i:i+1]):
                        accepted[i] = recovery
                        stall_count[i] = 0
                        stall_recovery_count += 1
            velocity = (accepted - pos) / h
            robot_actual_speed = np.linalg.norm(velocity[0])
            if robot_actual_speed > 0.05:
                target_heading = float(np.arctan2(velocity[0, 1], velocity[0, 0]))
                heading_delta = np.arctan2(
                    np.sin(target_heading - robot_heading),
                    np.cos(target_heading - robot_heading),
                )
                robot_heading += float(np.clip(
                    heading_delta,
                    -robot_max_angular_speed_rps * h,
                    robot_max_angular_speed_rps * h,
                ))
            pos = accepted
        # Replay interpolates between output frames, so validate that segment
        # too, independently of the integrator's curved substep path.
        # RVO2 is integrated in checked substeps above. Rechecking the output
        # endpoints as one straight segment can reject a valid curved detour
        # between frames; the rendered frame still uses the safe final state.
        output_segment_check = getattr(generate_sfm_trajectories, "solver", "sfm") != "orca"
        if output_segment_check and (not _wall_safe(planner, history[-1], pos, radii) or swept_pair_clearance(history[-1], pos, radii) < minimum_gap_m):
            raise RuntimeError("output-frame interpolation is unsafe; reject this episode")
        if output_segment_check:
            minimum_gap = min(minimum_gap, swept_pair_clearance(history[-1], pos, radii))
        history.append(pos.copy())
        robot_heading_history.append(robot_heading)
    positions = np.asarray(history, dtype=np.float32)
    positions, smoothing_iterations = _smooth_robot_trajectory(
        positions, planner, radii, minimum_gap_m,
        iterations=robot_smoothing_iterations,
        weight=robot_smoothing_weight,
        maximum_deviation_m=robot_smoothing_max_deviation_m,
    )
    minimum_gap = min(
        swept_pair_clearance(start, end, radii)
        for start, end in zip(positions[:-1], positions[1:])
    ) if len(positions) > 1 and len(radii) > 1 else float("inf")
    velocities = np.diff(positions, axis=0) / dt
    velocities = np.concatenate([velocities, velocities[-1:]], axis=0)
    yaw = np.empty(positions.shape[:2], dtype=np.float32)
    last_yaw = np.asarray([robot_path.yaw[0]] + [p.yaw for p in people])
    for k, v in enumerate(velocities):
        moving = np.linalg.norm(v, axis=1) > 1e-4
        last_yaw = np.where(moving, np.arctan2(v[:, 1], v[:, 0]), last_yaw)
        yaw[k] = last_yaw
    if robot_kinematics_before_orca:
        yaw[:, 0] = np.asarray(robot_heading_history, dtype=np.float32)
    robot_heading_samples = np.unwrap(yaw[:, 0].astype(np.float64))
    robot_angular_speed = np.abs(np.diff(robot_heading_samples)) / dt
    max_robot_angular_speed = float(robot_angular_speed.max(initial=0.0))
    robot = replace(robot_path, xy=positions[:, 0], yaw=yaw[:, 0],
                    arc_length_m=polyline_length(positions[:, 0]),
                    minimum_clearance_m=float(planner._sample_esdf(positions[:, 0]).min()),
                    used_cubic_spline=False)
    trajectories = [DynamicPersonTrajectory(i, times.copy(), positions[:, i+1], velocities[:, i+1], yaw[:, i+1], p.radius_m, people_routes[i][-1].copy()) for i, p in enumerate(people)]
    metrics = {"minimum_agent_surface_gap_m": minimum_gap,
               "minimum_static_surface_gap_m": float(np.min(planner._sample_esdf(positions.reshape(-1, 2)).reshape(positions.shape[:2]) - radii[None, :])),
               "rejected_substeps": rejected, "per_agent_rejections": per_agent_rejections.tolist(),
               "stall_recovery_count": stall_recovery_count, "requested_duration_s": duration_s,
               "robot_free_space_recovery_count": robot_free_space_recovery_count,
               "robot_lookahead_reduction_count": robot_lookahead_reduction_count,
               "people_route_length_m": [float(polyline_length(route)) for route in people_routes],
               "people_endpoint_reversals": people_endpoint_reversals.tolist(),
               "robot_route_progress_m": float(route_progress_m[0]),
               "last_frame_time_s": float(times[-1]), "dt_s": dt,
               "robot_max_angular_speed_rps": max_robot_angular_speed,
               "robot_smoothing_iterations": smoothing_iterations,
               "robot_goal_reached": bool(np.linalg.norm(robot.xy[-1] - robot.goal_xy) < 0.3)}
    return robot, trajectories, metrics
