"""Run with python -m unittest CrowdSim.tests.test_offline_dynamic_people."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

from CrowdSim.utils.map_metadata import OccupancyMapMetadata
from CrowdSim.navdp.offline_static_people import StaticPerson
from CrowdSim.navdp.offline_path_planner import ExpertPath, OfflineExpertPathPlanner
from CrowdSim.navdp.offline_dynamic_people import (
    DynamicPersonTrajectory, _route_cumulative_length,
    _route_lookahead_target, generate_sfm_trajectories,
    swept_pair_clearance, validate_people_trajectories,
)


class DynamicPeopleTests(unittest.TestCase):
    def test_route_lookahead_skips_passed_waypoints_without_regression(self):
        route = np.column_stack([
            np.linspace(0.0, 4.0, 41), np.zeros(41)
        ])
        cumulative = _route_cumulative_length(route)
        target, progress = _route_lookahead_target(
            route, cumulative, np.array([1.06, 0.7]), 0.0, 0.8
        )
        self.assertAlmostEqual(progress, 1.06, places=2)
        self.assertAlmostEqual(target[0], 1.86, places=2)
        self.assertAlmostEqual(target[1], 0.0, places=6)

        _, later_progress = _route_lookahead_target(
            route, cumulative, np.array([0.4, 0.1]), progress, 0.8
        )
        self.assertGreaterEqual(later_progress, progress)

    def test_packaging_and_render_order(self):
        from CrowdSim.navdp.offline_dataset import rendered_path_episode
        from CrowdSim.navdp.offline_environment import OfflineCameraEnvironment, CameraRenderConfig
        xy = np.array([[1., 1.], [1.1, 1.]], dtype=np.float32)
        path = ExpertPath(0, xy[0], xy[-1], xy, np.zeros(2, dtype=np.float32), .1, 1., False)
        person = DynamicPersonTrajectory(7, np.array([0., .16]), xy + 2,
                                         np.array([[.625, 0.]] * 2), np.zeros(2), .35, xy[-1] + 2)
        episode = rendered_path_episode(path, np.zeros((2, 3, 224, 224), dtype=np.uint8),
                                        np.zeros((2, 224, 224)), camera_height_m=.6,
                                        camera_pitch_degrees=0., horizontal_fov_degrees=69.,
                                        people_trajectories=[person])
        self.assertEqual(tuple(episode["people_xy"].shape), (2, 1, 2))
        self.assertEqual(episode["people_id"].tolist(), [7])
        np.testing.assert_array_equal(episode["people_velocity_xy"][:, 0], person.velocity_xy)
        self.assertEqual(tuple(episode["people_relative_xy_robot"].shape), (2, 1, 2))
        np.testing.assert_allclose(episode["people_relative_xy_robot"][0, 0].numpy(), [2.0, 2.0])
        env = object.__new__(OfflineCameraEnvironment)
        env._app = object()
        env.config = CameraRenderConfig()
        events = []
        env.set_dynamic_people = lambda crowd, frame: events.append(("people", frame))
        env._set_camera_pose = lambda *args: events.append(("camera", args[0]))
        env._render = lambda: (events.append(("render", 0)) or (np.zeros((224, 224, 3), dtype=np.uint8), np.ones((224, 224), dtype=np.float32)))
        rgb, depth = env.render_path(path, camera_height_m=.6, camera_pitch_degrees=0., people_trajectories=[person])
        self.assertEqual([e[0] for e in events], ["people", "camera", "render"] * 2)
        self.assertEqual(len(rgb), 2)
        with self.assertRaises(ValueError):
            env.render_path(path, camera_height_m=.6, camera_pitch_degrees=0., people_trajectories=[person, person])

    def test_swept_crossing(self):
        start = np.array([[-1., 0.], [1., 0.]])
        self.assertLess(swept_pair_clearance(start, -start, [0.3, 0.3]), 0)

    def test_joint_rollout_and_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "occupancy.png"
            grid = np.full((200, 200), 255, dtype=np.uint8)
            grid[[0, -1], :] = 0
            grid[:, [0, -1]] = 0
            Image.fromarray(grid).save(path)
            planner = OfflineExpertPathPlanner(OccupancyMapMetadata(
                image_path=path, metadata_path=None, resolution=0.05,
                origin_xy=(0., 0.), free_threshold=200), seed=1, robot_radius_m=0.35)
            route = np.column_stack([np.linspace(2, 8, 61), np.full(61, 5.)]).astype(np.float32)
            robot = ExpertPath(0, route[0], route[-1], route, np.zeros(61), 6., 2., False)
            people = [StaticPerson(np.array([5., 2.]), np.pi/2, 0.35)]
            person_route = np.column_stack([np.full(61, 5.), np.linspace(2, 8, 61)])
            joint, crowd, metrics = generate_sfm_trajectories(robot, people, [person_route], planner)
            self.assertEqual(crowd[0].xy.shape, (63, 2))
            self.assertAlmostEqual(crowd[0].time_s[-1], 9.92)
            np.testing.assert_allclose(crowd[0].velocity_xy[:-1], np.diff(crowd[0].xy, axis=0)/0.16)
            self.assertGreaterEqual(metrics["minimum_agent_surface_gap_m"], 0.1)
            self.assertGreater(np.linalg.norm(joint.xy[-1] - joint.xy[0]), 1.)
            self.assertGreater(np.linalg.norm(crowd[0].xy[-1] - crowd[0].xy[0]), 1.)
            solo, _, _ = generate_sfm_trajectories(robot, [], [], planner)
            self.assertGreater(np.max(np.linalg.norm(solo.xy - joint.xy, axis=1)), 0.05)
            again, _, _ = generate_sfm_trajectories(robot, people, [person_route], planner)
            np.testing.assert_array_equal(joint.xy, again.xy)
            with self.assertRaises(ValueError):
                validate_people_trajectories(crowd, 64)
            with self.assertRaises(ValueError):
                generate_sfm_trajectories(robot, [StaticPerson(route[0], 0., .35)], [person_route], planner)


if __name__ == "__main__":
    unittest.main()
