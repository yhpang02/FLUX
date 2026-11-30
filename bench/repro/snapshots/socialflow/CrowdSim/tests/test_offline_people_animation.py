"""Walking phase, transition, clip validation, and recorded animation tests."""
import tempfile
from pathlib import Path
import unittest
import numpy as np

from CrowdSim.navdp.offline_dynamic_people import DynamicPersonTrajectory
from CrowdSim.navdp.offline_people_animation import WalkingClip, animate_people, load_walking_clip, standing_pose


class WalkingTests(unittest.TestCase):
    def clip(self):
        poses = np.tile(standing_pose(), (30, 1))
        poses[:, 0] = .4 * np.sin(np.arange(30) * 2*np.pi/30)
        return WalkingClip(poses, 30., 1., "fixture", "fixture", 0, 30)

    def person(self, speed=1.):
        time = np.arange(40) * .16
        xy = np.column_stack([time * speed, np.zeros(40)]).astype(np.float32)
        return DynamicPersonTrajectory(0, time, xy, np.tile([speed, 0], (40, 1)), np.zeros(40), .35, xy[-1])

    def test_distance_phase_and_standing(self):
        clip = self.clip()
        one = animate_people([self.person()], clip)
        slow = animate_people([self.person(.5)], clip)
        initial = float(one["people_gait_phase"][0, 0])
        np.testing.assert_allclose(one["people_gait_phase"][:, 0], (initial + self.person().time_s) % 1, atol=1e-6)
        np.testing.assert_allclose(slow["people_gait_phase"][:, 0], (initial + self.person().time_s*.5) % 1, atol=1e-6)
        still = animate_people([self.person(0)], clip)
        np.testing.assert_allclose(still["people_body_pose"], np.broadcast_to(standing_pose(), (40, 1, 69)), atol=1e-6)
        np.testing.assert_array_equal(one["people_body_pose"], animate_people([self.person()], clip)["people_body_pose"])
        np.testing.assert_allclose(clip.sample(np.array([1-1e-6])), clip.sample(np.array([1e-6])), atol=1e-4)

    def test_stop_transition(self):
        person = self.person()
        person.xy[10:] = person.xy[10]
        result = animate_people([person], self.clip())
        self.assertGreater(result["people_walk_weight"][10, 0], result["people_walk_weight"][-1, 0])
        np.testing.assert_allclose(result["people_body_pose"][-1, 0], standing_pose(), atol=1e-5)
        np.testing.assert_allclose(result["people_gait_phase"][10:], np.broadcast_to(result["people_gait_phase"][10], (30, 1)))

    def test_clip_adapter_rejects_idle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "walk.npz"
            body = np.zeros((120, 63))
            body[:, 0] = .5*np.sin(np.arange(120)*2*np.pi/30)
            trans = np.column_stack([np.arange(120)/30, np.zeros(120), np.zeros(120)])
            np.savez(path, pose_body=body, trans=trans, mocap_frame_rate=30., surface_model_type="smplx")
            clip = load_walking_clip(path)
            self.assertEqual(clip.body_pose.shape[1], 69)
            np.testing.assert_array_equal(clip.body_pose[:, 63:], 0.)
            self.assertAlmostEqual(clip.reference_speed_mps, 1.)
            np.savez(path, pose_body=body, trans=np.zeros_like(trans), mocap_frame_rate=30., surface_model_type="smplx")
            with self.assertRaises(ValueError):
                load_walking_clip(path)

    def test_episode_saves_animation(self):
        from CrowdSim.navdp.offline_dataset import rendered_path_episode
        from CrowdSim.navdp.offline_path_planner import ExpertPath
        person = self.person()
        animation = animate_people([person], self.clip())
        animation["people_root_z"] = np.ones((40, 1), dtype=np.float32)
        path = ExpertPath(0, person.xy[0], person.xy[-1], person.xy, person.yaw, 6., 1., False)
        episode = rendered_path_episode(path, np.zeros((40, 3, 224, 224), dtype=np.uint8), np.zeros((40, 224, 224)),
                                        camera_height_m=.6, camera_pitch_degrees=0., horizontal_fov_degrees=69.,
                                        people_trajectories=[person], people_animation=animation)
        np.testing.assert_array_equal(episode["people_body_pose"], animation["people_body_pose"])
        self.assertEqual(episode["people_pose_animation"], "amass_walking")


if __name__ == "__main__":
    unittest.main()
