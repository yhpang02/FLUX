from types import SimpleNamespace

import numpy as np
import pytest

from CrowdSim.flux.runtime.topdown_video import (
    TopDownRgbVideoRecorder,
    camera_look_at_pose,
)


class _FakeWriter:
    def __init__(self):
        self.frames = []
        self.closed = False

    def append_data(self, frame):
        self.frames.append(frame.copy())

    def close(self):
        self.closed = True


def _camera():
    rgb = np.zeros((1, 720, 1280, 4), dtype=np.uint8)
    rgb[..., 0] = 17
    return SimpleNamespace(data=SimpleNamespace(output={"rgb": rgb}))


def test_topdown_video_streams_rgb_only_at_requested_rate(tmp_path):
    writer = _FakeWriter()
    render_calls = []
    recorder = TopDownRgbVideoRecorder(
        _camera(), tmp_path / "topdown.mp4",
        fps=20.0, simulation_hz=25.0,
        writer_factory=lambda *_args, **_kwargs: writer,
    )

    for step in range(5):
        recorder.capture_if_due(step, lambda: render_calls.append(step))

    assert recorder.close() == 4
    assert writer.closed
    assert render_calls == [0, 2, 3, 4]
    assert all(frame.shape == (720, 1280, 3) for frame in writer.frames)
    assert all(frame.dtype == np.uint8 for frame in writer.frames)
    assert int(writer.frames[0][0, 0, 0]) == 17


def test_topdown_video_rejects_fps_above_simulation_rate(tmp_path):
    with pytest.raises(ValueError, match="cannot exceed"):
        TopDownRgbVideoRecorder(
            _camera(), tmp_path / "topdown.mp4",
            fps=30.0, simulation_hz=25.0,
        )


def test_follow_camera_pose_looks_at_target():
    from scipy.spatial.transform import Rotation

    target = np.asarray([2.0, -1.0, 1.0])
    position, wxyz = camera_look_at_pose(target, np.asarray([3.0, -4.0, 2.5]))
    xyzw = np.asarray([wxyz[1], wxyz[2], wxyz[3], wxyz[0]])
    rotation = Rotation.from_quat(xyzw).as_matrix()
    camera_forward = -rotation[:, 2]
    expected = target - position
    expected /= np.linalg.norm(expected)

    np.testing.assert_allclose(position, [5.0, -5.0, 3.5], atol=1.0e-6)
    np.testing.assert_allclose(camera_forward, expected, atol=1.0e-6)


def test_follow_camera_pose_rejects_zero_offset():
    with pytest.raises(ValueError, match="non-zero"):
        camera_look_at_pose(np.zeros(3), np.zeros(3))
