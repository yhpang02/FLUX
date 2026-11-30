import numpy as np
from PIL import Image

from CrowdSim.flux.runtime.core import _compose_flux_gif_frame


def test_flux_gif_contains_only_equal_height_map_and_first_person_view():
    map_frame = Image.new("RGB", (300, 600), (10, 20, 30))
    first_person = Image.new("RGB", (640, 480), (40, 50, 60))

    combined = _compose_flux_gif_frame(
        map_frame,
        [first_person],
        [(np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1))],
        0,
        panel_width=480,
        window_frames=80,
        max_linear=1.0,
        max_angular=0.5,
    )

    # First-person is 4:3 at 480x360. The portrait map is resized to 180x360;
    # a six-pixel separator is the only content between the two panels.
    assert combined.size == (666, 360)
    assert combined.getpixel((20, 20)) == (10, 20, 30)
    assert combined.getpixel((182, 20)) == (0, 0, 0)
    assert combined.getpixel((200, 20)) == (40, 50, 60)
