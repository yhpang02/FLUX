"""Create an isolated dc5a4b4 evaluator overlay; never patch an active checkout."""

import argparse, pathlib

p = argparse.ArgumentParser()
p.add_argument("--source", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()
s = pathlib.Path(a.source).read_text()
assert "bench_people_clock" not in s
for old, new in [
    (
        "simulation_app = app_launcher.app",
        "simulation_app = app_launcher.app\nimport bench_people_clock\nbench_people_clock.install()",
    ),
    (
        "\n\ndef refresh_camera_after_reset",
        "\n    bench_people_clock.release(episode_file)\n\ndef refresh_camera_after_reset",
    ),
    (
        "                        new_episode_path =",
        "                        bench_people_clock.hold()\n                        new_episode_path =",
    ),
]:
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)
pathlib.Path(a.output).write_text(s)
