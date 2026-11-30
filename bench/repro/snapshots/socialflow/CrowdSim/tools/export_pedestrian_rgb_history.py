"""Export the exact RGB history tensors for fixed pedestrian diagnostic samples."""

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from CrowdSim.navdp.pedestrian_dataset import PedestrianDataset


def export(dataset_path, diagnostics_path, stream, dataset=None):
    torch.set_num_threads(2)
    if dataset is None:
        dataset = PedestrianDataset(dataset_path)
    diagnostics = json.loads(Path(diagnostics_path).read_text())
    metadata = dataset.metadata
    hz = float(metadata["source_hz"])
    stride = dataset.rgb_history_stride
    samples = []
    with tarfile.open(fileobj=stream, mode="w|gz") as archive:

        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))

        for row in diagnostics["samples"]:
            index = row["sample_id"]
            episode, frame = dataset.sample_index[index].tolist()
            if (episode, frame) != (row["episode"], row["frame"]):
                raise ValueError("Diagnostic sample and dataset index disagree")
            # Use the same assembly function as training, including padding.
            history = dataset._rgb_history(dataset.episodes[episode], frame)
            frames = []
            for slot, tensor in enumerate(history):
                requested = frame - (len(history) - 1 - slot) * stride
                padded = requested < 0
                source = (
                    max(0, requested)
                    if dataset.rgb_history_padding == "repeat_first"
                    else (None if padded else requested)
                )
                name = f"sample_{index}/frame_{slot:02d}.png"
                buffer = io.BytesIO()
                Image.fromarray(tensor.permute(1, 2, 0).numpy()).save(
                    buffer, format="PNG"
                )
                add(name, buffer.getvalue())
                frames.append(
                    {
                        "file": name,
                        "slot": slot,
                        "requested_frame": requested,
                        "source_frame": source,
                        "requested_offset_s": (requested - frame) / hz,
                        "actual_offset_s": None
                        if source is None
                        else (source - frame) / hz,
                        "padding": dataset.rgb_history_padding if padded else None,
                        "current": slot == len(history) - 1,
                    }
                )
            samples.append(
                {
                    "sample_id": index,
                    "episode": episode,
                    "frame": frame,
                    "frames": frames,
                }
            )
        manifest = {
            "dataset": str(dataset_path),
            "source_hz": hz,
            "history_stride": stride,
            "history_interval_s": stride / hz,
            "color": "RGB uint8, no channel swap",
            "samples": samples,
        }
        add("manifest.json", json.dumps(manifest, indent=2).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--diagnostics", required=True)
    args = parser.parse_args()
    export(args.dataset, args.diagnostics, sys.stdout.buffer)
