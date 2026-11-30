"""Render fixed open-loop samples from a categorical K=16 FLUX checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from CrowdSim.flux.models.categorical_mode_conditioning import (
    FluxModeDataset, create_mode_conditioned_policy, generate_all_modes,
    load_mode_checkpoint, mode_prior_logits,
)
from CrowdSim.flux.models.trajectory_modes_k16 import MODE_COUNT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--flux-root", default="FLUX")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = Path(args.output_dir).expanduser().resolve(); pages = output / "pages"; pages.mkdir(parents=True, exist_ok=True)
    dataset = FluxModeDataset(args.dataset)
    model = create_mode_conditioned_policy(args.flux_root, device="cuda:0", integration_steps=5).cuda()
    load_mode_checkpoint(model, args.checkpoint); model.eval()
    rng = np.random.default_rng(args.seed)
    indices = rng.choice(len(dataset), min(args.count, len(dataset)), replace=False)
    manifest = []
    for page_id, index in enumerate(indices.tolist()):
        item = dataset[index]
        batch = {key: value.unsqueeze(0) for key, value in item.items() if isinstance(value, torch.Tensor)}
        with torch.no_grad():
            logits, _ = mode_prior_logits(model, batch, 5.0)
            prior = logits.softmax(-1)[0].cpu().numpy()
            generated = generate_all_modes(model, batch, 5.0, candidates_per_mode=1)[0, :, 0].cpu().numpy()
        target = np.cumsum(item["camera_local_actions"].numpy() / 4.0, axis=0)
        figure, axes = plt.subplots(4, 4, figsize=(16, 16), constrained_layout=True)
        limit = max(1.0, float(np.abs(np.concatenate((generated[..., :2].reshape(-1, 2), target[:, :2]))).max()))
        true_mode = int(item["trajectory_mode_id"])
        for mode, axis in enumerate(axes.flat):
            axis.plot(target[:, 0], target[:, 1], "k--", linewidth=2, label="GT")
            axis.plot(generated[mode, :, 0], generated[mode, :, 1], linewidth=2, label=f"M{mode:02d}")
            axis.scatter([0], [0], marker="x", color="red")
            axis.set(title=f"M{mode:02d} p={prior[mode]:.3f}" + (" GT" if mode == true_mode else ""), xlim=(-.25, limit), ylim=(-limit, limit), xlabel="forward", ylabel="left")
            axis.set_aspect("equal"); axis.grid(alpha=.2)
        figure.suptitle(f"sample={index} true=M{true_mode:02d} prior=M{prior.argmax():02d}")
        name = f"sample_{page_id:04d}.png"; figure.savefig(pages / name, dpi=130); plt.close(figure)
        manifest.append({"index": index, "true_mode": true_mode, "predicted_mode": int(prior.argmax()), "prior": prior.tolist(), "page": f"pages/{name}"})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    names = json.dumps([item["page"] for item in manifest])
    (output / "index.html").write_text(f"<!doctype html><meta charset='utf-8'><style>body{{background:#111;color:#eee;text-align:center;font-family:sans-serif}}img{{max-width:96vw;max-height:90vh}}</style><img id='v'><div><button onclick='m(-1)'>Prev</button><span id='c'></span><button onclick='m(1)'>Next</button></div><script>const a={names};let i=0;function s(){{v.src=a[i];c.textContent=`${{i+1}}/${{a.length}}`;}}function m(d){{i=Math.max(0,Math.min(a.length-1,i+d));s();}}s();</script>", encoding="utf-8")
    print(f"rendered {len(manifest)} K=16 open-loop samples -> {output / 'index.html'}")


if __name__ == "__main__":
    main()
