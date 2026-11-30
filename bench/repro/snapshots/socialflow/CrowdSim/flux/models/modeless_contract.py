"""Fail early if a categorical policy or labeled batch enters modeless training."""

FORBIDDEN = (
    "mode_embedding",
    "length_embedding",
    "direction_embedding",
    "observation_mode_classifier",
    "trajectory_mode_projection",
    "mode_projection",
    "mode_prototypes",
    "anchors",
    "anchor",
    "cluster_centers",
)


def verify_modeless(model, batch=None):
    bad = [name for name in FORBIDDEN if hasattr(model, name)]
    bad.extend(
        name for name, _ in model.named_parameters() if name.split(".")[0] in FORBIDDEN
    )
    if batch is not None:
        bad.extend(
            key
            for key in (
                "trajectory_mode_id",
                "trajectory_direction_id",
                "trajectory_length_id",
                "mode_id",
                "anchor",
                "anchors",
            )
            if key in batch
        )
    if bad:
        raise ValueError(f"Non-modeless inputs/modules detected: {bad}")
    return {
        "modeless": True,
        "geometric_anchors": False,
        "mode_classifier": False,
        "mode_labels_required": False,
        "conditioning": "time + goal x3 + RGB-D x128 + raw pedestrian x4",
    }
