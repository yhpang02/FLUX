"""Registry for independently trained FLUX preference teachers."""

from __future__ import annotations

from types import ModuleType

from CrowdSim.fluxpref import labeling as proximity
from CrowdSim.fluxpref import rear_passing_labeling as rear_passing


_BY_TYPE: dict[str, ModuleType] = {
    "proximity": proximity,
    "rear_passing": rear_passing,
}
_BY_SCHEMA = {
    module.TEACHER_SCHEMA: module for module in _BY_TYPE.values()
}


def preference_type(label_config: dict) -> str:
    return str(label_config.get("type", "proximity"))


def get_preference_labeler(label_config: dict) -> ModuleType:
    kind = preference_type(label_config)
    try:
        return _BY_TYPE[kind]
    except KeyError as error:
        raise ValueError(
            f"Unknown label.type {kind!r}; expected one of {sorted(_BY_TYPE)}"
        ) from error


def get_preference_labeler_for_schema(schema: str) -> ModuleType:
    try:
        return _BY_SCHEMA[schema]
    except KeyError as error:
        raise ValueError(f"Unsupported teacher_schema: {schema!r}") from error


__all__ = [
    "get_preference_labeler",
    "get_preference_labeler_for_schema",
    "preference_type",
]
