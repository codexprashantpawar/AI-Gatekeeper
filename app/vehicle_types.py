"""Resolve model-specific vehicle labels using the active detection profile."""

from app.config import default_profile


def _key(label):
    return "".join(c for c in (label or "").casefold() if c.isalnum())


def vehicle_labels(detector=None):
    defaults = default_profile()["detector"]["vehicle_aliases"]
    labels = {}
    for group in (defaults, (detector or {}).get("vehicle_aliases", {})):
        for kind, aliases in group.items():
            labels.update({_key(name): kind for name in (kind, *aliases)})
    return labels


def vehicle_type(label, labels=None):
    return (vehicle_labels() if labels is None else labels).get(_key(label))
