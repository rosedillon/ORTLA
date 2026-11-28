"""Fitted models that ship with ORTLA, usable by name in a config.

* ``m3``: the slot share by departure half-hour timing
  and theta 0.06 per in-train minute;
* ``neural``: ``m3`` with a learned term (:mod:`ortla.slot_net`);
* ``national``: the direction split fitted on every counted operator
  (the national base-year fit).

``POOLED_TEMPORAL_FACTORS`` is the gravity model's day/period profile for
matrix sets with no ``{operator}_temporal_factors.csv`` of their own (the
London and national mean and flow sets): the mean of the nine counted
operators' factors by journey type, day and period, renormalised so each
journey type sums to one.
"""

from __future__ import annotations

import pathlib

HERE = pathlib.Path(__file__).parent
BUILTIN = {
    "m3": HERE / "slot_share_m3.json",
    "neural": HERE / "slot_share_neural.json",
    "national": HERE / "direction_split_national.json",
}
POOLED_TEMPORAL_FACTORS = HERE / "pooled_temporal_factors.csv"


def resolve(path: pathlib.Path | str) -> pathlib.Path:
    """Return a model file's path, or a built-in's packaged file."""
    name = str(path)
    if name in BUILTIN and not pathlib.Path(name).exists():
        return BUILTIN[name]
    return pathlib.Path(path)
