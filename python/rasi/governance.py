"""Visible feedback and site aggregation primitives for Supplementary Notes 15 and 20."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class VisibleScore:
    factual: float
    visible_contrast: float | None = None

    def feedback(self, condition: str) -> dict[str, float]:
        if condition not in ("F", "C"):
            raise ValueError("Expected factual (F) or contrast-gated (C) feedback")
        scores = {"factual": self.factual}
        if condition == "C":
            if self.visible_contrast is None:
                raise ValueError("Condition C requires a visible-pair score")
            scores["visible_contrast"] = self.visible_contrast
        if any(not math.isfinite(v) or v < 0 for v in scores.values()):
            raise ValueError("Errors must be finite and nonnegative")
        return scores


def accept_edit(before: VisibleScore, after: VisibleScore, condition: str) -> bool:
    """E14 edit comparison only. The reserved release audit remains separate."""
    old = before.feedback(condition)
    return all(value <= old[key] for key, value in after.feedback(condition).items())


def federated_average(sites: Sequence[Mapping[str, np.ndarray]],
                      counts: Sequence[int]) -> dict[str, np.ndarray]:
    """Combine aligned floating parameters from a common initial model by sample count."""
    if not sites or not sites[0] or len(counts) != len(sites):
        raise ValueError("Provide parameter maps and one sample count per site")
    if any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("Expected positive site sizes")
    if any(site.keys() != sites[0].keys() for site in sites):
        raise ValueError("Site parameter names differ")
    result = {}
    for key in sites[0]:
        values = [np.asarray(site[key]) for site in sites]
        if any(v.shape != values[0].shape or v.dtype.kind != "f" or
               not np.isfinite(v).all() for v in values):
            raise ValueError(f"Incompatible or invalid parameters for {key}")
        result[key] = np.asarray(np.average(np.stack(values), axis=0, weights=counts),
                                 dtype=values[0].dtype)
    return result
