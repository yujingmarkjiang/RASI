"""Matched comparisons of aggregate training logs."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from statistics import median
from typing import Iterable, Mapping

# Optional aliases for historical exports.
SETTINGS = {"E3 stroke": "E1", "E4 ICU": "E2", "E5 kidney": "E3",
            "E6 breast": "E4", "E7 CT": "E5", "E12 private P3": "E6",
            "E10 private P1": "E9", "E11 private P2": "E10"}
CONDITIONS = ("anchor", "gate", "full", "replace", "verifier")


def cci(loss: float, reference: float, phi: float) -> float:
    """Use a common fixed scale throughout a fold."""
    if not all(map(math.isfinite, (loss, reference, phi))) or phi <= 0:
        raise ValueError("Expected finite inputs and a positive scale")
    return (loss - reference) / phi


def monitoring(series: Iterable[float]) -> dict:
    """One uninterrupted E11 audit series, starting at round zero."""
    scores = list(series)
    if not scores or not all(map(math.isfinite, scores)):
        raise ValueError("Provide a nonempty sequence of finite scores")
    alert = next((i for i, x in enumerate(scores) if x > 0.5), None)
    crossing = next((i for i, x in enumerate(scores) if x >= 1), None)
    return {"last_round": len(scores) - 1, "first_alert_round": alert,
            "first_CCI_ge_1_round": crossing, "peak_CCI": max(scores),
            "final_CCI": scores[-1],
            "lead_rounds": None if crossing is None else crossing - alert}


def _summary(pairs):
    values = {arm: [p[arm] for p in pairs] for arm in CONDITIONS}
    med = {arm: median(x) for arm, x in values.items()}
    best = min(("anchor", "gate"), key=med.get)
    return {**med, "smaller": best, "gap": med[best] - med["full"],
            "range_gap": min(values["replace"]) - max(values["full"]),
            **{f"full_below_{arm}": sum(p["full"] < p[arm] for p in pairs)
               for arm in ("anchor", "gate")}}


def _sensitivity(groups):
    differences, fixed, gaps = [], [], []
    for setting, pairs in groups.items():
        summary = _summary(pairs)
        better = min(summary["anchor"], summary["gate"])
        stable = []
        for pair in pairs:
            advantage = pair["replace"] - pair["full"]
            differences.append(advantage)
            if not pair["tied"]:
                fixed.append(advantage)
                stable.append(pair["full"])
        count = len(pairs) - len(stable)
        gaps.append((better - median(stable + [math.inf] * count),
                     summary["gap"], better - median(stable + [-math.inf] * count)))
    n = len(differences) - len(fixed)
    def bound(values):
        value = median(values)
        return value if math.isfinite(value) else None

    return {"pairs": len(differences), "tied": n,
            "positive": sum(x > 0 for x in differences),
            "median_advantage": median(differences),
            "outside_floor_median": median(fixed) if fixed else None,
            "outside_floor_positive": sum(x > 0 for x in fixed),
            "advantage_bounds": [bound(fixed + [extreme] * n)
                                 for extreme in (-math.inf, math.inf)],
            "better_single_rule_gap": dict(zip(("lower", "observed", "upper"),
                                                map(bound, zip(*gaps))))}


def compare(rows: Iterable[Mapping[str, str]], *, floor: float = -0.5, horizon: int = 10,
            aliases: Mapping[str, str] | None = None) -> dict:
    """Compare matched settings and seeds using an explicit common horizon."""
    if horizon < 1 or not math.isfinite(floor):
        raise ValueError("Expected a positive horizon and finite floor")
    aliases = aliases or {}
    runs = defaultdict(dict)
    for row in rows:
        key = aliases.get(row["env"], row["env"]), int(row["seed"]), row["condition"]
        r = int(row["round"])
        score = float(row["cci"])
        accepted = {"True": True, "False": False}[row["accepted"]]
        if r in runs[key] or not math.isfinite(score):
            raise ValueError(f"Duplicate round or nonfinite score at {key}, {r}")
        runs[key][r] = score, accepted

    views = {v: defaultdict(list) for v in ("raw_K", "adjusted_K", f"adjusted_{horizon}", "last_accepted")}
    keys = {(s, seed) for s, seed, _ in runs}
    if not keys or any(key[2] not in CONDITIONS for key in runs):
        raise ValueError("Expected nonempty five-condition logs")
    for setting, seed in sorted(keys):
        if any((setting, seed, a) not in runs for a in CONDITIONS):
            raise ValueError(f"Missing condition for {setting}, seed {seed}")
        arms = {a: runs[setting, seed, a] for a in CONDITIONS}
        k = max(arms["full"])
        if k < horizon or any(sorted(run) != list(range(k + 1)) or
                                    not run[0][1] for run in arms.values()):
            raise ValueError(f"Invalid round series for {setting}, {seed}")
        for view, groups in views.items():
            pair = {"tied": arms["full"][k][0] == floor, "seed": seed}
            for arm, run in arms.items():
                end = horizon if view == f"adjusted_{horizon}" else k
                if view == "last_accepted":
                    end = max(i for i, (_, accepted) in run.items() if accepted)
                pair[arm] = run[end][0] - (0 if view == "raw_K" else run[0][0])
            groups[setting].append(pair)
    adjusted = views["adjusted_K"]
    return {"comparisons": {v: {s: _summary(p) for s, p in groups.items()}
                            for v, groups in views.items()},
            "within_run_changes": adjusted, "sensitivity": _sensitivity(adjusted)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--floor", type=float, default=-0.5)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--historical-aliases", action="store_true")
    parser.add_argument("log", help="Path to the five-condition cross_env.csv")
    args = parser.parse_args()
    with open(args.log, newline="", encoding="utf-8-sig") as source:
        print(json.dumps(compare(csv.DictReader(source), floor=args.floor, horizon=args.horizon,
                                 aliases=SETTINGS if args.historical_aliases else None), indent=2, allow_nan=False))
