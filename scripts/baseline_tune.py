"""
Tuning rules of the baselines NativE, SNAG and MoMoK (pure Python, no torch): grids and ladders, cells, the epoch
budget rule, the choice (highest valid MRR), the edge rule and the convergence rerun. The rules are those of
scripts/tune_summary.py (our own model), generalised to a per-baseline second axis (margin or mu).
"""

LATE_FRACTION = 0.9   # best epoch > 90% of the budget -> not converged
EXTRA_STEPS = 2
BUDGET_LADDER = (500, 1000, 2000, 4000, 8000)
E_TOLERANCE = 0.002   # E = first evaluation with valid MRR >= best - E_TOLERANCE
_LR_NATIVE = [3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]

SPECS = {
    "native": {"axis2": "margin", "lr_grid": [3e-5, 1e-4, 3e-4], "lr_ladder": _LR_NATIVE,
               "axis2_grid": [4, 8], "axis2_ladder": [1, 2, 4, 8, 16, 32],
               "author": (1e-4, 4), "author_epochs": 1000, "valid_every": 50, "early_stop": None},
    "snag": {"axis2": "margin", "lr_grid": [3e-5, 1e-4, 3e-4], "lr_ladder": _LR_NATIVE,
             "axis2_grid": [12, 24], "axis2_ladder": [3, 6, 12, 24, 48, 96],
             "author": (1e-4, 12), "author_epochs": 8000, "valid_every": 100, "early_stop": 10},
    "momok": {"axis2": "mu", "lr_grid": [1.5e-4, 5e-4, 1.5e-3],
              "lr_ladder": [1.5e-5, 5e-5, 1.5e-4, 5e-4, 1.5e-3, 5e-3, 1.5e-2],
              "axis2_grid": [1e-4, 1e-3], "axis2_ladder": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
              "author": (5e-4, 1e-4), "author_epochs": 2000, "valid_every": 100, "early_stop": None},
}

_DATASETS = ("FB15k-237-IMG", "MKG-Y", "Spatial-VRD-Trans")
CELLS = {
    "native": {"FB15k-237-IMG": ("control", "dmean"), "MKG-Y": ("control", "dmean"),
               "Spatial-VRD-Trans": ("control", "dmean", "dstat")},
    "snag": {d: ("control", "dmean") for d in _DATASETS},
    "momok": {d: ("control", "dmean") for d in _DATASETS},
}

BUDGETS = {("native", "FB15k-237-IMG"): 500, ("native", "MKG-Y"): 500, ("native", "Spatial-VRD-Trans"): 1000,
           ("momok", "FB15k-237-IMG"): 1000, ("momok", "MKG-Y"): 4000,
           ("momok", "Spatial-VRD-Trans"): 2000, ("snag", "FB15k-237-IMG"): 2000,
           ("snag", "MKG-Y"): 2000}

# Not tuned, the authors' configuration only, with this epoch ceiling (decision of 13/12/2026, RESEARCH_PLAN P4.0). SNAG
# on Spatial-VRD-Trans: the author run (control, seed 42) first comes within E_TOLERANCE of its best at epoch 5900, so
# 1.5 E = 8850 is above the ladder and the budget rule gives no B; one grid point costs about 11-13 h. Both scenarios
# get the same configuration, ceiling and early stop.
AUTHOR_ONLY = {("snag", "Spatial-VRD-Trans"): 8000}

OFFICIAL_SEEDS = {"FB15k-237-IMG": (43, 44), "Spatial-VRD-Trans": (43, 44), "MKG-Y": ()}


def _same(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-12)


def _index(ladder, x):
    return min(range(len(ladder)), key=lambda i: abs(ladder[i] - x) / max(abs(x), 1e-12))


def config_tag(baseline, lr, a2, epochs=None, budget=None):
    key = "m" if SPECS[baseline]["axis2"] == "margin" else "mu"
    tag = f"lr{lr:g}-{key}{a2:g}"
    if epochs is not None and epochs != budget:
        tag += f"-ep{epochs}"
    return tag


def budget_rule(history, epochs_run, stopped_early, allow_lower_bound=False):
    """history: [[completed epoch, valid MRR], ...]. Returns {E, B, converged, lower_bound}."""
    best_epoch, best = min(((e, m) for e, m in history), key=lambda t: (-t[1], t[0]))
    for e, m in history:
        if m >= best - E_TOLERANCE - 1e-12:
            E = e
            break
    converged = bool(stopped_early) or best_epoch <= LATE_FRACTION * epochs_run
    B, lower = None, False
    if converged:
        B = next((b for b in BUDGET_LADDER if b >= 1.5 * E), None)
    elif allow_lower_bound:
        B, lower = epochs_run, True
    return {"E": E, "B": B, "converged": converged, "lower_bound": lower}


def choose(records):
    """Highest valid MRR; a tie (|delta| < 1e-12) goes to the smaller lr, then the smaller axis-2 value, then the
    smaller epoch budget."""
    rs = [r for r in records if r.get("best_valid_mrr") is not None]
    if not rs:
        return None
    top = max(r["best_valid_mrr"] for r in rs)
    tied = [r for r in rs if top - r["best_valid_mrr"] < 1e-12]
    return min(tied, key=lambda r: (r["lr"], r["axis2"], r["epochs"]))


def edge_points(baseline, tested, chosen):
    """Points to add under the edge rule. tested: list of (lr, axis2); chosen: (lr, axis2). Each axis: if the chosen
    value is at the edge of the tested range, the next ladder value (other axis at its chosen value) is added, at most
    EXTRA_STEPS beyond the base grid."""
    spec = SPECS[baseline]
    out = []
    for k, (axis, ladder, grid) in enumerate((("lr", spec["lr_ladder"], spec["lr_grid"]),
                                              (spec["axis2"], spec["axis2_ladder"], spec["axis2_grid"]))):
        vals = sorted({t[k] for t in tested})
        base = [_index(ladder, v) for v in grid]
        i = _index(ladder, chosen[k])
        for edge, step, limit in ((vals[0], -1, min(base) - EXTRA_STEPS), (vals[-1], +1, max(base) + EXTRA_STEPS)):
            if not _same(chosen[k], edge):
                continue
            j = i + step
            if j < 0 or j >= len(ladder) or (step < 0 and j < limit) or (step > 0 and j > limit):
                continue
            p = (ladder[j], chosen[1]) if k == 0 else (chosen[0], ladder[j])
            if not any(_same(p[0], t[0]) and _same(p[1], t[1]) for t in tested):
                out.append({"lr": p[0], "axis2": p[1], "axis": axis, "edge": "low" if step < 0 else "high"})
    return out


def _seed42(records):
    return [r for r in records if r.get("seed", 42) == 42]


def _rule_fires(chosen, budget):
    """The convergence rule: best epoch in the last 10% of the budget and not stopped early."""
    return not chosen["stopped_early"] and chosen["best_epoch"] > LATE_FRACTION * budget


def _reruns(chosen, records, budget):
    """Seed-42 records of the chosen (lr, axis2) trained for 2 * budget epochs (a tune rerun, or an author run of that
    length, which then counts as the rerun)."""
    return [r for r in _seed42(records) if _same(r["lr"], chosen["lr"]) and _same(r["axis2"], chosen["axis2"])
            and r["epochs"] == 2 * budget]


def convergence_rerun(chosen, records, budget):
    """2 * budget when the chosen run's best epoch is late (> 0.9 * budget), it did not stop early and no seed-42 run
    of the same (lr, axis2) with 2 * budget epochs exists yet (the rule is applied once); else None."""
    if not _rule_fires(chosen, budget) or _reruns(chosen, records, budget):
        return None
    return 2 * budget


def grid_records(records, budget):
    """Seed-42 grid points at the budget: runs of `budget` epochs, plus reusable author runs (any length), which stand
    for the author point at the budget."""
    return [r for r in _seed42(records) if r["epochs"] == budget or reusable(r, budget)]


def _final(baseline, records, budget):
    grid = [r for r in grid_records(records, budget) if r.get("baseline", baseline) == baseline]
    top = choose(grid)
    if top is None:
        return None, []
    pool = list(grid)
    if _rule_fires(top, budget):
        pool += [r for r in _reruns(top, records, budget) if not any(r is g for g in grid)]
    return top, pool


def final_pool(baseline, records, budget):
    """Seed-42 records the final choice of a cell is made over: the grid points (grid_records) plus the 2 * budget
    convergence rerun of the grid choice, which counts only when the rule fires for that choice. An author run of
    2 * budget epochs is that rerun only when the grid choice is the author point and the rule fires for it; any other
    run of another length (e.g. a non-reusable author run) is not in the pool."""
    return _final(baseline, records, budget)[1]


def final_choice(baseline, records, budget):
    """(chosen record, epochs of its official seeds) over final_pool, or (None, None). The official epochs are
    2 * budget when the chosen record is the convergence rerun of the grid choice, else the budget (a reusable author
    run of any length stands for the author point at the budget)."""
    top, pool = _final(baseline, records, budget)
    chosen = choose(pool)
    if chosen is None:
        return None, None
    rerun = (chosen["epochs"] == 2 * budget and _rule_fires(top, budget) and _same(chosen["lr"], top["lr"])
             and _same(chosen["axis2"], top["axis2"]))
    return chosen, 2 * budget if rerun else budget


def author_run(baseline, records, epochs):
    """The seed-42 record of the authors' configuration trained with this epoch ceiling (AUTHOR_ONLY cells), or None."""
    lr, a2 = SPECS[baseline]["author"]
    return next((r for r in _seed42(records) if _same(r["lr"], lr) and _same(r["axis2"], a2)
                 and r["epochs"] == epochs), None)


def reusable(record, budget):
    """An author run (kind author; a record without kind counts as one) of the author configuration at seed 42 whose
    best epoch is inside the budget: it stands for the author point at the budget."""
    lr, a2 = SPECS[record["baseline"]]["author"]
    return (record.get("kind", "author") == "author" and record["seed"] == 42 and _same(record["lr"], lr) and _same(record["axis2"], a2)
            and record["best_epoch"] <= budget)
