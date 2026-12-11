"""Chronological model selection and official evaluation for Austrian load."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
ORDERS = (1, 2, 3, 4, 5, 10, 15)
PARTITIONS = (5, 7, 10, 15, 20, 30)
METHODS = ("Equal-Width", "Equal-Frequency", "K-Means", "FCM")
SHAPES = ("Triangular", "Trapezoidal", "Gaussian", "Bell-shaped")
WIDTHS = ("Fixed", "Data-based")
SEED = 42
VALIDATION_DAYS = 90


@dataclass(frozen=True)
class Config:
    k: int
    n: int
    partition: str = METHODS[0]
    shape: str = SHAPES[0]
    width: str = WIDTHS[0]


class Fit:
    """Shared training-only state. Cache centers and rule dictionaries across the grid."""

    def __init__(self, x):
        self.x = x
        self.lo, self.hi = float(x.min()), float(x.max())
        self.center_cache = {}
        self.partition_cache = {}

    def centers(self, method, n):
        key = method, n
        if key in self.center_cache:
            return self.center_cache[key]
        x = self.x
        centers = np.linspace(self.lo, self.hi, n)
        if method == "Equal-Frequency":
            centers = np.quantile(x, (np.arange(n) + .5) / n)
        if method in ("FCM", "K-Means"):
            vals, counts = np.unique(x, return_counts=True)
            rng = np.random.default_rng(SEED)
            # Stratified seeded quantile starts keep initial centers spread out.
            centers = np.quantile(x, (np.arange(n) + rng.uniform(.25, .75, n)) / n)
            for _ in range(300):
                distance = np.abs(vals[:, None] - centers)
                if method == "FCM":
                    # Inverse square distances for m=2, scaled for numerical stability.
                    safe = np.maximum(distance, 1e-12)
                    weights = (safe.min(axis=1, keepdims=True) / safe) ** 2
                    weights /= weights.sum(axis=1, keepdims=True)
                    weights **= 2
                else:
                    weights = np.eye(n)[distance.argmin(axis=1)]
                weights *= counts[:, None]
                mass = weights.sum(axis=0)
                current = np.divide((weights * vals[:, None]).sum(axis=0), mass,
                                    out=centers.copy(), where=mass > 0)
                change = np.max(np.abs(current - centers))
                centers = current
                if change < 1e-4:
                    break
        centers = np.unique(centers)
        unique = np.unique(x)
        if len(unique) < n:
            raise ValueError(f"{n} centers require at least {n} distinct sampled values")
        while len(centers) < n:
            distance = np.abs(unique[:, None] - centers).min(axis=1)
            centers = np.sort(np.append(centers, unique[distance.argmax()]))
        self.center_cache[key] = centers
        return centers

    def partition(self, config):
        key = (config.partition, config.n, config.shape, config.width)
        if key not in self.partition_cache:
            self.partition_cache[key] = Partition(self, config)
        return self.partition_cache[key]


class Partition:
    """Membership functions and dictionary-indexed frequency-weighted FTS."""

    def __init__(self, fit, config):
        self.config = config
        self.lo, self.hi = fit.lo, fit.hi
        self.centers = fit.centers(config.partition, config.n)
        gaps = np.diff(self.centers)
        self.left = np.r_[gaps[0], gaps]
        self.right = np.r_[gaps, gaps[-1]]
        if config.width == "Data-based":
            near = np.abs(fit.x[:, None] - self.centers).argmin(axis=1)
            step = (self.hi - self.lo) / (config.n - 1)
            groups = [fit.x[near == i] for i in range(config.n)]
            self.left = np.array([max(2 * g.std() if len(g) > 1 else 0, step / 4)
                                  for g in groups])
            self.right = self.left.copy()
        self.train_labels = self.labels(fit.x)[0].tolist()
        self.bases = {}

    def membership(self, x):
        d = np.asarray(x)[:, None] - self.centers
        z = np.abs(d) / np.where(d < 0, self.left, self.right)
        shape = self.config.shape
        if shape == "Triangular":
            u = np.maximum(0, 1 - z)
        elif shape == "Trapezoidal":
            u = np.clip((.85 - z) / .70, 0, 1)
        elif shape == "Gaussian":
            u = np.exp(-4 * np.log(2) * z**2)
        else:
            u = 1 / (1 + (2 * z)**4)
        # Shoulder extension when learned centers lie inside the universe.
        u[x <= self.centers[0], 0] = 1
        u[x >= self.centers[-1], -1] = 1
        return u

    def labels(self, x):
        clipped = np.clip(x, self.lo, self.hi)
        u = self.membership(clipped)
        zero = u.max(axis=1) == 0
        labels = u.argmax(axis=1)
        labels[zero] = np.abs(clipped[zero, None] - self.centers).argmin(axis=1)
        labels[x < self.lo] = 0
        labels[x > self.hi] = len(self.centers) - 1
        return labels, zero & (x >= self.lo) & (x <= self.hi)

    def rules(self, order):
        if order not in self.bases:
            labels = self.train_labels
            counts = defaultdict(Counter)
            for i in range(order, len(labels)):
                counts[tuple(labels[i-order:i])][labels[i]] += 1
            forecasts = {key: sum(self.centers[c] * f for c, f in freq.items()) /
                         sum(freq.values()) for key, freq in counts.items()}
            self.bases[order] = counts, forecasts
        return self.bases[order]

    def predict(self, history, target, k):
        labels = self.labels(np.r_[history[-k:], target])[0].tolist()
        forecasts = [self.rules(order)[1] for order in range(k, 0, -1)]
        pred, used = np.empty(len(target)), np.zeros(len(target), dtype=int)
        for i in range(len(target)):
            end = i + k
            for order, rules in zip(range(k, 0, -1), forecasts):
                forecast = rules.get(tuple(labels[end-order:end]))
                if forecast is not None:
                    pred[i], used[i] = forecast, order
                    break
            else:
                pred[i] = self.centers[labels[end-1]]
        return pred, used


def metrics(y, pred):
    err = pred - y
    return dict(R2=1 - np.sum(err**2) / np.sum((y-y.mean())**2),
                RMSE=np.sqrt(np.mean(err**2)), MAE=np.mean(np.abs(err)),
                MAPE=100*np.mean(np.abs(err/y)))


def load(resolution, split):
    path = ROOT / "dataset" / f"austria_load_{resolution}_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(str(path))
    data = pd.read_csv(path, parse_dates=["datetime"])
    step = pd.Timedelta(hours=1) if resolution == "hourly" else pd.Timedelta(days=1)
    if not (data.datetime.diff().iloc[1:] == step).all():
        raise ValueError(f"Nonconsecutive timestamps in {path.name}")
    if not np.all(np.isfinite(data.load_mw) & (data.load_mw > 0)):
        raise ValueError(f"Invalid loads in {path.name}")
    return data


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


class Evaluation:
    def __init__(self, history, target, split):
        self.history, self.target, self.split = history, target, split
        self.fit = Fit(history.load_mw.to_numpy())
        self.y = target.load_mw.to_numpy()
        self.cache = {}

    def evaluate(self, config):
        if config not in self.cache:
            model = self.fit.partition(config)
            pred, order = model.predict(self.fit.x, self.y, config.k)
            stats = dict(**metrics(self.y, pred),
                         fallback_pct=100*np.mean(order < config.k),
                         fallback_count=int(np.sum(order < config.k)),
                         terminal_count=int(np.sum(order == 0)),
                         **{f"used_order_{i}": int(np.sum(order == i))
                            for i in range(max(ORDERS)+1)})
            self.cache[config] = stats, pred, order
        return self.cache[config]

    def row(self, config):
        return dict(**asdict(config), split=self.split, seed=SEED,
                    consequents="Frequency-weighted centers", fallback="Suffix Backoff",
                    fit_start=str(self.history.datetime.iloc[0]),
                    fit_end=str(self.history.datetime.iloc[-1]), fit_count=len(self.history),
                    target_start=str(self.target.datetime.iloc[0]),
                    target_end=str(self.target.datetime.iloc[-1]), target_count=len(self.target),
                    **self.evaluate(config)[0])

    def rank(self, config):
        m = self.evaluate(config)[0]
        return (round(m["RMSE"], 9), round(m["MAE"], 9), config.k, config.n,
                METHODS.index(config.partition), SHAPES.index(config.shape),
                WIDTHS.index(config.width))


def grid(config):
    return [replace(config, k=k, n=n) for k, n in product(ORDERS, PARTITIONS)]


def freeze(resolution):
    train = load(resolution, "train")
    cutoff = train.datetime.iloc[-1].normalize() + pd.Timedelta(days=1-VALIDATION_DAYS)
    validation = Evaluation(train[train.datetime < cutoff],
                            train[train.datetime >= cutoff], "validation")
    stages, winners = {}, {}

    def select(stage, candidates):
        stages[stage] = candidates
        winners[stage] = min(candidates, key=validation.rank)
        return winners[stage]

    base = select("baseline", grid(Config(1, 5)))
    part = select("partition", [replace(base, partition=p) for p in METHODS])
    shape = select("shape", [replace(base, shape=s) for s in SHAPES])
    width = select("width", [replace(base, width=w) for w in WIDTHS])
    mixed = replace(base, partition=part.partition, shape=shape.shape,
                    width=width.width if shape.shape == "Triangular" else "Fixed")
    select("combined_fixed", [mixed])
    tuned = select("combined_tuned", grid(mixed))
    for stage in ("baseline", "combined_tuned"):
        select(stage + "_fofts", [c for c in stages[stage] if c.k == 1])
        select(stage + "_hofts", [c for c in stages[stage] if c.k > 1])
    final = select("final", [base, tuned])
    for tag, config, reference in (
        ("fixed", mixed, base), ("tuned", tuned, replace(base, k=tuned.k, n=tuned.n))
    ):
        if config == reference:
            continue
        for component in ("partition", "shape", "width"):
            candidate = replace(config, **{component: getattr(reference, component)})
            if candidate.shape != "Triangular":
                candidate = replace(candidate, width="Fixed")
            if candidate != config:
                select(f"ablation_{tag}_{component}", [candidate])
        select(f"ablation_{tag}_reference", [reference])
    path = OUT / resolution
    path.mkdir(parents=True, exist_ok=True)
    write_json(path / "frozen_selection.json",
               dict(stages={s: [asdict(c) for c in cs] for s, cs in stages.items()},
                    winners={s: asdict(c) for s, c in winners.items()}))
    return train, validation, stages, winners


def diagnose(evaluation, base):
    adaptive = replace(base, width="Data-based")
    fixed, changed = [evaluation.fit.partition(c) for c in (base, adaptive)]
    x = evaluation.y
    a, az = fixed.labels(x)
    b, bz = changed.labels(x)
    edges = np.linspace(fixed.lo, fixed.hi, 6)
    labels = []
    bins = np.searchsorted(edges[1:-1], x, side="right")
    groups = [(f"{edges[i]:.1f}–{edges[i+1]:.1f}", (bins == i) &
               (x >= fixed.lo) & (x <= fixed.hi)) for i in range(5)]
    groups += [("Below U", x < fixed.lo), ("Above U", x > fixed.hi),
               ("All", np.ones(len(x), bool))]
    for name, mask in groups:
        labels.append(dict(split=evaluation.split, interval=name, count=int(mask.sum()),
                           changed=int(np.sum((a != b) & mask)),
                           fixed_zero=int(np.sum(az & mask)),
                           adaptive_zero=int(np.sum(bz & mask))))
    _, p, u = evaluation.evaluate(base)
    _, q, v = evaluation.evaluate(adaptive)
    strata = []
    for name, mask in {
        "Both matched": (u == base.k) & (v == base.k),
        "Fixed only fell back": (u < base.k) & (v == base.k),
        "Adaptive only fell back": (u == base.k) & (v < base.k),
        "Both fell back": (u < base.k) & (v < base.k),
    }.items():
        strata.append(dict(split=evaluation.split, group=name, count=int(mask.sum()),
                           fixed_RMSE=np.sqrt(np.mean((x[mask]-p[mask])**2)) if mask.any() else None,
                           adaptive_RMSE=np.sqrt(np.mean((x[mask]-q[mask])**2)) if mask.any() else None))
    shape_rows = []
    for left, right in combinations(SHAPES, 2):
        a = evaluation.fit.partition(replace(base, shape=left))
        b = evaluation.fit.partition(replace(base, shape=right))
        shape_rows.append(dict(split=evaluation.split, left=left, right=right,
                               fit_changed=sum(x != y for x, y in zip(a.train_labels, b.train_labels)),
                               target_changed=int(np.sum(a.labels(x)[0] != b.labels(x)[0]))))
    return labels, strata, shape_rows


def official(resolution, frozen):
    train, validation, stages, winners = frozen
    path = OUT / resolution
    test = Evaluation(train, load(resolution, "test"), "test")
    step = train.datetime.iloc[-1] - train.datetime.iloc[-2]
    if test.target.datetime.iloc[0] != train.datetime.iloc[-1] + step:
        raise ValueError("Train and test boundary is not consecutive")
    rows = []
    diagnostics = [[], [], []]
    for evaluation in (validation, test):
        for stage, configs in stages.items():
            rows.extend(dict(stage=stage, selected_on_validation=c == winners[stage],
                             **evaluation.row(c)) for c in configs)
        for group, out in zip(diagnose(evaluation, winners["baseline"]), diagnostics):
            out.extend(group)
    pd.DataFrame(rows).to_csv(path / "experiments.csv", index=False)
    for name, content in zip(("width_labels", "width_windows", "shape_agreement"), diagnostics):
        pd.DataFrame(content).to_csv(path / f"{name}.csv", index=False)
    summary = pd.DataFrame(rows)
    names = ["baseline", "partition", "shape", "width", "combined_fixed", "combined_tuned"]
    summary = summary[summary.stage.isin(names) & summary.selected_on_validation].copy()
    base = summary[summary.stage == "baseline"].set_index("split").RMSE
    summary["delta_RMSE_MW"] = summary.RMSE - summary.split.map(base)
    summary["delta_RMSE_pct"] = 100 * summary.delta_RMSE_MW / summary.split.map(base)
    summary.to_csv(path / "summary_six.csv", index=False)
    summary[summary.stage.isin([names[i] for i in (0, 4, 5)])].to_csv(
        path / "summary_three.csv", index=False)
    final = winners["final"]
    model = test.fit.partition(final)
    _, pred, order = test.evaluate(final)
    pd.DataFrame(dict(datetime=test.target.datetime, actual_MW=test.y, predicted_MW=pred,
                      order_used=order)).to_csv(path / "test_predictions.csv", index=False)
    write_json(path / "selected_model.json",
               dict(config=asdict(final), U=[model.lo, model.hi], centers=model.centers.tolist(),
                    left=model.left.tolist(), right=model.right.tolist()))
    with (path / "selected_rules.csv").open("w", encoding="utf-8", newline="") as stream:
        import csv
        writer = csv.writer(stream)
        writer.writerow(["order", "antecedent_zero_based", "consequent_zero_based",
                         "frequency", "forecast_MW"])
        for k in range(1, final.k+1):
            counts, forecasts = model.rules(k)
            for antecedent, consequents in sorted(counts.items()):
                for consequent, count in sorted(consequents.items()):
                    writer.writerow([k, " ".join(map(str, antecedent)), consequent, count,
                                     round(forecasts[antecedent], 8)])
    print(resolution, "baseline:", winners["baseline"], "final:", final, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", choices=["hourly", "daily", "both"], default="both")
    args = parser.parse_args()
    names = ("hourly", "daily") if args.resolution == "both" else (args.resolution,)
    frozen, errors = {}, []
    for name in names:
        try:
            frozen[name] = freeze(name)
        except FileNotFoundError as e:
            errors.append(str(e))
    for name, selection in frozen.items():
        try:
            official(name, selection)
        except FileNotFoundError as e:
            errors.append(str(e))
    if errors:
        parser.exit(1, "Missing inputs:\n" + "\n".join(errors) + "\n")


if __name__ == "__main__":
    main()
