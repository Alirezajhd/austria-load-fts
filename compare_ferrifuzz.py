"""Check whether FerriFuzz primitives preserve the selected Project model."""
from collections import Counter
from dataclasses import asdict, replace
import json

import numpy as np
import pandas as pd

from importlib.metadata import version
import sys
from fts_experiment import Config, Fit, ROOT, OUT, METHODS, SHAPES, WIDTHS, grid, load, metrics


LIBRARY_VERSION = "0.2.1"

def ferrifuzz_api():
    local_install = ROOT / ".venv" / "ferrifuzz"
    if local_install.is_dir():
        sys.path.insert(0, str(local_install))
    from ferrifuzz import mf
    installed = version("ferrifuzz")
    if installed != LIBRARY_VERSION:
        raise RuntimeError(f"Expected FerriFuzz {LIBRARY_VERSION}, found {installed}")
    return mf


def forecast(train, actual, config, mf, fit=None):
    from ferrifuzz.fts import FLRG

    model = (fit if fit is not None else Fit(train)).partition(config)
    values = np.r_[train, actual]
    clipped = values.clip(model.lo, model.hi)
    functions = {
        "Triangular": lambda: mf.triangle(-1., 0., 1.),
        "Trapezoidal": lambda: mf.trapezoid(-.85, -.15, .15, .85),
        "Gaussian": lambda: mf.gaussian(0., float(1 / np.sqrt(8 * np.log(2)))),
        "Bell-shaped": lambda: mf.bell(0., .5, 2.),
    }
    distance = clipped[:, None] - model.centers
    scaled = distance / np.where(distance < 0, model.left, model.right)
    membership = np.asarray(functions[config.shape]().membership(scaled.ravel())).reshape(scaled.shape)
    membership[clipped <= model.centers[0], 0] = 1
    membership[clipped >= model.centers[-1], -1] = 1
    labels = membership.argmax(axis=1)
    empty = membership.max(axis=1) == 0
    labels[empty] = np.abs(clipped[empty, None] - model.centers).argmin(axis=1)
    labels[values < model.lo] = 0
    labels[values > model.hi] = config.n - 1
    labels = labels.tolist()
    rulebooks = {}
    for order in range(1, config.k+1):
        groups = {}
        for i in range(order, len(train)):
            key = tuple(labels[i-order:i])
            if key not in groups:
                groups[key] = FLRG(key), Counter()
            group, counts = groups[key]
            group.add_consequent(labels[i])
            counts[labels[i]] += 1
        rulebooks[order] = {
            key: sum(model.centers[j] * counts[j] for j in group.consequents) / counts.total()
            for key, (group, counts) in groups.items()
        }
    predictions, used = [], []
    for i in range(len(train), len(values)):
        for order in range(config.k, 0, -1):
            key = tuple(labels[i-order:i])
            if key in rulebooks[order]:
                predictions.append(rulebooks[order][key])
                used.append(order)
                break
        else:
            predictions.append(model.centers[labels[i-1]])
            used.append(0)
    return np.asarray(predictions), used, labels, model


def compare(resolution, mf):
    path = OUT / resolution
    config = Config(**json.loads((path / "selected_model.json").read_text())["config"])
    train = load(resolution, "train").load_mw.to_numpy()
    test = load(resolution, "test")
    actual = test.load_mw.to_numpy()
    predictions, used, labels, model = forecast(train, actual, config, mf)
    project_labels = model.labels(np.r_[train, actual])[0]
    project, project_order = model.predict(train, actual, config.k)
    delta = np.asarray(predictions) - project
    output = OUT / "ferrifuzz_parity"
    output.mkdir(exist_ok=True)
    pd.DataFrame(dict(datetime=test.datetime, actual_MW=actual, project_MW=project,
                      ferrifuzz_MW=predictions, difference_MW=delta,
                      project_order=project_order, ferrifuzz_order=used)).to_csv(
                          output / f"{resolution}.csv", index=False)
    return dict(resolution=resolution, k=config.k, n=config.n, targets=len(actual),
                train_label_mismatches=int(np.sum(project_labels[:len(train)] != labels[:len(train)])),
                test_label_mismatches=int(np.sum(project_labels[len(train):] != labels[len(train):])),
                order_mismatches=int(np.sum(project_order != used)),
                prediction_mismatches=int(np.sum(np.abs(delta) > 1e-8)),
                max_difference_MW=float(np.abs(delta).max()),
                project_RMSE=float(metrics(actual, project)["RMSE"]),
                ferrifuzz_RMSE=float(metrics(actual, np.asarray(predictions))["RMSE"]))


def tune(resolution, mf):
    path = OUT / resolution
    config = Config(**json.loads((path / "selected_model.json").read_text())["config"])
    runs = pd.read_csv(path / "experiments.csv")
    selected = runs.query("stage == 'final' and selected_on_validation").set_index("split")
    training = load(resolution, "train")
    cutoff = pd.Timestamp(selected.loc["validation", "target_start"])
    train = training.loc[training.datetime < cutoff, "load_mw"].to_numpy()
    validation = training.loc[training.datetime >= cutoff, "load_mw"].to_numpy()
    fit = Fit(train)
    rows, cache = [], {}

    def select(stage, candidates):
        for candidate in candidates:
            if candidate not in cache:
                prediction, *_ = forecast(train, validation, candidate, mf, fit)
                cache[candidate] = metrics(validation, prediction)

        def rank(candidate):
            scores = cache[candidate]
            return (round(scores["RMSE"], 9), round(scores["MAE"], 9),
                    candidate.k, candidate.n, METHODS.index(candidate.partition),
                    SHAPES.index(candidate.shape), WIDTHS.index(candidate.width))

        winner = min(candidates, key=rank)
        rows.extend(dict(stage=stage, selected=candidate == winner, **asdict(candidate),
                         **cache[candidate]) for candidate in candidates)
        return winner

    base = select("baseline", grid(Config(1, 5)))
    part = select("partition", [replace(base, partition=p) for p in METHODS])
    shape = select("shape", [replace(base, shape=s) for s in SHAPES])
    width = select("width", [replace(base, width=w) for w in WIDTHS])
    mixed = replace(base, partition=part.partition, shape=shape.shape,
                    width=width.width if shape.shape == "Triangular" else "Fixed")
    select("combined_fixed", [mixed])
    tuned = select("combined_tuned", grid(mixed))
    candidate = select("final", sorted({base, tuned}, key=lambda c: (c.k,c.n,c.partition,c.shape,c.width)))
    output = OUT / "ferrifuzz_parity"
    pd.DataFrame(rows).to_csv(output / f"{resolution}_validation_grid.csv", index=False)
    test = load(resolution, "test")
    actual = test.load_mw.to_numpy()
    prediction, used, *_ = forecast(training.load_mw.to_numpy(), actual, candidate, mf)
    pd.DataFrame(dict(datetime=test.datetime, actual_MW=actual,
                      predicted_MW=prediction, order_used=used)).to_csv(
        output / f"{resolution}_tuned_test_predictions.csv", index=False)
    return dict(resolution=resolution, partition=candidate.partition, shape=candidate.shape, width=candidate.width,
                project_k=config.k, project_n=config.n, k=candidate.k, n=candidate.n,
                project_validation_RMSE=selected.loc["validation", "RMSE"],
                validation_RMSE=cache[candidate]["RMSE"], project_test_RMSE=selected.loc["test", "RMSE"],
                **metrics(actual, prediction), fallback_pct=100*np.mean(np.array(used)<candidate.k))


if __name__ == "__main__":
    membership_api = ferrifuzz_api()
    summary = pd.DataFrame(compare(resolution, membership_api)
                           for resolution in ("hourly", "daily"))
    summary.to_csv(OUT / "ferrifuzz_parity" / "summary.csv", index=False)
    print(summary.to_string(index=False))
    tuned = pd.DataFrame(tune(resolution, membership_api)
                         for resolution in ("hourly", "daily"))
    tuned.to_csv(OUT / "ferrifuzz_parity" / "tuned_summary.csv", index=False)
    print(tuned.to_string(index=False))
