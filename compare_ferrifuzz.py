"""Independent benchmark. Install with: python -m pip install ferrifuzz==0.2.1"""

from importlib.metadata import version
from itertools import product
import json
import sys

import numpy as np
import pandas as pd

from fts_experiment import ROOT, OUT, ORDERS, PARTITIONS, Config, Fit, load, metrics

LIBRARY_VERSION = "0.2.1"
DEST = OUT / "ferrifuzz"
RESOLUTIONS = ("hourly", "daily")

def ferrifuzz_api():
    local_install = ROOT / ".venv" / "ferrifuzz"
    if local_install.is_dir():
        sys.path.insert(0, str(local_install))
    from ferrifuzz.fts import FuzzyTimeSeries
    installed = version("ferrifuzz")
    if installed != LIBRARY_VERSION:
        raise RuntimeError(f"Expected FerriFuzz {LIBRARY_VERSION}, found {installed}")
    return FuzzyTimeSeries


def stored_reference(resolution):
    directory = OUT / resolution
    config = json.loads((directory / "selected_model.json").read_text())["config"]
    frozen = json.loads((directory / "frozen_selection.json").read_text())["winners"]["final"]
    if config != frozen:
        raise ValueError(f"{resolution}: selected model and frozen winner disagree")
    runs = pd.read_csv(directory / "experiments.csv")
    selected = runs.loc[(runs.stage == "final") & runs.selected_on_validation].set_index("split")
    if len(selected) != 2 or set(selected.index) != {"validation", "test"}:
        raise ValueError(f"{resolution}: expected one stored final row per split")
    for key, value in config.items():
        if not selected[key].eq(value).all():
            raise ValueError(f"{resolution}: stored runs disagree with frozen {key}")
    return config, selected


def check_period(fit, target, recorded):
    for name, frame in (("fit", fit), ("target", target)):
        if (len(frame) != recorded[f"{name}_count"]
                or frame.datetime.iloc[0] != pd.Timestamp(recorded[f"{name}_start"])
                or frame.datetime.iloc[-1] != pd.Timestamp(recorded[f"{name}_end"])):
            raise ValueError(f"Data do not match the recorded {name} period")
    step = fit.datetime.iloc[-1] - fit.datetime.iloc[-2]
    if target.datetime.iloc[0] != fit.datetime.iloc[-1] + step:
        raise ValueError("First target does not follow the observed history")


def run(model_class, train, target, k, n, shared=None):
    x = train.load_mw.tolist()
    y = target.load_mw.to_numpy()
    universe = (min(x), max(x))
    if shared is None:
        model = model_class(n_partitions=n, order=k, mf_type="triangle",
                            partitioner="equal_width", universe=universe).fit(x)
    else:
        from ferrifuzz import mf
        from ferrifuzz.fts import Partition

        class MatchedFerriFuzz(model_class):
            def _fuzzify_series(self, series):
                # Share exact labels, including ties, shoulders and zero-coverage cases.
                return shared.labels(np.asarray(series, dtype=float))[0].tolist()

        model = MatchedFerriFuzz(n_partitions=n, order=k, mf_type="triangle",
                                 universe=universe).fit(x)
        # Native fit learned FLRGs using the shared labels. Native forecasting
        # now reads the corresponding centers for both consequents and fallback.
        model._partitions = [
            Partition(f"A{i+1}", mf.triangle(float(c-left), float(c), float(c+right)),
                      float(c))
            for i, (c, left, right) in enumerate(zip(shared.centers, shared.left, shared.right))
        ]
    series = x[-k:] + y.tolist()
    # forecast() uses the actual k observations before each target.
    forecast = np.asarray(model.forecast(series))
    if forecast.shape != y.shape or not np.isfinite(forecast).all():
        raise ValueError("FerriFuzz returned invalid or misaligned forecasts")
    # In pinned 0.2.1, the native forecast uses these same labels and checks
    # the full-order antecedent in this FLRG mapping before using its fallback.
    labels = model._fuzzify_series(series)
    learned = {tuple(group.antecedent) for group in model.get_flrgs()}
    missed = np.array([tuple(labels[i:i+k]) not in learned for i in range(len(y))])
    return forecast, missed, dict(
        k=k, n=n, version=LIBRARY_VERSION, partition="Equal-Width", shape="Triangular",
        width="Fixed", U_min=universe[0], U_max=universe[1],
        fit_start=str(train.datetime.iloc[0]), fit_end=str(train.datetime.iloc[-1]),
        fit_count=len(train), target_start=str(target.datetime.iloc[0]),
        target_end=str(target.datetime.iloc[-1]), target_count=len(target),
        **metrics(y, forecast), fallback_count=int(missed.sum()),
        fallback_pct=100 * missed.mean(),
    )


def validation(model_class, resolution):
    config, reference = stored_reference(resolution)
    train = load(resolution, "train")
    cutoff = pd.Timestamp(reference.loc["validation", "target_start"])
    fit, target = train.loc[train.datetime < cutoff], train.loc[train.datetime >= cutoff]
    check_period(fit, target, reference.loc["validation"])
    rows = [run(model_class, fit, target, k, n)[2] for k, n in product(ORDERS, PARTITIONS)]
    winner = min(rows, key=lambda row: (round(row["RMSE"], 9), round(row["MAE"], 9),
                                        row["k"], row["n"]))
    data = pd.DataFrame([dict(resolution=resolution, split="validation",
                              selected_on_validation=row is winner, **row) for row in rows])
    data.to_csv(DEST / f"{resolution}_validation_grid.csv", index=False)
    return train, config, reference, winner


def official(model_class, resolution, selection):
    train, config, reference, winner = selection
    test = load(resolution, "test")
    recorded = reference.loc["test"]
    check_period(train, test, recorded)
    original = pd.read_csv(OUT / resolution / "test_predictions.csv", parse_dates=["datetime"])
    if not original.datetime.equals(test.datetime):
        raise ValueError(f"{resolution}: saved predictions have different target timestamps")
    y = test.load_mw.to_numpy()
    np.testing.assert_allclose(original.actual_MW, y, rtol=0, atol=1e-8)
    project_pred = original.predicted_MW.to_numpy()
    project_scores = metrics(y, project_pred)
    for key, value in project_scores.items():
        np.testing.assert_allclose(value, recorded[key], rtol=1e-10, atol=1e-10)
    project_missed = original.order_used.to_numpy() < config["k"]
    np.testing.assert_allclose(100 * project_missed.mean(), recorded.fallback_pct)
    forecast, missed, scores = run(model_class, train, test, winner["k"], winner["n"])
    pd.DataFrame(dict(datetime=test.datetime, actual_MW=y, project_MW=project_pred,
                      ferrifuzz_MW=forecast, project_order_used=original.order_used,
                      project_fallback=project_missed, ferrifuzz_fallback=missed)).to_csv(
                          DEST / f"{resolution}_test_predictions.csv", index=False)
    columns = ("target_start", "target_end", "target_count", "fit_start", "fit_end", "fit_count")
    delta = scores["RMSE"] - project_scores["RMSE"]
    return [
        dict(resolution=resolution, split="test", model="Project", version="",
             **config, **{c: scores[c] for c in columns},
             validation_RMSE=reference.loc["validation", "RMSE"], **project_scores,
             fallback_count=int(project_missed.sum()), fallback_pct=100 * project_missed.mean(),
             delta_RMSE_MW=0., delta_RMSE_pct=0.),
        dict(resolution=resolution, split="test", model="FerriFuzz", **scores,
             validation_RMSE=winner["RMSE"], delta_RMSE_MW=delta,
             delta_RMSE_pct=100 * delta / project_scores["RMSE"]),
    ]


def matched_comparison(model_class, resolution, selection, project):
    train, config, reference, _ = selection
    test = load(resolution, "test")
    check_period(train, test, reference.loc["test"])
    shared = Fit(train.load_mw.to_numpy()).partition(Config(**config))
    frozen = json.loads((OUT / resolution / "selected_model.json").read_text())
    for key in ("centers", "left", "right"):
        np.testing.assert_allclose(getattr(shared, key), frozen[key], rtol=0, atol=1e-8)
    forecast, missed, scores = run(model_class, train, test, config["k"], config["n"], shared)
    original = pd.read_csv(OUT / resolution / "test_predictions.csv")
    np.testing.assert_array_equal(missed, original.order_used.to_numpy() < config["k"])
    original.assign(ferrifuzz_matched_MW=forecast, missing_requested_rule=missed).to_csv(
        DEST / f"{resolution}_matched_test_predictions.csv", index=False)
    delta = scores["RMSE"] - project["RMSE"]
    library = dict(resolution=resolution, split="test", model="FerriFuzz (matched)",
                   **(scores | config), delta_RMSE_MW=delta,
                   delta_RMSE_pct=100 * delta / project["RMSE"])
    return [project, library]


def report_section(groups, persian, *, native=False):
    """Render the matched comparison or the native validation winners."""
    lines = ([
        r"\clearpage\section{مقایسهٔ هم‌شرط با \en{FerriFuzz}}",
        r"هر دو مدل از مرتبه، تعداد مجموعه، مرکزها، پهناها و برچسب‌های "
        r"یکسان مدل منتخب پروژه استفاده می‌کنند. مدل‌ها روی آموزش رسمی برازش شدند "
        r"و بر روی زمان‌های هدف مشترک با تاریخچهٔ واقعی پیش‌بینی یک‌گام‌جلو دادند. "
        r"یادگیری قواعد و پیش‌بینی \en{FerriFuzz 0.2.1} طبق روش خود کتابخانه انجام شدند.",
    ] if persian else [
        r"\clearpage\section{FerriFuzz with shared labels and centers}",
        r"Both models use the selected project's order, partition count, centers, "
        r"widths and fuzzy labels. Fits use the official training data. One-step forecasts "
        r"use observed histories and identical test timestamps. FerriFuzz 0.2.1 learns "
        r"and applies its own rules.",
    ])
    if native:
        lines = ([
            r"\clearpage\subsection{بهترین تنظیم بومی \en{FerriFuzz} در شبکهٔ آزمایش}",
            r"برای هر سری، \en{FerriFuzz 0.2.1} با افراز \en{Equal-Width} و "
            r"توابع عضویت مثلثی با پهنای ثابت روی ۴۲ ترکیب تنظیم شد. کمترین "
            r"\en{RMSE} اعتبارسنجی برنده را تعیین کرد. مدل منتخب کتابخانه پس از "
            r"برازش روی کل آموزش رسمی، روی همان زمان‌های تست با مدل دستی منتخب پروژه "
            r"مقایسه شد.",
        ] if persian else [
            r"\clearpage\subsection{FerriFuzz with its own validation search}",
            r"For each resolution, FerriFuzz 0.2.1 searched 42 configurations using "
            r"Equal-Width partitions and fixed-width triangular membership functions. "
            r"The lowest validation RMSE selected the winner. After refitting on all "
            r"official training data, it was compared with the project's selected "
            r"from-scratch model on the same test timestamps.",
        ])
    en = (lambda value: r"\en{" + str(value) + "}") if persian else str
    for project, library in groups:
        res = project["resolution"]
        title = {"hourly": "ساعتی", "daily": "روزانه"}[res] if persian else res.title()
        tag = f"tab:ferrifuzz:{'native' if native else 'matched'}:{res}"
        caption = f"مقایسهٔ مدل‌ها روی تست {title}" if persian else f"{title} test comparison"
        if persian:
            caption += " با تنظیم مستقل" if native else " با برچسب‌های یکسان"
            caption += " و تابع مثلثی"
        else:
            caption += " with independent tuning" if native else " with identical labels"
            caption += " and triangular membership"
        lines += [
            (rf"جدول~\ref{{{tag}}} مقایسهٔ تست {title} را نشان می‌دهد." if persian
             else rf"Table~\ref{{{tag}}} compares the {res} test scores."),
            r"\begin{resulttable}", rf"\caption{{{caption}}}\label{{{tag}}}\par\smallskip",
            r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.2}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccccc@{}}\toprule",
            " & ".join((["مدل", "افراز", "پهنا"] if persian
                        else ["Model", "Partition", "Width"])
                       + [en(x) for x in ("k", "n", "$R^2$", "RMSE", "MAE", r"MAPE (\%)", r"FB (\%)")]) + r"\\\midrule",
        ]
        for row in (project, library):
            name = ("مدل پروژه" if persian else "Project") if row is project else en("FerriFuzz")
            settings = []
            for key in ("partition", "width", "k", "n"):
                value = str(row[key])
                if row[key] != project[key]:
                    value = r"\textbf{" + value + "}"
                settings.append(en(value))
            model = [name, *settings]
            values = [f'{row["R2"]:.4f}']
            values += [f"{row[key]:.2f}" for key in ("RMSE", "MAE", "MAPE", "fallback_pct")]
            lines.append(" & ".join([*model, *map(en, values)]) + r"\\")
        lines += [r"\bottomrule\end{tabular*}\end{resulttable}"]
        if native:
            p_val = en(f'{project["validation_RMSE"]:.2f}')
            f_val = en(f'{library["validation_RMSE"]:.2f}')
            lines.append(
                f"خطای اعتبارسنجی مدل دستی {p_val} و مدل منتخب کتابخانه "
                f"{f_val} مگاوات بود." if persian else
                f"Validation RMSE was {p_val} MW for the from-scratch model and "
                f"{f_val} MW for the native FerriFuzz winner."
            )
        delta, pct = library["delta_RMSE_MW"], library["delta_RMSE_pct"]
        winner = "FerriFuzz" if delta < 0 else "Project"
        direction = "lower" if delta < 0 else "higher"
        other = [key for key, sign in (("MAE", 1), ("MAPE", 1), ("R2", -1))
                 if sign * (library[key] - project[key]) * delta < 0]
        fallback_diff = library["fallback_pct"] - project["fallback_pct"]
        if persian:
            comparison = "کمتر" if delta < 0 else "بیشتر"
            lines.append(rf"\en{{RMSE}} مدل \en{{FerriFuzz}} به اندازهٔ {en(f'{abs(delta):.2f}')} مگاوات "
                         rf"({en(f'{abs(pct):.2f}')} درصد) از مدل پروژه {comparison} بود.")
            if other:
                lines.append("جهت مقایسه در این معیارها متفاوت بود: " + en(" / ".join(other)) + ".")
            if fallback_diff * delta < 0:
                direction_fa = "کمتر" if fallback_diff < 0 else "بیشتر"
                lines.append(f"نرخ نبود قاعده برای کتابخانه {en(f'{abs(fallback_diff):.2f}')} واحد درصد "
                             f"{direction_fa} بود.")
        else:
            lines.append(f"{winner} had lower RMSE. FerriFuzz RMSE was {abs(delta):.2f} MW "
                         rf"({abs(pct):.2f}\%) {direction} relative to the project model.")
            if other:
                lines.append("The ranking differed for " + ", ".join(other) + ".")
            if fallback_diff * delta < 0:
                direction_en = "lower" if fallback_diff < 0 else "higher"
                lines.append(f"The FerriFuzz missing-rule rate was {abs(fallback_diff):.2f} percentage "
                             f"points {direction_en}.")
    if native:
        lines.append(
            r"\en{RMSE} و \en{MAE} بر حسب مگاوات و \en{MAPE} و \en{FB} به درصد هستند. "
            r"این جدول‌ها عملکرد مدل‌های منتخب را با هم مقایسه می‌کنند. "
            r"در کنار شیوهٔ وزن‌دهی و عقب‌گرد، در سری ساعتی افراز و مرتبه فرق دارند "
            r"و در سری روزانه پهنای مثلث فرق دارد."
            if persian else
            r"RMSE and MAE are in MW. MAPE and FB are percentages. These tables "
            r"compare the selected configurations. In addition to center weighting and "
            r"fallback, the hourly models differ in partitioning and order, and the daily "
            r"models differ in triangle width."
        )
        return "\n\n".join(lines) + "\n"
    lines.append(
        r"\en{RMSE} و \en{MAE} بر حسب مگاوات و \en{MAPE} و \en{FB} به درصد هستند. "
        r"\en{FB} نبود قاعده در مرتبهٔ اصلی را می‌شمارد. مدل پروژه میانگین مراکز با وزن "
        r"فراوانی و عقب‌گرد به مراتب پایین‌تر دارد. کتابخانه میانگین بدون وزنِ پیامدهای "
        r"متمایز را می‌گیرد و در نبود قاعده مستقیم مرکز آخرین برچسب را برمی‌گرداند. "
        r"پنجره‌های بدون قاعده برای هر دو مدل دقیقاً یکسان بودند. این مقایسه اثر "
        r"مشترک وزن‌دهی مراکز و روش عقب‌گرد را نشان می‌دهد."
        if persian else
        r"RMSE and MAE are in MW. MAPE and FB are percentages. FB counts windows missing "
        r"a rule at the requested order. The project weights consequent centers by frequency "
        r"and searches shorter suffixes. FerriFuzz averages distinct consequent centers without "
        r"frequency weights and immediately returns the last label's center if no rule matches. "
        r"The same windows lacked a full-order rule in both models. The comparison "
        r"measures the joint effect of center weighting and fallback."
    )
    return "\n\n".join(lines) + "\n"


def main():
    model_class = ferrifuzz_api()
    DEST.mkdir(parents=True, exist_ok=True)
    selections = {r: validation(model_class, r) for r in RESOLUTIONS}
    (DEST / "selection.json").write_text(json.dumps({
        "library": "ferrifuzz", "version": LIBRARY_VERSION,
        "tie_break": "Validation RMSE, MAE (both rounded to 9 decimals), k, n",
        "winner_by_resolution": {r: selection[-1] for r, selection in selections.items()},
    }, indent=2), encoding="utf-8")
    groups = [official(model_class, r, selections[r]) for r in RESOLUTIONS]
    matched = [matched_comparison(model_class, r, selections[r], group[0])
               for r, group in zip(RESOLUTIONS, groups)]
    pd.DataFrame(row for group in matched for row in group).to_csv(
        DEST / "matched_test_comparison.csv", index=False)
    summary = pd.DataFrame(row for group in groups for row in group)
    summary.to_csv(DEST / "test_comparison.csv", index=False)
    for name, persian in (("ferrifuzz_fa.tex", True), ("ferrifuzz_en.tex", False)):
        (ROOT / "report" / name).write_text(
            report_section(matched, persian) + "\n" + report_section(groups, persian, native=True),
            encoding="utf-8")
    print(summary[["resolution", "model", "k", "n", "RMSE", "fallback_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
