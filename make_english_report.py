"""Generate the English report's tables and analysis from the frozen experiment CSVs."""
from pathlib import Path

import pandas as pd

from make_report import METRICS, OUT, REPORT, direction, table

GENERATED = REPORT / "generated_english"
STAGES = {
    "baseline": "Tuned baseline",
    "partition": "Partitioning",
    "shape": "Membership shape",
    "width": "Triangle width",
    "combined_fixed": "Combined at baseline settings",
    "combined_tuned": "Retuned combined",
}
SUMMARY_STAGES = STAGES | {
    "partition": "Best partition", "shape": "Best shape", "width": "Best width",
    "combined_fixed": "Combined (fixed)",
}
SPLITS = {"validation": "Validation", "test": "Test"}
SCORE_HEADINGS = [r"$R^2$", "RMSE", "MAE", "MAPE", "FB"]


def fmt(value, digits=2):
    return f"{value:.{digits}f}" if pd.notna(value) else "---"


def score_table(frame, title, tag, summary=False):
    headings = ["Partition", "Shape", "Width", "$k$", "$n$", *SCORE_HEADINGS]
    if summary:
        headings = ["Stage"] + headings + [r"$\Delta$ MW", r"$\Delta\%$"]
    rows = []
    for _, row in frame.iterrows():
        width = row.width if row["shape"] == "Triangular" else "---"
        partition = row.partition
        if not summary and row.selected_on_validation:
            partition += r"\(\star\)"
        scores = [fmt(row[m], 4 if m == "R2" else 2) for m in METRICS]
        values = [partition, row["shape"], width, str(row.k), str(row.n), *scores]
        if summary:
            values = [SUMMARY_STAGES[row.stage]] + values
            values.extend(f"{row[m]:+.2f}" for m in ("delta_RMSE_MW", "delta_RMSE_pct"))
        rows.append(values)
    return table(title, tag, headings, rows, compact=True)


def change(reference, row):
    changes = []
    for metric, name, unit in zip(
        METRICS, SCORE_HEADINGS, ("", " MW", " MW", " pp", " pp")
    ):
        decimals = 4 if metric == "R2" else 2
        delta = round(row[metric] - reference[metric], decimals)
        if delta:
            changes.append(f"{name} {delta:+.{decimals}f}{unit}")
    return ", ".join(changes) if changes else "all reported metrics unchanged"


def plot(res, kind, description, width=".91"):
    file = f"{res}_{kind}"
    return "\n".join([
        rf"Figure~\ref{{fig:{file}}} shows {description[0].lower() + description[1:]}.",
        r"\begin{figure}[!htbp]\centering",
        rf"\includegraphics[width={width}\linewidth]{{figures/{file}.png}}",
        rf"\caption{{{description}.}}\label{{fig:{file}}}\end{{figure}}",
    ])


def read(path: Path, stem: str):
    return pd.read_csv(path / f"{stem}.csv")


def resolution_report(res):
    path = OUT / res
    data = read(path, "experiments")
    summary = read(path, "summary_six")
    labels = read(path, "width_labels")
    windows = read(path, "width_windows")
    agreement = read(path, "shape_agreement")
    noun = res.title()
    lines = [rf"\subsection{{{noun} series}}"]

    def select(stage, split):
        return data.loc[(data.stage == stage) & (data.split == split) &
                        data.selected_on_validation].iloc[0]

    for split, label in SPLITS.items():
        row = select("baseline", split)
        lines.append(
            f"{label} fit used {row.fit_count:,} observations from {row.fit_start} to "
            f"{row.fit_end}. The target period contains {row.target_count:,} observations "
            f"from {row.target_start} to {row.target_end}."
        )

    for stage, name in STAGES.items():
        for split, label in SPLITS.items():
            subset = data.loc[(data.stage == stage) & (data.split == split)]
            tag = f"{res}:{stage}:{split}"
            if stage in ("baseline", "combined_tuned"):
                subset = subset.loc[subset.selected_on_validation]
            lines += [rf"Table~\ref{{tab:{tag}}} reports {name.lower()} on {split}.",
                      score_table(subset, f"{noun} {name.lower()} on {split}.", tag)]
        if stage == "baseline":
            lines.append(rf"The complete grids are in the appendix CSVs and Figure~\ref{{fig:{res}_grid}}.")
            continue
        ref_stage = "combined_fixed" if stage == "combined_tuned" else "baseline"
        pairs = [(select(ref_stage, s), select(stage, s)) for s in SPLITS]
        transfer = ("The direction of the RMSE change was consistent across splits."
                    if direction(*pairs[0]) == direction(*pairs[1]) else
                    "The direction or presence of the RMSE change differed on test.")
        lines.append(f"Relative to the {STAGES[ref_stage].lower()}, the selected option had "
                     f"{change(*pairs[0])} on validation and {change(*pairs[1])} on test. {transfer}")
        if stage == "shape":
            total = agreement[["fit_changed", "target_changed"]].sum()
            lines.append(f"Across the six shape pairs and two fits, there were "
                         f"{total.fit_changed} training-label differences and "
                         f"{total.target_changed} target-label differences. Equal crisp "
                         "labels give equal rules and scores under this inference procedure.")
        if stage == "width":
            for split in SPLITS:
                options = data.loc[(data.stage == stage) & (data.split == split)].set_index("width")
                lines.append(f"On {split}, data-based width versus fixed width gave "
                             f"{change(options.loc['Fixed'], options.loc['Data-based'])}.")

    for split, label in SPLITS.items():
        tag = f"{res}:summary:{split}"
        lines += [rf"Table~\ref{{tab:{tag}}} summarizes the six stages on {split}.",
                  score_table(summary.loc[summary.split == split],
                              f"{noun} six-stage summary on {split}.", tag, summary=True)]
        lines.append(f"Retuning versus baseline settings gave "
                     f"{change(select('combined_fixed', split), select('combined_tuned', split))}.")

    lines.append(r"\subsubsection{Single-component ablation and forecast order}")
    for split in SPLITS:
        ablation = data.loc[data.stage.str.startswith("ablation_fixed") & (data.split == split)]
        if not ablation.empty:
            ref = select("combined_fixed", split)
            subset = pd.concat([ref.to_frame().T, ablation]).drop_duplicates(
                ["partition", "shape", "width"]
            )
            tag = f"{res}:ablation:{split}"
            lines += [rf"Table~\ref{{tab:{tag}}} restores each changed component to its baseline "
                      rf"value in turn at fixed \(k,n\) on {split}.",
                      score_table(subset, f"{noun} ablation on {split}.", tag),
                      f"Restoring the baseline gave {change(ref, select('baseline', split))}."]
    for split in SPLITS:
        tag = f"{res}:order:{split}"
        subset = data.loc[data.stage.isin(["baseline_fofts", "baseline_hofts"]) &
                          (data.split == split) & data.selected_on_validation]
        lines += [rf"Table~\ref{{tab:{tag}}} compares tuned first- and higher-order baseline "
                  f"models on {split}.",
                  score_table(subset, f"{noun} FOFTS and HOFTS on {split}.", tag)]
        first, higher = (select("baseline_" + stage, split) for stage in ("fofts", "hofts"))
        lines.append(f"HOFTS relative to FOFTS gave {change(first, higher)}.")

    lines.append(r"\subsubsection{Data-based width diagnostics}")
    for split in SPLITS:
        tag = f"{res}:labels:{split}"
        subset = labels.loc[labels.split == split]
        rows = [[r.interval, str(r["count"]), str(r.changed),
                 fmt(100*r.changed/r["count"]) if r["count"] else "---",
                 str(r.fixed_zero), str(r.adaptive_zero)] for _, r in subset.iterrows()]
        lines += [rf"Table~\ref{{tab:{tag}}} counts changed labels and zero-membership "
                  f"observations on {split}.",
                  table(f"{noun} coverage and label changes on {split}.", tag,
                        ["Load (MW)", "Count", "Changed", r"Changed (\%)",
                         "Fixed zero", "Data-based zero"], rows)]
        tag = f"{res}:windows:{split}"
        subset = windows.loc[windows.split == split]
        rows = [[r.group, str(r["count"]), fmt(r.fixed_RMSE), fmt(r.adaptive_RMSE)]
                for _, r in subset.iterrows()]
        lines += [rf"Table~\ref{{tab:{tag}}} compares RMSE on the same {split} windows "
                  "under both width choices.",
                  table(f"{noun} matched and fallback window RMSE on {split} (MW).", tag,
                        ["Requested-order rule", "Count", "Fixed RMSE", "Data-based RMSE"], rows)]
        both = subset.loc[subset.group == "Both matched"].iloc[0]
        total = labels.loc[(labels.split == split) & (labels.interval == "All")].iloc[0]
        lines.append(f"On {split}, {total.changed} of {total['count']:,} labels changed and "
                     f"{total.adaptive_zero} in-universe observations had zero membership in "
                     f"all data-based sets. Among the {both['count']:,} windows with a rule "
                     f"for both models, RMSE moved from {fmt(both.fixed_RMSE)} to "
                     f"{fmt(both.adaptive_RMSE)} MW.")
    lines.append("The grouped errors can reflect changes to input labels and learned "
                 "consequent frequencies. The window groups give descriptive evidence, "
                 "with few observations in some groups.")
    lines += [
        plot(res, "predictions", f"{noun} actual load and selected-model predictions on test"),
        plot(res, "grid", f"{noun} validation and test grids with the frozen choices outlined in red"),
        plot(res, "membership", f"{noun} membership functions of the selected model refitted on full training"),
    ]
    if res == "hourly":
        lines.append(plot(res, "zoom", "First two weeks of hourly test forecasts"))
    lines.append(r"\clearpage")
    (GENERATED / f"{res}.tex").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    vb, tb = (select("baseline", split) for split in SPLITS)
    v, t = (select("final", split) for split in SPLITS)
    width = f", {v.width.lower()} width" if v["shape"] == "Triangular" else ""
    return (f"The {res} validation-selected model used {v.partition}, "
            f"{v['shape'].lower()}{width}, and $k={v.k}, n={v.n}$. "
            f"RMSE changed from {vb.RMSE:.2f} to {v.RMSE:.2f} MW on validation "
            f"and from {tb.RMSE:.2f} to {t.RMSE:.2f} MW on test.")


if __name__ == "__main__":
    GENERATED.mkdir(parents=True, exist_ok=True)
    overview = [resolution_report(res) for res in ("hourly", "daily")]
    (GENERATED / "overview.tex").write_text("\n\n".join(overview) + "\n", encoding="utf-8")
    (GENERATED / "conclusion.tex").write_text(
        "HOFTS achieved lower test RMSE than validation-selected FOFTS for both "
        "resolutions. A combined change improved validation RMSE in each series, "
        "while both combined models had higher test RMSE than their respective "
        "baselines. Retuning preserved baseline settings in both combined models. "
        "The fixed-setting ablations isolate the hourly partition and the daily "
        "triangle width. The hourly series has many more training records and "
        "strong within-day structure. Daily aggregation leaves fewer records and "
        "more prominent weekday and weekend transitions.",
        encoding="utf-8",
    )
