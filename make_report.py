"""Generate Persian LaTeX tables and scientific figures from experiment outputs."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fts_experiment import ROOT, OUT, ORDERS, PARTITIONS, Config, Partition

REPORT = ROOT / "report"
GENERATED = REPORT / "generated"
FIGURES = REPORT / "figures"
STAGES = {
    "baseline": "خط پایهٔ تنظیم‌شده",
    "partition": "پارتیشن‌بندی",
    "shape": "شکل عضویت",
    "width": "عرض مثلث",
    "combined_fixed": "ترکیب با تنظیم پایه",
    "combined_tuned": "ترکیب بازتنظیم‌شده",
}
SUMMARY_STAGES = STAGES | {
    "partition": "افراز منتخب", "shape": "شکل منتخب", "width": "پهنای منتخب",
}
SPLITS = {"validation": "اعتبارسنجی", "test": "تست"}
METRICS = ["R2", "RMSE", "MAE", "MAPE", "fallback_pct"]


def en(value):
    return r"\en{" + str(value).replace("_", r"\_").replace("%", r"\%") + "}"


def number(value, decimals=2):
    return en(f"{value:.{decimals}f}") if pd.notna(value) else "—"


def table(title, tag, headings, rows, compact=False):
    lines = [r"\begin{resulttable}",
             rf"\caption{{{title}}}\label{{tab:{tag}}}\par\smallskip",
             r"\begin{tabular}{@{}r" + "c"*(len(headings)-1) + "@{}}",
             r"\toprule", " & ".join(headings) + r"\\", r"\midrule"]
    if compact:
        lines.insert(2, r"\setlength{\tabcolsep}{2.5pt}"
                        r"\renewcommand{\arraystretch}{1.2}")
    lines += [" & ".join(r) + r"\\" for r in rows]
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{resulttable}"])


def scores(row):
    return [number(row[m], 4 if m == "R2" else 2) for m in METRICS]


def table_scores(frame, title, tag, summary=False):
    headings = ["افراز", "شکل", "پهنای مثلث", en("k"), en("n"), en("R2"), en("RMSE"),
                en("MAE"), en("MAPE"), en("FB")]
    if summary:
        headings = ["مرحله"] + headings + [en(r"$\Delta$ MW"), en(r"$\Delta$%")]
    rows = []
    for _, row in frame.iterrows():
        partition = en(row.partition)
        width = en(row.width) if row["shape"] == "Triangular" else "—"
        values = [partition, en(row["shape"]), width, en(row.k), en(row.n), *scores(row)]
        if summary:
            values = [SUMMARY_STAGES[row.stage]] + values
        elif row.selected_on_validation:
            values[0] += r"\(\star\)"
        if summary:
            values += [en(f"{row[m]:+.2f}") for m in ("delta_RMSE_MW", "delta_RMSE_pct")]
        rows.append(values)
    return table(title, tag, headings, rows, compact=True)


def change(a, b):
    parts = []
    for metric, label in zip(METRICS, ("R2", "RMSE", "MAE", "MAPE", "Fallback")):
        delta = b[metric] - a[metric]
        if abs(delta) >= .00005:
            unit = " مگاوات" if metric in ("RMSE", "MAE") else (
                " واحد درصد" if metric in ("MAPE", "fallback_pct") else "")
            parts.append(en(label) + " " + number(abs(delta), 4 if metric == "R2" else 2) +
                         unit + (" کاهش" if delta < 0 else " افزایش"))
    return "، ".join(parts) if parts else "هر پنج مقدار در دقت گزارش یکسان‌اند"


def direction(a, b):
    d = b.RMSE - a.RMSE
    return 0 if abs(d) < 1e-8 else (1 if d > 0 else -1)


def figure(file, caption, tag):
    return "\n".join([rf"شکل~\ref{{fig:{tag}}} {caption} را نشان می‌دهد.",
                      r"\begin{figure}[!htbp]\centering",
                      rf"\includegraphics[width=.94\linewidth]{{figures/{file}.png}}",
                      rf"\caption{{{caption}}}\label{{fig:{tag}}}\end{{figure}}"])


def plots(res, data, path, chosen):
    prediction = pd.read_csv(path / "test_predictions.csv", parse_dates=["datetime"])
    periods = [("predictions", prediction)]
    if res == "hourly":
        periods.append(("zoom", prediction.iloc[:14*24]))
    for tag, df in periods:
        fig, ax = plt.subplots(figsize=(10, 3.1), layout="constrained")
        for col, label in [("actual_MW", "Actual"), ("predicted_MW", "Selected FTS")]:
            ax.plot(df.datetime, df[col], label=label, linewidth=.85)
        ax.set(ylabel="Load (MW)", xlabel="Time (UTC)")
        ax.legend()
        fig.savefig(FIGURES / f"{res}_{tag}.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, (stage, split) in zip(axes.flat,
                                 [(a,b) for a in ("baseline","combined_tuned") for b in SPLITS]):
        subset = data[(data.stage == stage) & (data.split == split)]
        grid = subset.pivot(index="k", columns="n", values="RMSE").loc[list(ORDERS),list(PARTITIONS)]
        im = ax.imshow(grid, aspect="auto", cmap="viridis_r")
        ax.set_xticks(range(len(PARTITIONS)), PARTITIONS)
        ax.set_yticks(range(len(ORDERS)), ORDERS)
        ax.set(xlabel="n", ylabel="k", title=f"{stage.replace('_tuned','').title()} / {split}")
        for i, j in np.ndindex(grid.shape):
            v = grid.iloc[i,j]
            fraction = (v-grid.to_numpy().min()) / max(np.ptp(grid.to_numpy()), 1)
            ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                    color="black" if fraction < .40 else "white", fontsize=7)
        selected = subset[subset.selected_on_validation].iloc[0]
        ax.scatter(PARTITIONS.index(selected.n), ORDERS.index(selected.k), marker="s",
                   facecolors="none", edgecolors="#dc5038", s=180)
        fig.colorbar(im, ax=ax, label="RMSE (MW)")
    fig.savefig(FIGURES / f"{res}_grid.png", dpi=160)
    plt.close(fig)
    # Plot exactly the membership curves used by the final serialized model.
    model = Partition.__new__(Partition)
    model.config = Config(**chosen["config"])
    model.lo, model.hi = chosen["U"]
    for name in ("left", "right", "centers"):
        setattr(model, name, np.array(chosen[name]))
    xx = np.linspace(model.lo, model.hi, 2200)
    fig, ax = plt.subplots(figsize=(10, 3.1), layout="constrained")
    ax.plot(xx, model.membership(xx), linewidth=1)
    ax.set(xlabel="Load (MW)", ylabel="Membership", ylim=(-.02, 1.04))
    fig.savefig(FIGURES / f"{res}_membership.png", dpi=160)
    plt.close(fig)


def resolution_report(res):
    path = OUT / res
    data = pd.read_csv(path / "experiments.csv")
    summary = pd.read_csv(path / "summary_six.csv")
    labels = pd.read_csv(path / "width_labels.csv")
    windows = pd.read_csv(path / "width_windows.csv")
    agreement = pd.read_csv(path / "shape_agreement.csv")
    chosen = json.loads((path / "selected_model.json").read_text())
    plots(res, data, path, chosen)
    persian = "ساعتی" if res == "hourly" else "روزانه"
    lines = [rf"\section{{نتایج سری {persian}}}"]

    def sel(stage, split):
        return data[(data.stage == stage) & (data.split == split) &
                    data.selected_on_validation].iloc[0]

    for split, fa in SPLITS.items():
        row = sel("baseline", split)
        lines.append(f"در {fa}، برازش روی {en(row.fit_count)} مشاهده از "
                     f"{en(row.fit_start)} تا {en(row.fit_end)} انجام شد. بازهٔ هدف "
                     f"{en(row.target_start)} تا {en(row.target_end)} با {en(row.target_count)} مشاهده بود.")
    lines.append(r"\(\star\) سطر منتخب اعتبارسنجی را نشان می‌دهد. "
                 r"خط تیره در ستون پهنا یعنی پهنای مثلث برای آن شکل کاربرد ندارد. "
                 r"\en{FB} نرخ نبود قاعده در مرتبهٔ اصلی است. "
                 r"تغییر با علامت مثبت به معنی افزایش خطاست.")
    for stage, name in STAGES.items():
        for split, fa in SPLITS.items():
            subset = data[(data.stage == stage) & (data.split == split)]
            if stage in ("baseline", "combined_tuned"):
                subset = subset[subset.selected_on_validation]
            tag = f"{res}:{stage}:{split}"
            lines += [rf"جدول~\ref{{tab:{tag}}} نتیجهٔ {fa} برای {name} را نشان می‌دهد.",
                      table_scores(subset, f"{name} در {fa}، سری {persian}", tag)]
        if stage == "baseline":
            lines.append("جدول کامل هر ۴۲ ترکیب در پیوست CSV آمده است. "
                         rf"نقشهٔ شبکه در شکل~\ref{{fig:{res}:grid}} دیده می‌شود.")
            continue
        ref_stage = "combined_fixed" if stage == "combined_tuned" else "baseline"
        pairs = [(sel(ref_stage, s), sel(stage, s)) for s in SPLITS]
        lines.append("در مقایسه با " + STAGES[ref_stage] + "، در اعتبارسنجی " +
                     change(*pairs[0]) + " و در تست " + change(*pairs[1]) + ". "
                     + ("جهت تغییر خطا در دو بازه یکسان بود." if
                        direction(*pairs[0]) == direction(*pairs[1]) else
                        "جهت یا وجود تغییر خطا در تست با اعتبارسنجی فرق داشت."))
        if stage == "shape":
            totals = agreement[["fit_changed", "target_changed"]].sum()
            lines.append(f"جمع اختلاف برچسب میان شش زوج شکل در هر دو برازش "
                         f"{en(totals.fit_changed)} و در دو بازهٔ هدف {en(totals.target_changed)} بود.")
        if stage == "width":
            for split, fa in SPLITS.items():
                sub = data[(data.stage == "width") & (data.split == split)].set_index("width")
                lines.append(f"اثر عرض داده‌محور در {fa} نسبت به ثابت شامل "
                             + change(sub.loc["Fixed"], sub.loc["Data-based"]) + " بود.")
    for split, fa in SPLITS.items():
        tag = f"{res}:summary:{split}"
        lines += [rf"جدول~\ref{{tab:{tag}}} شش انتخاب اعتبارسنجی را در {fa} کنار هم قرار می‌دهد.",
                  table_scores(summary[summary.split == split], f"جمع‌بندی شش مرحله در {fa}", tag, True)]
        lines.append("تفاوت تنظیم مجدد با حالت ثابت در این سری شامل " +
                     change(sel("combined_fixed", split), sel("combined_tuned", split)) + " بود.")
    for split, fa in SPLITS.items():
        sub = data[data.stage.str.startswith("ablation_fixed") & (data.split == split)]
        if not sub.empty:
            tag = f"{res}:ablation:{split}"
            ref = sel("combined_fixed", split)
            sub = pd.concat([ref.to_frame().T, sub]).drop_duplicates(["partition", "shape", "width"])
            lines += [rf"در جدول~\ref{{tab:{tag}}} هر جزء تغییرکرده جداگانه به مقدار پایه برگردانده شد.",
                      table_scores(sub, f"حذف مؤلفه در {fa} با مرتبه و تعداد مجموعهٔ ثابت", tag),
                      "نتیجهٔ بازگشت به پایه شامل " + change(ref, sel("baseline", split)) + " بود."]
    lines.append(r"\subsection{مقایسهٔ \en{FOFTS} و \en{HOFTS}}")
    for split, fa in SPLITS.items():
        tag = f"{res}:order:{split}"
        sub = data[data.stage.isin(["baseline_fofts", "baseline_hofts"]) &
                   (data.split == split) & data.selected_on_validation]
        lines += [rf"جدول~\ref{{tab:{tag}}} مقایسهٔ بهترین دو خانوادهٔ خط پایه در {fa} است.",
                  table_scores(sub, f"بهترین مرتبهٔ اول و بالاتر در {fa}", tag)]
        lo, hi = (sel(f"baseline_{order}", split) for order in ("fofts", "hofts"))
        lines.append("تغییر با مرتبهٔ بالاتر شامل " + change(lo, hi) + " بود.")
    lines.append(r"\subsection{تشخیص اثر عرض داده‌محور}")
    for split, fa in SPLITS.items():
        sub = labels[labels.split == split]
        tag = f"{res}:labels:{split}"
        rows = [[en(r.interval), en(r["count"]), en(r.changed),
                 number(100*r.changed/r["count"] if r["count"] else np.nan),
                 en(r.fixed_zero), en(r.adaptive_zero)] for _, r in sub.iterrows()]
        lines += [rf"جدول~\ref{{tab:{tag}}} تغییر برچسب و پوشش را در {fa} بر حسب بازهٔ بار نشان می‌دهد.",
                  table(f"برچسب و پوشش در {fa}", tag,
                        ["بازهٔ بار", "تعداد", "تغییر", "درصد", "صفر ثابت", "صفر داده‌محور"], rows)]
        tag = f"{res}:windows:{split}"
        group_names = ["هردو قاعده داشتند", "فقط ثابت عقب‌گرد کرد",
                       "فقط داده‌محور عقب‌گرد کرد", "هردو عقب‌گرد کردند"]
        rows = [[g, en(r["count"]), number(r.fixed_RMSE), number(r.adaptive_RMSE)]
                for g, (_,r) in zip(group_names, windows[windows.split == split].iterrows())]
        lines += [rf"جدول~\ref{{tab:{tag}}} خطا را روی همان پنجره‌ها در {fa} مقایسه می‌کند.",
                  table(f"خطای پنجره‌ها در {fa}، بر حسب مگاوات", tag,
                        ["وضعیت قاعدهٔ اصلی", "تعداد", "عرض ثابت", "عرض داده‌محور"], rows)]
    lines.append("تفاوت خطای گروهی حتی در پنجره‌های دارای قاعده در هر دو مدل می‌تواند "
                 "با تغییر برچسب ورودی یا تغییر فراوانی پیامدهای یادگرفته‌شده سازگار باشد. "
                 "تعداد عضویت‌های صفر و نرخ عقب‌گرد اندازه‌گیری شده‌اند. "
                 "این گروه‌بندی اثر علّی هریک را جداگانه تخمین نمی‌زند.")
    if res == "daily":
        lines.append("در تست روزانه، افزایش خطا هم در ۱۶۹ پنجره‌ای دیده شد که هر دو مدل "
                     "قاعده داشتند و هم در چهار پنجره‌ای که فقط مدل داده‌محور عقب‌گرد کرد. "
                     "تنها یک مقدار داخل بازه همهٔ عضویت‌ها را صفر کرد. "
                     "بنابراین افت همراه با تغییر قواعد و پوشش مشاهده شد.")
    else:
        lines.append("در اعتبارسنجی ساعتی هیچ مقدار داخل بازه همهٔ عضویت‌ها را صفر نکرد. "
                     "تغییرهای برچسب در سه بازهٔ بالایی بار دیده شدند. خطای داده‌محور "
                     "در گروهی که هر دو مدل عقب‌گرد کردند افزایش یافت.")
    lines += [figure(f"{res}_predictions", "بار واقعی و پیش‌بینی مدل منتخب در تست", f"{res}:pred"),
              figure(f"{res}_grid", "نقشهٔ خطای شبکه و انتخاب اعتبارسنجی با کادر قرمز", f"{res}:grid"),
              figure(f"{res}_membership", "توابع عضویت مدل منتخب پس از برازش مجدد", f"{res}:mf")]
    if res == "hourly":
        lines.append(figure(f"{res}_zoom", "نمای دو هفتهٔ نخست تست ساعتی", f"{res}:zoom"))
    lines.append(r"\clearpage")
    (GENERATED / f"{res}.tex").write_text("\n\n".join(lines), encoding="utf-8")
    v, t = (sel("final", split) for split in SPLITS)
    vb, tb = (sel("baseline", split) for split in SPLITS)
    description = (f"مدل منتخب {persian} از {en(v.partition)} و {en(v['shape'])} "
                   f"با عرض {en(v.width)} و {en(f'k={v.k}, n={v.n}')} استفاده کرد. "
                   f"خطای اعتبارسنجی از {number(vb.RMSE)} به {number(v.RMSE)} و "
                   f"خطای تست از {number(tb.RMSE)} به {number(t.RMSE)} مگاوات رسید.")
    return description


if __name__ == "__main__":
    for folder in (GENERATED, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
    descriptions = [resolution_report(res) for res in ("hourly", "daily")]
    (GENERATED / "overview.tex").write_text("\n\n".join(descriptions), encoding="utf-8")
    conclusion = ("در هیچ‌یک از دو سری بازتنظیم شبکه، تنظیم مدل ترکیبیِ انتخاب‌شده "
                  "را عوض نکرد. بهبود اعتبارسنجی هر دو مدل ترکیبی در تست تکرار نشد. "
                  "بررسی حذف مؤلفه در این اجرا مستقیماً پارتیشن ساعتی و عرض روزانه را می‌سنجد.")
    (GENERATED / "conclusion.tex").write_text(conclusion, encoding="utf-8")
