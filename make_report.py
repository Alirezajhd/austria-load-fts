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



SPLITS = ("validation", "test")
METRICS = ("R2", "RMSE", "MAE", "MAPE", "fallback_pct")


class Results:
    """One set of numbers and page structure for both languages."""

    def __init__(self, res, fa):
        self.res, self.fa = res, fa
        self.path = OUT / res
        self.hour = res == "hourly"
        self.name = self.t(res.title(), "ساعتی" if self.hour else "روزانه")
        self.lines = []
        self.data = self.read("experiments")
        self.summary = self.read("summary_six")
        self.base = self.selected("baseline")
        self.final = self.selected("final")
        self.params = self.en(f"k={self.base.k}, n={self.base.n}")
        self.splits = [self.t("Validation", "اعتبارسنجی"), self.t("Test", "آزمون")]
        self.metrics = [self.en(x) for x in
                        (r"$R^2$", "RMSE", "MAE", r"MAPE (\%)", r"FB (\%)")]

    def read(self, stem):
        return pd.read_csv(self.path / (stem + ".csv"))

    def t(self, english, persian):
        return persian if self.fa else english

    def en(self, value):
        return self.t(str(value), r"\en{" + str(value) + "}")

    def num(self, x):
        return self.en(f"{x:.2f}")

    def say(self, english, persian):
        self.lines.append(self.t(english, persian))

    def heading(self, english, persian, page=False):
        self.lines.append((r"\clearpage" if page else "") + r"\subsection{" +
                          self.t(english, persian) + "}")

    def rows(self, stage, split):
        return self.data[(self.data.stage == stage) & (self.data.split == split)]

    def selected(self, stage, split="validation"):
        frame = self.rows(stage, split)
        return frame[frame.selected_on_validation].iloc[0]

    def scores(self, row):
        return [self.en(f"{row.R2:.4f}")] + [self.num(row[m]) for m in METRICS[1:]]

    def setting(self, row, field, selected=False, reference=None):
        """A bold value differs from the reference. A star records selection."""
        ref = self.base if reference is None else reference
        value = str(row[field])
        if row[field] != ref[field]:
            value = r"\textbf{" + value + "}"
        if selected:
            value += r"$^{\star}$"
        return self.en(value)

    def settings_line(self, tag):
        t, e, b = self.t, self.en, self.base
        shared = [self.name]
        if tag not in ("order", "grid", "audit"):
            shared.append(self.params)
        if tag.startswith("summary"):
            shared += [t("Bold = changed from baseline", "پررنگ یعنی تفاوت با پایه"),
                       t(r"$\star$ = choice at that stage", r"$\star$ یعنی انتخاب آن مرحله")]
        elif tag == "audit":
            shared.append(e(b["shape"]))
            shared.append(t("Bold = changed setting", "پررنگ یعنی تنظیم تغییرکرده"))
        else:
            if tag != "partition":
                shared.append(t("Partition", "افراز") + " " + e(b.partition))
            if tag != "shape":
                shared.append(t("Shape", "شکل") + " " + e(b["shape"]))
            if tag in ("labels", "windows"):
                shared.append(e(r"Fixed vs. \textbf{Data-based}"))
            elif tag == "shape":
                shared.append(t(r"Fixed scale $d$ (half height at $d/2$)",
                                r"مقیاس ثابت $d$ و نیمه‌ارتفاع در $d/2$"))
            elif tag == "partition":
                shared.append(t("Width by neighbor spacing", "پهنا بر اساس فاصلهٔ همسایه"))
            elif tag != "width":
                shared.append(t("Width", "پهنا") + " " + e(b.width))
        return r"\quad$\cdot$\quad ".join(shared) + r"\par\smallskip"

    def table(self, tag, title, heads, rows):
        ref = f"tab:{self.res}:{tag}"
        align = self.t("l", "r") + "c" * (len(heads)-1)
        self.lines += [r"\begin{resulttable}",
                       rf"\caption{{{title}}}\label{{{ref}}}\par\smallskip",
                       self.settings_line(tag),
                       r"\setlength{\tabcolsep}{1.6pt}" if tag.startswith("summary") else "",
                       r"\renewcommand{\arraystretch}{1.24}",
                       r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + align + r"@{}}",
                       r"\toprule " + " & ".join(heads) + r"\\\midrule"]
        for row in rows:
            if row is None:
                self.lines.append(r"\midrule")
            else:
                assert len(row) == len(heads)
                self.lines.append(" & ".join(row) + r"\\")
        self.lines.append(r"\bottomrule\end{tabular*}\end{resulttable}")
        return self.t("Table", "جدول") + rf"~\ref{{{ref}}}"

    def baseline(self):
        t, e, b = self.t, self.en, self.base
        self.lines.append(r"\clearpage\section{" + t(self.name + " forecasts", "نتایج سری " + self.name) + "}")
        self.heading("How much history should the baseline use?",
                     "برای مدل پایه چند مشاهدهٔ قبلی لازم است؟")
        self.say("We tested seven orders and six partition counts with equal spacing, triangular "
                 "membership and fixed width. FOFTS uses one lag (6 candidates). HOFTS uses "
                 "two or more (36 candidates). Each family contributes its validation winner.",
                 "در مدل پایه با مرکزهای هم‌فاصله و مثلث‌های با پهنای ثابت، هفت مرتبه و شش تعداد مجموعه را آزمودیم. "
                 "مدل مرتبهٔ اول یک مشاهدهٔ قبلی دارد و شش تنظیم ممکن داشت. مدل مرتبهٔ بالاتر از چند مشاهده "
                 "استفاده می‌کند و ۳۶ تنظیم داشت. از هر گروه تنظیم با کمترین خطای اعتبارسنجی را آوردیم.")
        rows = []
        for i,s in enumerate(SPLITS):
            if i:
                rows.append(None)
            for family in ("fofts","hofts"):
                r = self.selected("baseline_"+family,s)
                first = self.selected("baseline_fofts",s)
                rows.append([self.splits[i],e(family.upper()),
                             *[self.setting(r,key,reference=first) for key in ("k","n")],*self.scores(r)])
        ref = self.table("order", t("Best baseline in each order family", "بهترین تنظیم مدل پایه در هر گروه مرتبه"),
                         [t("Period","بازه"),t("Family","گروه"),e("k"),e("n"),*self.metrics],rows)
        a = self.selected("baseline_fofts","test")
        h = self.selected("baseline","test")
        self.say(f"In {ref}, HOFTS wins at {self.params}. Test RMSE falls from {a.RMSE:.2f} to "
                 f"{h.RMSE:.2f} MW and MAE falls too, despite {h.fallback_count} missing full-order "
                 f"rules in {h.target_count} forecasts. Each family could choose its own n.",
                 f"در {ref} مدل مرتبهٔ بالاتر با {self.params} برنده شد. خطای {e('RMSE')} آزمون از "
                 f"{self.num(a.RMSE)} به {self.num(h.RMSE)} مگاوات رسید و میانگین خطای مطلق هم کمتر شد، "
                 f"هرچند در {e(h.fallback_count)} مورد از {e(h.target_count)} پیش‌بینی، قاعدهٔ کامل پیدا نشد. "
                 "هر گروه تعداد مجموعه‌هایش را جداگانه انتخاب کرد.")
        self.heading("Which grid cells explain the choice?", "کدام خانهٔ شبکه انتخاب شد و چرا؟")
        d = self.rows("baseline","validation")
        rows = []
        for k,g in d.groupby("k"):
            rows.append([e(k),*[self.num(v) for v in g.sort_values("n").RMSE],self.num(g.RMSE.mean())])
        rows += [None,[t("Mean","میانگین"),*[self.num(v) for v in d.groupby("n").RMSE.mean()],self.num(d.RMSE.mean())]]
        i,j = list(ORDERS).index(b.k),list(PARTITIONS).index(b.n)+1
        rows[i][j] = r"\textbf{" + rows[i][j] + "}"
        ref = self.table("grid",t("Baseline validation RMSE (MW). Rows vary order and columns vary center count.",
                                  "خطای اعتبارسنجی مدل پایه به مگاوات، به تفکیک مرتبه و تعداد مرکز"),
                         [e("k"),*[e(f"n={n}") for n in PARTITIONS],t("Mean","میانگین")],rows)
        self.say(f"{ref} selects the lowest individual RMSE ({b.RMSE:.2f} MW). The margins average "
                 "across other settings. " + ("More centers improve the hourly mean throughout the grid."
                 if self.hour else "Beyond ten centers the daily mean rises. Shorter training histories leave fewer examples per pattern."),
                 f"در {ref} کمترین خطای یک خانه یعنی {self.num(b.RMSE)} مگاوات ملاک است. "
                 "میانگین هر سطر برای مقایسهٔ مرتبه‌ها و میانگین هر ستون برای مقایسهٔ تعداد مرکزهاست. " +
                 ("در دادهٔ ساعتی با افزایش تعداد مرکزها میانگین خطا پیوسته کاهش یافت." if self.hour else
                  "در سری روزانه از ده مرکز به بعد میانگین خطا بالا رفت. با دادهٔ کمتر ممکن است نمونه‌های هر الگو کم شوند."))
        self.heading("Reproducing the first test forecast", "کنترل اولین پیش‌بینی آزمون")
        from fts_experiment import load, Fit, Config
        x,y = [load(self.res,s).load_mw.to_numpy() for s in ("train","test")]
        model = Fit(x).partition(Config(b.k,b.n))
        p,u = model.predict(x,y[:1],b.k)
        self.say(f"Fit on {len(x):,} readings including validation. Use the last {b.k} observed loads "
                 f"to predict 1 January 2019 at 00:00. The baseline uses order {u[0]} and predicts "
                 f"{p[0]:.2f} MW. Actual load was {y[0]:.2f} MW. A forecast starting later scores a different sample.",
                 f"مدل پایه را روی کل {e(len(x))} مشاهدهٔ آموزش برازش کردیم. با {e(b.k)} مقدار آخر، برای نیمه‌شب "
                 f"اول ژانویهٔ ۲۰۱۹ قاعدهٔ مرتبهٔ {e(u[0])} مقدار {self.num(p[0])} مگاوات را پیش‌بینی کرد. "
                 f"بار واقعی {self.num(y[0])} بود. حذف ابتدای آزمون، مجموعهٔ نقاط ارزیابی را عوض می‌کند.")

    def components(self):
        t,e = self.t,self.en
        self.heading("Which single change helps?", "تغییر کدام جزء مفید بود؟",True)
        self.say(r"Each table varies one setting. Bold values differ from the baseline. A star ($\star$) "
                 "tracks the validation choice in both periods, even in a tie. RMSE and MAE are in MW.",
                 r"در هر جدول فقط یک تنظیم را تغییر دادیم. مقادیر پررنگ با پایه فرق دارند. ستاره ($\star$) "
                 "در هر دو بازه انتخاب اعتبارسنجی را حتی در صورت تساوی نشان می‌دهد.")
        for stage,head,caption in [
            ("partition",t("Centers","مرکزها"),t("Partitioning with triangles spanning adjacent centers","افراز با مثلث‌هایی تا مرکز همسایه")),
            ("shape",t("Shape","شکل"),t("Membership shape with equally spaced centers","شکل تابع عضویت با مرکزهای هم‌فاصله")),
            ("width",t("Width","پهنا"),t("Triangle width with equally spaced centers","پهنای مثلث با مرکزهای هم‌فاصله"))]:
            rows = []
            for i,s in enumerate(SPLITS):
                if i:
                    rows.append(None)
                for _,r in self.rows(stage,s).iterrows():
                    name = self.setting(r,stage,r.selected_on_validation)
                    rows.append([self.splits[i],name,*self.scores(r)])
            ref = self.table(stage,caption,[t("Period","بازه"),head,*self.metrics],rows)
            v = self.selected(stage)
            if stage == "partition":
                test = self.rows(stage,"test").sort_values("RMSE").iloc[0]
                self.say(f"In {ref}, {v.partition} wins validation ({v.RMSE:.2f} MW). "
                         f"{test.partition} has lower test RMSE ({test.RMSE:.2f} MW). We kept the validation choice.",
                         f"در {ref} روش {e(v.partition)} با {self.num(v.RMSE)} مگاوات برندهٔ اعتبارسنجی بود. "
                         f"در آزمون {e(test.partition)} با {self.num(test.RMSE)} کمترین خطا را داشت. انتخاب را تغییر ندادیم.")
            if stage == "shape":
                assert not self.read("shape_agreement")[["fit_changed","target_changed"]].values.any()
                self.say(f"All four shapes tie in {ref}. Membership degrees differ but the largest degree always "
                         "picks the same label. The rules and forecasts coincide. Triangular comes first in the tie order.",
                         f"در {ref} هر چهار شکل مساوی‌اند. درجه‌ها فرق دارند ولی برچسب بیشینه در تمام نمونه‌ها یکسان است. "
                         "در نتیجه قواعد و پیش‌بینی‌ها تغییر نکردند. طبق ترتیب رفع تساوی مثلثی انتخاب شد.")
            if stage == "width":
                self.say(f"In {ref}, {v.width.lower()} width minimizes validation RMSE and MAE. Both rankings reverse on test.",
                         f"در {ref} پهنای {e(v.width)} کمترین خطای اعتبارسنجی را در هر دو معیار "
                         f"{e('RMSE')} و {e('MAE')} داشت. در آزمون رتبهٔ دو گزینه در هر دو معیار برعکس شد.")

    def combined(self):
        e,t = self.en,self.t
        self.heading("Does combining the choices help?", "آیا ترکیب انتخاب‌ها بهتر شد؟",True)
        self.say(f"All six rows use triangular membership and {self.params}. Rows 2--4 each change "
                 "only the named component if its winner differs from the baseline. Row 5 combines "
                 "the three choices. Row 6 repeats the 42-cell search and recovers the same pair.",
                 f"تمام سطرها تابع مثلثی و {self.params} دارند. در سطرهای دوم تا چهارم فقط یک جزء می‌تواند "
                 "تغییر کند. سطر پنجم سه انتخاب را کنار هم قرار می‌دهد. در سطر ششم جست‌وجوی مجدد ۴۲ ترکیب "
                 "همان مرتبه و تعداد مرکز را برگرداند.")
        self.say(r"The last two columns measure the change in RMSE relative to the first row of the same table. Negative means "
                 r"less error. Differences use unrounded scores, so displayed subtraction can differ by 0.01.",
                 "دو ستون آخر تغییر خطا نسبت به سطر اول همان جدول را به مگاوات و درصد نشان می‌دهند. "
                 "عدد منفی یعنی کاهش خطا. تفریق پیش از گرد کردن انجام شده و ممکن است با تفریق اعداد جدول یک صدم فرق کند.")
        stages = t(["Baseline","Partition","Shape","Width","Combined","Retuned"],
                   ["پایه","افراز","شکل","پهنا","ترکیب","بازتنظیم"])
        for i,s in enumerate(SPLITS):
            rows = []
            for name,(_,r) in zip(stages,self.summary[self.summary.split==s].iterrows(),strict=True):
                assert (r.k,r.n,r["shape"]) == (self.base.k,self.base.n,"Triangular")
                settings = [self.setting(r,key,r.stage == key) for key in ("partition","shape","width")]
                rows.append([name,*settings,*self.scores(r),
                             *[e(f"{x:+.2f}") for x in (r.delta_RMSE_MW,r.delta_RMSE_pct)]])
            rows.insert(4,None)
            ref = self.table("summary"+s,self.splits[i]+t(" performance relative to baseline"," و تغییر خطا نسبت به پایه"),
                             [t("Stage","مرحله"),t("Partition","افراز"),t("Shape","شکل"),t("Width","پهنا"),*self.metrics,
                              e(r"$\Delta$ MW"),e(r"$\Delta\%$")],rows)
            r = self.selected("final",s)
            diff = r.RMSE-self.selected("baseline",s).RMSE
            self.say(f"In {ref}, " + (f"the combined model reduces RMSE by {abs(diff):.2f} MW and lowers MAE and MAPE."
                                    if i==0 else f"RMSE rises by {diff:.2f} MW. MAE and MAPE also rise and the baseline has higher $R^2$."),
                     f"در {ref} " + (f"ترکیب، خطا را {self.num(abs(diff))} مگاوات کم کرد و خطاهای مطلق و درصدی هم کاهش یافتند."
                                      if i==0 else f"خطا {self.num(diff)} مگاوات بیشتر شد. خطاهای مطلق و درصدی هم بالاتر رفتند و ضریب تعیین پایه بهتر بود."))
        self.heading("Which change explains the difference?", "با حذف کدام تغییر به پایه برمی‌گردیم؟")
        if self.hour:
            self.say("Only the center locations changed. Replacing it with equally spaced centers restores row 1. "
                     "The same triangle construction now spans different distances. On test, missing full-order "
                     "rules increase from 436 to 866, so many more forecasts use shorter histories. "
                     "The comparison cannot separate this from changes to the learned consequents.",
                     f"تنها تغییر، استفاده از روش خوشه‌بندی {e('K-Means')} بود. با بازگرداندن مرکزهای هم‌فاصله به سطر اول می‌رسیم. "
                     "قاعدهٔ ساخت مثلث ثابت ماند ولی فاصلهٔ همسایه‌ها تغییر کرد. در آزمون تعداد پنجره‌های بدون قاعدهٔ کامل "
                     "از ۴۳۶ به ۸۶۶ رسید. هم فراوانی عقب‌گرد و هم قواعد آموخته‌شده می‌توانند در اختلاف نقش داشته باشند.")
        else:
            self.say("Only the triangle width changed. Restoring fixed width recovers the baseline. "
                     "The data-based version misses fewer full-order rules on validation (6 versus 8) "
                     "but more on test (9 versus 8). The next comparison checks errors even when both rules exist.",
                     "فقط پهنای مثلث تغییر کرد. بازگرداندن پهنای ثابت همان مدل پایه را می‌دهد. مدل داده‌محور در اعتبارسنجی "
                     "۶ بار در برابر ۸ بار و در آزمون ۹ بار در برابر ۸ بار عقب‌گرد کرد. در ادامه خطا را حتی در صورت "
                     "وجود قاعده برای هر دو مدل بررسی می‌کنیم.")
        self.say("The validation block covers October to December, whereas test covers January to June. "
                 "A small advantage in one period may not persist after refitting. These results alone cannot establish a seasonal cause.",
                 "اعتبارسنجی سه ماه پایانی سال و آزمون شش ماه نخست سال بعد را پوشش می‌دهد. مزیت کوچک یک دوره ممکن است "
                 "پس از برازش مجدد پایدار نماند. این آزمایش اثر فصل را به تنهایی اثبات نمی‌کند.")

    def diagnostics(self):
        e,t = self.en,self.t
        self.heading("Width check 1. Which readings change label?", "بررسی پهنا، کدام مشاهده‌ها تغییر برچسب دادند؟",True)
        self.say(f"Compare fixed and data-based triangles on identical equal-width centers ({self.params}). "
                 "Each reading gets two labels. Changed counts disagreements. Zero counts readings inside U "
                 "with no positive membership before using the nearest center. The five bands are for counting only.",
                 f"برای هر مقدار بار، با مرکزهای هم‌فاصله و {self.params} دو برچسب می‌سازیم، یکی با پهنای ثابت و دیگری "
                 "با پهنای داده‌محور. تغییر یعنی دو برچسب متفاوت‌اند. صفر یعنی درون دامنه هیچ عضویت مثبتی وجود نداشت "
                 "و نزدیک‌ترین مرکز را به کار بردیم. پنج بازه فقط برای دسته‌بندی بار هستند.")
        rows = []
        labels = self.read("width_labels")
        for i,s in enumerate(SPLITS):
            if i:
                rows.append(None)
            for _,r in labels[labels.split==s].iterrows():
                if not r["count"]:
                    continue
                name = {"Above U":t("Above U","بالاتر از دامنه"),"All":t("Total","کل")}.get(r.interval,e(r.interval.replace("–","--")))
                rows.append([self.splits[i],name,e(r["count"]),e(r.changed),self.num(100*r.changed/r["count"]),e(r.fixed_zero),e(r.adaptive_zero)])
        ref = self.table("labels",t("Readings by load band. Percentages use the count in each row.",
                                    "تغییر برچسب بر حسب بار، درصد نسبت به تعداد همان سطر"),
                         [t("Period","بازه"),t("Load (MW)","بار (مگاوات)"),t("Count","تعداد"),t("Changed","تغییر"),
                          t(r"Changed (\%)","درصد تغییر"),t("Zero fixed","صفر ثابت"),t("Zero data-based","صفر داده‌محور")],rows)
        a,b = labels[labels.interval=="All"].to_dict("records")
        self.say(f"{ref}. On validation {a['changed']} of {a['count']} labels change. On test {b['changed']} of "
                 f"{b['count']} change. " + ("One validation reading above U gets the same upper label twice." if self.hour
                 else "Only one test reading has zero membership everywhere with data-based width."),
                 f"در {ref} از {e(a['count'])} مشاهدهٔ اعتبارسنجی، {e(a['changed'])} و از {e(b['count'])} مشاهدهٔ آزمون، "
                 f"{e(b['changed'])} برچسب تغییر کرد. " + ("یک مشاهده بالاتر از دامنه بود که در هر دو روش همان برچسب مرزی را گرفت." if self.hour
                 else "فقط یک مشاهدهٔ آزمون با پهنای داده‌محور در همهٔ توابع عضویت صفر داشت."))
        self.heading("Width check 2. When is a rule missing?", "بررسی پهنا، کدام مدل قاعدهٔ کامل نداشت؟")
        self.say(f"Now count forecasts. Each uses {self.base.k} earlier labels. One changed reading can affect several "
                 "windows. A missing rule means backoff. Each row scores both methods on exactly the same windows.",
                 f"این بار واحد شمارش یک پیش‌بینی با {e(self.base.k)} برچسب قبلی است. یک برچسب می‌تواند در چند پنجره ظاهر شود. "
                 "نبود قاعده یعنی عقب‌گرد. دو خطای هر سطر روی دقیقاً همان پنجره‌ها محاسبه شده‌اند.")
        windows = self.read("width_windows")
        rows = []
        names = {"Both matched":t("Neither","هیچ‌کدام"),"Fixed only fell back":t("Fixed only","فقط ثابت"),
                 "Adaptive only fell back":t("Data-based only","فقط داده‌محور"),"Both fell back":t("Both","هر دو")}
        for i,s in enumerate(SPLITS):
            if i:
                rows.append(None)
            for _,r in windows[windows.split==s].iterrows():
                rows.append([self.splits[i],names[r.group],e(r["count"]),self.num(r.fixed_RMSE),self.num(r.adaptive_RMSE)])
        ref = self.table("windows",t("Forecasts grouped by which method needed backoff. Both errors are RMSE in MW.",
                                     r"گروه‌بندی پیش‌بینی‌ها بر اساس نیاز به عقب‌گرد، معیار \en{RMSE} بر حسب مگاوات"),
                         [t("Period","بازه"),t("Who backed off?","عقب‌گرد کدام مدل؟"),t("Windows","پنجره‌ها"),
                          t("Fixed RMSE","خطای ثابت"),t("Data-based RMSE","خطای داده‌محور")],rows)
        if self.hour:
            self.say(f"In {ref}, 418 validation windows need backoff in both models. Adding 8 fixed-only and 6 data-only "
                     "gives 426 and 424 misses respectively. Despite fewer misses, data-based width raises RMSE in both large groups.",
                     f"در {ref} هر دو مدل در ۴۱۸ پنجرهٔ اعتبارسنجی عقب‌گرد کردند. با افزودن ۸ مورد مخصوص ثابت و ۶ مورد مخصوص داده‌محور، "
                     "تعداد کل به ترتیب ۴۲۶ و ۴۲۴ می‌شود. با وجود عقب‌گرد کمتر، خطای داده‌محور در هر دو گروه بزرگ بیشتر است.")
        else:
            self.say(f"In {ref}, the four test windows with data-based backoff alone show a large increase, "
                     "but RMSE also rises in the 169 windows with two full rules. Small groups cannot establish causation.",
                     f"در {ref} چهار پنجرهٔ آزمون که فقط مدل داده‌محور عقب‌گرد کرد افزایش خطای زیادی دارند. "
                     "در ۱۶۹ پنجره با دو قاعدهٔ کامل هم خطا بیشتر است. گروه‌های کوچک برای نتیجه‌گیری علّی کافی نیستند.")

    def figures(self):
        def plot(kind,title):
            key = self.res + "_" + kind
            self.lines.append(r"\begin{figure}[!ht]\centering" +
                              rf"\includegraphics[width=.94\linewidth]{{figures/{key}.png}}" +
                              rf"\caption{{{title}}}\label{{fig:{key}}}\end{{figure}}")
            return self.t("Figure","شکل") + rf"~\ref{{fig:{key}}}"
        t = self.t
        self.heading("Forecasts on unseen data", "پیش‌بینی روی دورهٔ آزمون",True)
        a = plot("predictions",t("Observed and predicted load on the official test period","بار واقعی و پیش‌بینی مدل منتخب در آزمون رسمی"))
        if self.hour:
            b = plot("zoom",t("First fourteen days of hourly test data","دو هفتهٔ نخست آزمون ساعتی"))
            self.say(f"{a} covers the full test period. {b} separates the daily peaks and troughs. "
                     "Every step uses observed history, even after an error.",
                     f"{a} کل آزمون و {b} فراز و فرود بار در دو هفتهٔ نخست را نشان می‌دهد. "
                     "پس از هر خطا نیز مشاهدهٔ واقعی وارد پنجرهٔ بعدی می‌شود.")
        else:
            self.say(f"{a} shows daily changes over 181 days. One step here is a day, so the hourly and daily tasks have different horizons.",
                     f"{a} تغییرات ۱۸۱ روز را نشان می‌دهد. اینجا یک گام معادل یک روز است و افق پیش‌بینی با سری ساعتی فرق دارد.")
        c = plot("membership",t("Final membership functions fitted on all training data","توابع عضویت نهایی پس از برازش روی کل آموزش"))
        self.say(f"{c} shows how load maps to the {self.final.n} sets used for prediction.",
                 f"{c} نگاشت مقدار بار به {self.en(self.final.n)} مجموعهٔ منتخب را نشان می‌دهد.")
        self.heading("Does the grid minimum transfer to test?", "آیا کمینهٔ شبکه در آزمون هم تکرار شد؟",True)
        grid = plot("grid",t("RMSE in MW. Top row baseline, bottom row combined. Left validation, right test.",
                             "خطا به مگاوات، بالا پایه و پایین ترکیب، چپ اعتبارسنجی و راست آزمون"))
        self.say(f"In {grid}, the outlined cell marks the validation choice on both sides. "
                 "Each panel has its own color scale. Compare the printed numbers across panels.",
                 f"در {grid} کادر هر دو ستون انتخاب اعتبارسنجی را نشان می‌دهد. مقیاس رنگ هر پنل جداست. "
                 "برای مقایسهٔ بین پنل‌ها عدد خانه‌ها را بخوانید.")
        rows = []
        for stage,name in zip(("baseline","combined_tuned"),[t("Baseline","پایه"),t("Combined","ترکیب")]):
            r = self.selected(stage,"test")
            low = self.rows(stage,"test").sort_values("RMSE").iloc[0]
            pair = self.setting(low,"k",reference=r) + ", " + self.setting(low,"n",reference=r)
            rows.append([name,self.setting(r,"partition"),self.setting(r,"width"),self.params,
                         self.num(r.RMSE),pair,self.num(low.RMSE)])
        ref = self.table("audit",t("Test RMSE (MW) at the frozen choice and at the retrospective minimum",
                                   "خطای آزمون به مگاوات در انتخاب قبلی و کمینهٔ پس از مشاهدهٔ آزمون"),
                         [t("Model","مدل"),t("Partition","افراز"),t("Width","پهنا"),t("Validation pick","انتخاب اعتبارسنجی"),
                          t("Test RMSE","خطای آزمون"),t("Test best (k, n)","تنظیم کمینهٔ آزمون"),t("Min RMSE","کمترین خطا")],rows)
        self.say(f"{ref} separates two questions. The first error column evaluates the validation choice. "
                 "The last column describes what was possible in hindsight. Choosing that cell after seeing test errors would bias evaluation.",
                 f"در {ref} خطای اول عملکرد انتخاب از پیش تعیین‌شده است. ستون آخر کمترین خطایی است که پس از دیدن کل آزمون پیدا می‌شود. "
                 "اگر دو گزارش یکی از هر ستون استفاده کنند، حتی با کد یکسان ممکن است جواب متفاوت باشد. آزمون در انتخاب مدل نقشی نداشت.")

        if self.hour:
            self.say("Here the selected pair is also the test minimum in both grids. The baseline still beats the combined model on test.",
                     "در هر دو شبکهٔ ساعتی همان تنظیم قبلی کمترین خطای آزمون را دارد. با این حال خطای آزمون پایه کمتر از ترکیب است.")
        else:
            self.say("For example, the daily baseline scores 547.12 MW with the validation choice. "
                     "Reporting 448.75 MW instead would mean picking k=10 and n=5 after inspecting the test grid.",
                     "مثلاً خطای آزمون پایهٔ روزانه با انتخاب اعتبارسنجی ۵۴۷٫۱۲ مگاوات است. عدد ۴۴۸٫۷۵ مگاوات مربوط به مرتبهٔ ۱۰ و پنج مرکز است که با نگاه به خود آزمون پیدا می‌شود.")

    def write(self):
        self.baseline()
        self.components()
        self.combined()
        self.diagnostics()
        self.figures()
        folder = REPORT / self.t("generated_english","generated")
        folder.mkdir(exist_ok=True)
        (folder / (self.res+".tex")).write_text("\n\n".join(self.lines)+"\n",encoding="utf-8")
        v,b = self.final,self.base
        a,c = [self.selected(stage,"test") for stage in ("baseline","final")]
        return self.t(f"{self.name}. Validation selected {v.partition}, triangular membership and "
                      f"{v.width.lower()} width at {self.params}. RMSE fell from {b.RMSE:.2f} to {v.RMSE:.2f} MW "
                      f"on validation but rose from {a.RMSE:.2f} to {c.RMSE:.2f} MW on test.",
                      f"در سری {self.name} روش {self.en(v.partition)} با مثلث‌های با پهنای {self.en(v.width)} و {self.params} انتخاب شد. "
                      f"خطای اعتبارسنجی از {self.num(b.RMSE)} به {self.num(v.RMSE)} مگاوات کاهش یافت ولی خطای آزمون "
                      f"از {self.num(a.RMSE)} به {self.num(c.RMSE)} مگاوات افزایش یافت.")


def generate(fa):
    folder = REPORT / ("generated" if fa else "generated_english")
    overview = []
    for res in ("hourly","daily"):
        results = Results(res,fa)
        if fa:
            FIGURES.mkdir(exist_ok=True)
            plots(res,results.data,results.path,json.loads((results.path/"selected_model.json").read_text()))
        overview.append(results.write())
    (folder/"overview.tex").write_text("\n\n".join(overview)+"\n",encoding="utf-8")


if __name__ == "__main__":
    generate(True)
