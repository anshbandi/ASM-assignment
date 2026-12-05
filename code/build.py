"""Builds the PDF report (assignment layout) and the web page from one set of content blocks."""
import html, json, re, runpy
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether, Flowable
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "outputs"
cfg = json.loads((ROOT / "config.json").read_text()) if (ROOT / "config.json").exists() else {"name": "Ansh Bandi", "id_no": "", "site_url": ""}
A = runpy.run_path(str(ROOT / "code" / "topic1_forecasting.py"), run_name="analysis")
B = runpy.run_path(str(ROOT / "code" / "topic2_logistic.py"), run_name="analysis")
def f(v, n=3): return f"{v:,.{n}f}"
def pv(v): return "&lt;.001" if v < .001 else f"{v:.3f}"

# ---- extra chart for topic 2
rates = [("Previous campaign outcome", B["d"].groupby("poutcome").subscribed.mean().reindex(["nonexistent", "failure", "success"])),
         ("Contact channel", B["d"].groupby("contact").subscribed.mean()),
         ("Aged 60 or over", B["d"].groupby("senior").subscribed.mean().rename({0: "No", 1: "Yes"}))]
plt.rcParams.update({"font.size": 9, "axes.grid": False})
fig_, ax = plt.subplots(1, 3, figsize=(7.2, 2.2))
for a_, (t_, s_) in zip(ax, rates):
    a_.bar([str(i) for i in s_.index], s_ * 100); a_.set_title(t_, fontsize=9); a_.set_ylim(0, max(s_) * 118)
    for i, v in enumerate(s_ * 100): a_.text(i, v + .5, f"{v:.1f}", ha="center", fontsize=7)
ax[0].set_ylabel("Subscribed (%)"); plt.tight_layout(); plt.savefig(OUT / "t2_rates.png", dpi=180); plt.close()

def dist_fig(name, panels):
    """Sketch of each test's distribution with the shaded rejection region and the observed statistic (as drawn in class)."""
    fig_, axs = plt.subplots(1, len(panels), figsize=(7.2, 2.2))
    for ax_, (title, dist, crit, stat, two) in zip(axs, panels):
        hi = max(crit * 2.2, 4) if dist.dist.name != "t" else 4.5
        lo = -hi if two else 0.01
        x_ = np.linspace(lo, hi, 400); ax_.plot(x_, dist.pdf(x_), color="k", lw=1)
        if two: m_ = x_ >= crit; ax_.fill_between(x_[m_], dist.pdf(x_[m_]), color="r", alpha=.5); m_ = x_ <= -crit; ax_.fill_between(x_[m_], dist.pdf(x_[m_]), color="r", alpha=.5)
        else: m_ = x_ >= crit; ax_.fill_between(x_[m_], dist.pdf(x_[m_]), color="r", alpha=.5)
        ax_.set_title(title, fontsize=8); ax_.set_yticks([]); ax_.set_ylim(bottom=0)
        ax_.annotate(f"observed = {stat:,.2f}\n(far right, off scale)" if stat > hi else f"observed = {stat:,.2f}", (hi * .98, dist.pdf(hi * .5) + .02), ha="right", fontsize=6.5)
        ax_.annotate("", (hi, 0), (hi * .8, max(dist.pdf(x_)) * .15), arrowprops=dict(arrowstyle="->", color="b")) if stat > hi else None
        ax_.text(crit, -max(dist.pdf(x_)) * .2, f"{crit:.2f}", ha="center", fontsize=7, color="r")
    plt.tight_layout(); plt.savefig(OUT / f"{name}.png", dpi=180); plt.close()
_n = len(A["df"]); _dfe = len(A["r"]) - 4
dist_fig("t1_tests", [(f"Seasonality: F({3},{_dfe})", stats.f(3, _dfe), stats.f.ppf(.95, 3, _dfe), A["aov"].statistic, False),
                      (f"Slope: t({_n-2}), two-tailed", stats.t(_n - 2), stats.t.ppf(.975, _n - 2), abs(A["trend"].tvalues.iloc[1]), True),
                      (f"Dummy model: F(4,{_n-5})", stats.f(4, _n - 5), stats.f.ppf(.95, 4, _n - 5), A["dummy"].fvalue, False)])
_m = B["model"]
dist_fig("t2_tests", [("Independence (contact): χ²(1)", stats.chi2(1), stats.chi2.ppf(.95, 1), B["chi_rows"][1][1], False),
                      (f"Overall model G: χ²({int(_m.df_model)})", stats.chi2(int(_m.df_model)), stats.chi2.ppf(.95, int(_m.df_model)), _m.llr, False),
                      ("Wald (mobile): χ²(1)", stats.chi2(1), stats.chi2.ppf(.95, 1), _m.tvalues["cellular"] ** 2, False)])
blocks = []
def add(kind, *v): blocks.append((kind, v))
def topic(i, t): add("topic", i, t)
def h(t): add("h", t)
def blue(t): add("blue", t)
def p(t): add("p", t)
def items(xs): add("items", xs)
def maths(*l): add("maths", l)
def steps(hyp, stat, cr, pval, concl, alpha=0.05):
    """Worked test in the class routine: Step i hypotheses, ii level, iii statistic, iv critical region, p-value approach, inference."""
    maths(f"<b>Step i)</b> {hyp}", f"<b>Step ii)</b> α = {alpha}", f"<b>Step iii)</b> Test statistic: {stat}", f"<b>Step iv)</b> Critical region: {cr}",
          f"<b>p-value approach:</b> {pval}", f"<b>Inference:</b> {concl}")
def table(tn, title, rows, widths=None, size=9): add("table", tn, title, rows, widths, size)
def fig(name, title, scale=1.0): add("fig", name, title, scale)

# ======================================================================= TOPIC 1
df, SI, trend, dummy, tab = A["df"], A["SI"], A["trend"], A["dummy"], A["table"]; n = len(df)
a, b = trend.params.iloc[0], trend.params.iloc[1]
annual = df[df.index.year <= 2015].groupby(df.index[df.index.year <= 2015].year).y.sum()
growth = (annual.iloc[-1] / annual.iloc[0]) ** (1 / (len(annual) - 1)) - 1
topic(1, "FORECASTING USING TIME SERIES ANALYSIS")
p("A time series is a set of observations on a variable recorded at regular intervals. Its components are trend (T), seasonal (S), cyclical (C) and irregular (I) movement. When the seasonal swing grows with the level of the series, the multiplicative model Y = T × S × C × I is suitable [1], [2]. Forecasting methods are compared by their forecast errors (actual minus forecast), using the sum of squared errors (SSE), the same quantity as in regression.")
p("DATASET:")
p("Quarterly takings of Australian tourist accommodation with 15 or more rooms, 1998 Q1 to 2016 Q2, from the <i>aus_accommodation</i> data (Australian Bureau of Statistics, distributed with the fpp3 package) [3], [4]. I added the 8 states and territories to get one national series of 74 quarters in current A$ million.")
w = df.assign(Y=df.index.year).pivot_table(index="Y", columns="Q", values="y")
table(1, "Quarterly accommodation takings, A$ million", [["Year", "Q1", "Q2", "Q3", "Q4"]] +
      [[i] + ["–" if pd.isna(v) else f(v, 1) for v in r] for i, r in zip(w.index, w.values)], [70, 85, 85, 85, 85], 8.5)
p("QUESTION:")
items([("(a)", "Identify the components of the series and test whether it is seasonal."), ("(b)", "Fit a trend and a dummy variable regression and test their significance."),
       ("(c)", "Compare smoothing, trend and seasonal forecasting methods. Which is best?"), ("(d)", "Examine the residuals and forecast the next eight quarters.")])

h("1.1.&nbsp;&nbsp;&nbsp;COMPONENTS AND SEASONAL INDICES")
fig("t1_series", "Quarterly takings and centred 4-quarter moving average", .92)
p(f"Takings show an upward <b>trend</b>, from A${annual.iloc[0]:,.1f} million in 1998 to A${annual.iloc[-1]:,.1f} million in 2015 (about {growth:.2%} a year). A <b>seasonal</b> pattern repeats every four quarters and widens as the level rises, so the multiplicative model is used. The jump in 2000 Q3 coincides with the Sydney Olympics and is an irregular movement. A centred moving average (CMA) removes the seasonal effect; the ratios Y / CMA are averaged by quarter and scaled to add up to 4.")
table(1, "Decomposition of the first eight quarters", [["Quarter", "Takings", "CMA(4)", "Y / CMA", "Seasonal index", "Deseasonalised"]] +
      [[str(i), f(r.y, 1), "–" if pd.isna(r.cma) else f(r.cma, 1), "–" if pd.isna(r.ratio) else f(r.ratio), f(r.SI), f(r.deseason, 1)] for i, r in df.head(8).iterrows()])
table(1, "Seasonal indices", [["Quarter", "Mean Y / CMA", "Seasonal index", "Effect"]] +
      [[f"Q{q}", f(A["mean_ratio"][q], 4), f(SI[q], 4), f"{(SI[q]-1)*100:+.1f}%"] for q in range(1, 5)], [90, 105, 105, 80])
r = A["r"]; g = r.groupby("Q").ratio
ssb = (g.size() * (g.mean() - r.ratio.mean()) ** 2).sum(); sse = ((r.ratio - g.transform("mean")) ** 2).sum(); dfe = len(r) - 4
F_ = (ssb / 3) / (sse / dfe); Fc = stats.f.ppf(.95, 3, dfe); assert abs(F_ - A["aov"].statistic) < 1e-6
table(1, "ANOVA of the Y / CMA ratios by quarter (completely randomised design)", [["Source", "DF", "SS", "MS", "F", "Sig."],
      ["Quarter", 3, f(ssb, 5), f(ssb / 3, 5), f(F_, 2), pv(A["aov"].pvalue)], ["Error", dfe, f(sse, 5), f(sse / dfe, 6), "", ""], ["Total", dfe + 3, f(ssb + sse, 5), "", "", ""]], [90, 40, 90, 90, 60, 50])
p("<b>Test for seasonality</b> (one-way ANOVA on the ratios; H<sub>0</sub> means no seasonal effect):")
steps("H<sub>0</sub>: the mean ratio is the same in all four quarters;&nbsp; H<sub>1</sub>: at least one differs",
      f"F = MSTR / MSE = {F_:.2f}&nbsp; (F distribution, 3 and {dfe} df)", f"F ≥ F<sub>0.05; 3, {dfe}</sub> = {Fc:.2f}", f"p = P(F ≥ {F_:.2f}) &lt; 0.001, which is ≤ α", f"{F_:.2f} ≥ {Fc:.2f} is TRUE, so we REJECT H<sub>0</sub>. The series is seasonal.")
p(f"The series is clearly seasonal. A typical Q2 is {(1-SI[2]):.1%} below the trend-cycle level and a typical Q4 is {(SI[4]-1):.1%} above it.")

h("1.2.&nbsp;&nbsp;&nbsp;TREND PROJECTION ON DESEASONALISED DATA")
blue("Regression Equation"); maths(f"Deseasonalised takings = {a:.2f} + {b:.4f} t&nbsp;&nbsp; (t = 1 for 1998 Q1)")
fig("t1_trend", "Linear trend fitted to deseasonalised takings", .86)
def coef_table(m, names, title):
    table(1, title, [["Term", "Coef", "SE Coef", "T-Value", "P-Value"]] +
          [[nm, f(m.params.iloc[i], 4), f(m.bse.iloc[i], 4), f(m.tvalues.iloc[i], 2), pv(m.pvalues.iloc[i])] for i, nm in enumerate(names)], [90, 85, 80, 70, 70])
coef_table(trend, ["Constant", "t"], "Coefficients of the trend equation")
table(1, "Model summary and ANOVA of the trend equation", [["Source", "DF", "SS", "MS", "F", "R-sq", "R-sq(adj)"],
      ["Regression", 1, f(trend.ess, 0), f(trend.ess, 0), f(trend.fvalue, 2), f"{trend.rsquared:.2%}", f"{trend.rsquared_adj:.2%}"],
      ["Error", int(trend.df_resid), f(trend.ssr, 0), f(trend.mse_resid, 0), "", "", ""], ["Total", n - 1, f(trend.centered_tss, 0), "", "", "", ""]], [80, 35, 85, 85, 60, 60, 60])
tc = stats.t.ppf(.975, n - 2)
p("<b>t-test for the slope</b> β<sub>1</sub>:")
steps("H<sub>0</sub>: β<sub>1</sub> = 0;&nbsp; H<sub>1</sub>: β<sub>1</sub> ≠ 0", f"t = b<sub>1</sub> / s<sub>b1</sub> = {b:.4f} / {trend.bse.iloc[1]:.4f} = {trend.tvalues.iloc[1]:.2f}&nbsp; (t distribution, {n-2} df)",
      f"|t| ≥ t<sub>0.025; {n-2}</sub> = {tc:.3f}", f"p &lt; 0.001, which is ≤ α", f"{abs(trend.tvalues.iloc[1]):.2f} ≥ {tc:.3f} is TRUE, so we REJECT H<sub>0</sub>. Time has a significant effect.")
p(f"Deseasonalised takings rise by about A${b:.1f} million a quarter, and time explains {trend.rsquared:.1%} of their variation.")

h("1.3.&nbsp;&nbsp;&nbsp;REGRESSION WITH QUARTERLY DUMMY VARIABLES")
p("Seasonality can also be modelled by regression. Q2, Q3 and Q4 are dummy variables (1 in that quarter, otherwise 0) and Q1 is the base.")
d_ = dummy.params
blue("Regression Equation"); maths(f"Takings = {d_.iloc[0]:.2f} + {d_['t']:.3f} t − {abs(d_['Q2']):.2f} Q2 + {d_['Q3']:.2f} Q3 + {d_['Q4']:.2f} Q4")
coef_table(dummy, ["Constant", "t", "Q2", "Q3", "Q4"], "Coefficients of the dummy variable regression")
fc_ = stats.f.ppf(.95, 4, n - 5)
p(f"R-sq = {dummy.rsquared:.2%} and R-sq(adj) = {dummy.rsquared_adj:.2%}. For the same trend, Q2 is A${abs(d_['Q2']):.1f} million below Q1 and Q4 is A${d_['Q4']:.1f} million above it. Q3 does not differ significantly from Q1 (p = {dummy.pvalues['Q3']:.3f}), but it is kept so that the season is represented completely.")
p("<b>F-test for overall significance</b> of the dummy variable regression:")
steps("H<sub>0</sub>: β<sub>1</sub> = β<sub>2</sub> = β<sub>3</sub> = β<sub>4</sub> = 0;&nbsp; H<sub>1</sub>: H<sub>0</sub> is false", f"F = MSR / MSE = {dummy.fvalue:.2f}&nbsp; (F distribution, 4 and {n-5} df)", f"F ≥ F<sub>0.05; 4, {n-5}</sub> = {fc_:.2f}", "p &lt; 0.001, which is ≤ α", f"{dummy.fvalue:.2f} ≥ {fc_:.2f} is TRUE, so we REJECT H<sub>0</sub>. The model is significant.")
fig("t1_tests", "Rejection regions (shaded) for the three tests of Topic 1", .95)

h("1.4.&nbsp;&nbsp;&nbsp;COMPARISON OF FORECASTING METHODS")
p(f"The moving average uses the last four quarters. The smoothing constant α = {A['best_a']} gave the lowest SSE among the values 0.1 to 0.9. All methods are compared on the same 70 quarters (1999 Q1 onwards).")
table(1, "Forecast accuracy of five methods", [["Method", "SSE"]] + [[i, f(r_.SSE, 0)] for i, r_ in tab.iterrows()], [250, 90])
p(f"<b>Trend with seasonal indices</b> has the lowest SSE ({tab.SSE.min():,.0f}), followed by the dummy variable regression ({tab.SSE['Dummy variable regression']:,.0f}). The other methods ignore the season and are much weaker. The moving average and exponential smoothing forecast from past values only, while the regression-based methods are fitted on all the data, which favours them. Trend with seasonal indices is chosen.")

h("1.5.&nbsp;&nbsp;&nbsp;RESIDUAL ANALYSIS AND FORECAST")
fig("t1_resid", "Standardised residuals of the chosen method", .86)
o = A["outliers"]
table(1, "Possible outliers (standardised residual beyond ±2)", [["Quarter", "Actual", "Fitted", "Residual", "Standardised"]] +
      [[str(i), f(r_.y, 1), f(r_.fit, 1), f(r_.res, 1), f(r_.std_res, 2)] for i, r_ in o.iterrows()], [80, 80, 80, 80, 90])
p(f"{len(o)} of {n} residuals lie beyond ±2, about what would be expected by chance, and the largest is the Olympic quarter. However, the residuals stay on one side of zero for long runs (mostly below from 2001 to 2005, above from late 2006 to 2008). This cyclical movement means the errors are not independent, so the p-values of the trend model should be read with caution.")
fu = A["fut"]
table(1, "Eight-quarter forecast, A$ million", [["Quarter", "t", "Trend", "Seasonal index", "Forecast"]] +
      [[str(i), int(r_.t), f(r_.trend, 1), f(r_.SI), f(r_.decomp, 1)] for i, r_ in fu.iterrows()], [80, 45, 85, 95, 85])
fig("t1_forecast", "Actual, fitted and forecast takings", .86)
nxt, last = fu.decomp.iloc[:4].sum(), df.y.iloc[-4:].sum()
p(f"Worked example for 2016 Q3 (t = 75): trend = {a:.2f} + {b:.4f} × 75 = {fu.trend.iloc[0]:,.2f}; forecast = {fu.trend.iloc[0]:,.2f} × {SI[3]:.4f} = <b>A${fu.decomp.iloc[0]:,.1f} million</b>. The next four quarters total A${nxt:,.1f} million, {nxt/last-1:.2%} above the last four observed. Q4 needs the most capacity and Q2 suits maintenance and promotions. The data end in 2016, so these forecasts illustrate the method and could not foresee shocks such as the 2020 pandemic.")
add("answers")
items([("(a)", f"Trend, seasonal, cyclical and irregular components are present. Seasonality is significant (F = {F_:.2f})."),
       ("(b)", f"Both the trend (t = {trend.tvalues.iloc[1]:.2f}) and the dummy regression (F = {dummy.fvalue:.2f}) are significant."),
       ("(c)", f"Trend with seasonal indices is best (SSE {tab.SSE.min():,.0f})."),
       ("(d)", f"Few outliers but dependent errors. The 2016 Q3 forecast is A${fu.decomp.iloc[0]:,.1f} million and the next four quarters total A${nxt:,.1f} million.")])

# ======================================================================= TOPIC 2
d, model, full = B["d"], B["model"], B["full"]
topic(2, "CLASSIFICATION USING LOGISTIC REGRESSION")
p("Logistic regression is used when the dependent variable has two categories. It models the probability p of the event through the logit [1], [2]:")
maths("ln [ p / (1 − p) ] = β<sub>0</sub> + β<sub>1</sub>x<sub>1</sub> + … + β<sub>k</sub>x<sub>k</sub>")
p("e<sup>β</sup> is the odds ratio: the factor by which the odds change for a one unit increase in a predictor, other predictors held constant.")
p("DATASET:")
p(f"Bank Marketing data with economic indicators [5], [6]: {B['n_raw']:,} phone contacts by a Portuguese bank, May 2008 to November 2010. After removing {B['n_dup']} duplicate rows there are {len(d):,}, of which {d.subscribed.mean():.2%} subscribed to a term deposit.")
table(2, "Variables considered", [["Variable", "Meaning"], ["subscribed", "Dependent: 1 = subscribed, 0 = did not"], ["euribor3m", "3-month Euribor interest rate"],
      ["cons_price_idx, cons_conf_idx", "Consumer price index and consumer confidence index"], ["campaign, previous", "Calls in this campaign, contacts before it"],
      ["senior", "1 = aged 60 or over"], ["cellular", "1 = mobile phone, 0 = landline"], ["prev_success, prev_failure", "Dummies for the previous campaign outcome (base: none)"],
      ["housing_loan, personal_loan", "1 = has the loan (unknown counted as 0)"]], [160, 300])
p("QUESTION:")
items([("(a)", "Which characteristics are associated with subscribing?"), ("(b)", "Which predictors are significant and what do their odds ratios mean?"),
       ("(c)", "How accurately does the model classify clients?"), ("(d)", "What is the predicted probability for a new client?")])

h("2.1.&nbsp;&nbsp;&nbsp;TESTS OF INDEPENDENCE")
fig("t2_rates", "Subscription rate by client characteristic", .95)
table(2, "Chi-square tests of independence with subscribing", [["Variable", "Chi-square", "df", "Sig."]] + [[l, f(c, 2), k, pv(s)] for l, c, k, s in B["chi_rows"]], [180, 90, 40, 60])
ct, ex = B["ct_contact"], B["exp_contact"]
table(2, "Observed (expected) frequencies: contact channel", [["Channel", "Did not subscribe", "Subscribed", "Total"]] +
      [[c, f"{ct.iloc[i,0]:,} ({ex[i,0]:,.1f})", f"{ct.iloc[i,1]:,} ({ex[i,1]:,.1f})", f"{ct.iloc[i].sum():,}"] for i, c in enumerate(ct.index)], [90, 130, 120, 70])
c1 = B["chi_rows"][1][1]
steps("H<sub>0</sub>: channel and subscribing are independent;&nbsp; H<sub>1</sub>: they are associated", f"χ² = Σ (O − E)² / E = {c1:.2f}&nbsp; (chi-square distribution, 1 df)",
      f"χ² ≥ χ²<sub>0.05; 1</sub> = {stats.chi2.ppf(.95,1):.3f}", "p &lt; 0.001, which is ≤ α", f"{c1:.2f} ≥ {stats.chi2.ppf(.95,1):.3f} is TRUE, so we REJECT H<sub>0</sub>. Channel and subscribing are associated.")
p("Previous outcome, contact channel and being 60 or over are associated with subscribing. Housing loan (p = 0.057) and personal loan (p = 0.577) are not, at the 5% level.")

h("2.2.&nbsp;&nbsp;&nbsp;MULTICOLLINEARITY")
cm = B["corr"]; short = {"euribor3m": "euribor", "emp_var_rate": "emp_var", "nr_employed": "employed", "cons_price_idx": "price", "cons_conf_idx": "confid.", "campaign": "campaign", "previous": "previous"}
table(2, "Correlation matrix of the numeric variables", [[""] + list(short.values())] + [[short[i]] + [f(v) for v in cm.loc[i]] for i in cm.index], [70] + [57] * 7, 8.5)
p(f"Employment variation rate (r = {cm.loc['euribor3m','emp_var_rate']:.3f}) and number employed (r = {cm.loc['euribor3m','nr_employed']:.3f}) are almost duplicates of the Euribor rate. Both exceed the limit of 0.7 and are dropped.")

h("2.3.&nbsp;&nbsp;&nbsp;THE LOGISTIC REGRESSION MODEL")
p(f"A simple random sample of 70% ({len(B['train']):,} clients) was used to estimate the model and the other 30% ({len(B['hold']):,}) was held out. All {len(B['all_x'])} predictors were entered first. The least significant was removed one at a time until every Wald test had p ≤ 0.05. This removed " +
  ", ".join(f"{k} (p = {v:.3f})" for k, v in B["dropped"]) + ".")
table(2, "Variables in the equation (final model)", [["Term", "B", "S.E.", "Wald", "Sig.", "Exp(B)"]] +
      [[("Constant" if i == "Intercept" else i), f(model.params[i], 4), f(model.bse[i], 4), f(model.tvalues[i] ** 2, 2), pv(model.pvalues[i]),
        "–" if i == "Intercept" else f(np.exp(model.params[i]))] for i in model.params.index], [95, 75, 65, 70, 55, 60])
c = model.params
blue("Logit Equation")
maths(f"z = {c['Intercept']:.4f} " + " ".join(f"{'+' if c[i] >= 0 else '−'} {abs(c[i]):.4f} {i}" for i in c.index[1:]), "p = e<sup>z</sup> / (1 + e<sup>z</sup>)")
ll0, ll1 = model.llnull, model.llf; k = int(model.df_model); crit = stats.chi2.ppf(.95, k)
p("<b>Test of the overall model</b> (G statistic):")
steps(f"H<sub>0</sub>: β<sub>1</sub> = … = β<sub>{k}</sub> = 0;&nbsp; H<sub>1</sub>: H<sub>0</sub> is false", f"G = (−2LL<sub>null</sub>) − (−2LL<sub>model</sub>) = {-2*ll0:,.2f} − {-2*ll1:,.2f} = {model.llr:,.2f}&nbsp; (chi-square, {k} df)",
      f"G ≥ χ²<sub>0.05; {k}</sub> = {crit:.3f}", "p &lt; 0.001, which is ≤ α", f"{model.llr:,.2f} ≥ {crit:.3f} is TRUE, so we REJECT H<sub>0</sub>. The model is significant.")
e = "cellular"
p("<b>Wald test</b> for contact by mobile phone:")
steps("H<sub>0</sub>: β = 0;&nbsp; H<sub>1</sub>: β ≠ 0", f"Wald = (B / S.E.)² = ({c[e]:.4f} / {model.bse[e]:.4f})² = {model.tvalues[e]**2:.2f}&nbsp; (chi-square, 1 df)", "Wald ≥ χ²<sub>0.05; 1</sub> = 3.841", "p &lt; 0.001, which is ≤ α",
      f"{model.tvalues[e]**2:.2f} ≥ 3.841 is TRUE, so we REJECT H<sub>0</sub>. Mobile contact is significant.")
fig("t2_tests", "Rejection regions (shaded) for the three tests of Topic 2", .95)
OR = np.exp(c)
odds = [["Predictor", "Odds ratio", "Meaning (other predictors constant)"],
 ["prev_success", f"{OR['prev_success']:.3f}", "Odds about 3.4 times those of clients with no earlier outcome"],
 ["cellular", f"{OR['cellular']:.3f}", "Odds about 2.3 times those of landline contacts"],
 ["cons_price_idx", f"{OR['cons_price_idx']:.3f}", "Odds more than double per 1 point rise"],
 ["senior", f"{OR['senior']:.3f}", "Odds 56% higher for clients aged 60 or over"],
 ["cons_conf_idx", f"{OR['cons_conf_idx']:.3f}", "Odds about 7% higher per 1 point rise"],
 ["campaign", f"{OR['campaign']:.3f}", "Odds about 5% lower per extra call"],
 ["euribor3m", f"{OR['euribor3m']:.3f}", "Odds about 45% lower per 1 point rise"],
 ["prev_failure", f"{OR['prev_failure']:.3f}", "Odds about 42% lower than with no earlier outcome"]]
table(2, "Interpretation of the odds ratios", odds, [95, 65, 310])
p(f"The correlations among the numeric predictors kept in the model are all below 0.7. The price index effect is conditional on the interest rate, with which it is correlated (r = {cm.loc['euribor3m','cons_price_idx']:.3f}), and none of these associations proves cause and effect.")

h("2.4.&nbsp;&nbsp;&nbsp;CLASSIFICATION ACCURACY")
cl = B["cls"]; rows = [["Sample, cut-off", "Observed", "Predicted No", "Predicted Yes", "% correct"]]
for (name, cut) in [("Analysis", .5), ("Holdout", .5), ("Holdout", .2)]:
    m_ = cl[(name, cut)]
    rows += [[f"{name}, {cut}", "No", f"{m_['tn']:,}", f"{m_['fp']:,}", f"{m_['spec']:.1%}"], ["", "Yes", f"{m_['fn']:,}", f"{m_['tp']:,}", f"{m_['sens']:.1%}"], ["", "Overall", "", "", f"{m_['correct']:.2%}"]]
table(2, "Classification tables", rows, [95, 70, 85, 85, 70])
h5, h2 = cl[("Holdout", .5)], cl[("Holdout", .2)]
p(f"At a cut-off of 0.5 the model classifies {h5['correct']:.2%} of the holdout sample correctly. This is only slightly better than predicting No for every client, which would be right {B['all_no']:.2%} of the time, and just {h5['sens']:.1%} of subscribers are found. Lowering the cut-off to 0.2 finds {h2['sens']:.1%} of subscribers while the percentage correct falls to {h2['correct']:.2%}. This trade is worthwhile only if missing a buyer costs more than an extra call. Analysis and holdout results are close, which supports the stability of the model within this sample.")

h("2.5.&nbsp;&nbsp;&nbsp;PREDICTION FOR NEW CLIENTS")
cli, pr = B["clients"], B["probs"]
table(2, "Predicted probability for two client profiles", [["Predictor", "Client A", "Client B"]] +
      [[v_, f"{cli.loc['Client A', v_]:g}", f"{cli.loc['Client B', v_]:g}"] for v_ in B["x_vars"]] + [["Predicted probability", f"{pr.iloc[0]:.3f}", f"{pr.iloc[1]:.3f}"]], [160, 100, 100])
za = np.log(pr.iloc[0] / (1 - pr.iloc[0]))
p(f"For Client A, z = {za:.3f} and p = {pr.iloc[0]:.3f}. Client B (aged 60 or over, mobile, earlier success, low interest rate) has p = {pr.iloc[1]:.3f}, so the bank should call profiles like B first.")

h("2.6.&nbsp;&nbsp;&nbsp;LIMITATION")
t5, t2_ = B["time_cls"][.5], B["time_cls"][.2]
p(f"The file is in date order. When the model was estimated on the first 70% of rows and held out on the last 30%, the subscription rate moved from {B['early'].subscribed.mean():.2%} to {B['late'].subscribed.mean():.2%}. At a cut-off of 0.5 the model then predicted no subscribers at all, and at 0.2 only {t2_['correct']:.1%} of clients were classified correctly, with {t2_['sens']:.1%} of subscribers found. The random-sample results therefore <b>overstate how well the model would predict a later campaign</b>. It should be re-estimated on recent data before being used.")
add("answers")
items([("(a)", "Previous campaign outcome, contact channel and being 60 or over. Loans show no significant association."),
       ("(b)", f"Eight predictors are significant (G = {model.llr:,.2f}). Earlier success, mobile contact, age 60 or over and the two consumer indices raise the odds; Euribor rate, repeated calls and an earlier failure lower them."),
       ("(c)", f"{h5['correct']:.2%} of the holdout sample is classified correctly, against {B['all_no']:.2%} from predicting No for all; the model is weak on later data."),
       ("(d)", f"{pr.iloc[0]:.1%} for Client A and {pr.iloc[1]:.1%} for Client B.")])

REFS = ["D. R. Anderson, D. J. Sweeney, T. A. Williams, J. D. Camm and J. J. Cochran, <i>Statistics for Business and Economics</i>, 13th ed. Cengage Learning, 2014.",
 "D. Chawla and N. Sondhi, <i>Research Methodology</i>. Vikas, 2012.",
 "R. J. Hyndman and G. Athanasopoulos, <i>Forecasting: Principles and Practice</i>, 3rd ed. OTexts, 2021 (data package fpp3).",
 'V. Arel-Bundock, "Rdatasets," GitHub. [Online]. Available: https://github.com/vincentarelbundock/Rdatasets. [Accessed: 29-Nov-2026].',
 'S. Moro, P. Cortez and P. Rita, "A data-driven approach to predict the success of bank telemarketing," <i>Decision Support Systems</i>, vol. 62, pp. 22-31, 2014.',
 'S. Moro, P. Rita and P. Cortez, "Bank Marketing," UCI Machine Learning Repository, 2014, doi: 10.24432/C5K306. File obtained from https://github.com/selva86/datasets. [Accessed: 29-Nov-2026].',
 'S. Seabold and J. Perktold, "Statsmodels: Econometric and statistical modeling with Python," in <i>Proc. 9th Python in Science Conf.</i>, 2010.']
SOFT = [("1. PYTHON", "A free programming language widely used for data analysis [7]. The course allows SPSS, Minitab or a language such as Python or R. Each analysis is saved as a script, so every number here can be reproduced."),
        ("2. PANDAS AND NUMPY", "Used to load the data, remove duplicates, group records and compute moving averages and smoothed values."),
        ("3. STATSMODELS AND SCIPY", "Used for least squares and logistic regression, ANOVA, chi-square tests and probability distributions."),
        ("4. MATPLOTLIB", "Used to draw the charts.")]

# ======================================================================= PDF
F = Path("/usr/share/fonts/truetype")
def pdf():
    for n_, fn in [("T", "Regular"), ("T-B", "Bold"), ("T-I", "Italic"), ("T-BI", "BoldItalic")]:
        pdfmetrics.registerFont(TTFont(n_, str(F / f"liberation/LiberationSerif-{fn}.ttf")))
    pdfmetrics.registerFontFamily("T", normal="T", bold="T-B", italic="T-I", boldItalic="T-BI")
    def S(nm, **k): return ParagraphStyle(nm, **{"fontName": "T", "fontSize": 10.5, "leading": 13, "spaceAfter": 5, **k})
    body = S("body", alignment=4); sec = S("sec", fontSize=11.5, spaceBefore=4, keepWithNext=1)
    blu = S("blue", fontName="T-B", fontSize=11, textColor=colors.HexColor("#0072bc"), spaceAfter=3, keepWithNext=1)
    PW = letter[0] - 124
    class Mark(Flowable):
        def __init__(s, key, store): super().__init__(); s.key, s.store = key, store
        def wrap(s, *a_): return 0, 0
        def draw(s): s.store[s.key] = s.canv.getPageNumber()
    def story(pages, figs, tabs):
        st, found, nf, nt = [], {}, [0], {1: 0, 2: 0}; nfig, ntab = [], []
        def para(t, s=body): st.append(Paragraph(t, s))
        def lead():
            out = []
            while st and isinstance(st[-1], Paragraph) and (st[-1].style.name in ("sec", "blue") or st[-1].getPlainText().rstrip().endswith(":")): out.insert(0, st.pop())
            return out
        def centre(t, size=12, gap=16): st.append(Paragraph(f"<b>{t}</b>", S("cv", alignment=1, fontSize=size, leading=size * 1.25, spaceAfter=gap)))
        centre("AN ASSIGNMENT", 12.5); centre("ON", 12.5, 30); centre("INTERPRETATION OF FORECASTING AND CLASSIFICATION<br/>METHODS USING CASE STUDIES", 15.5, 30); centre("BY", 12.5)
        centre(f"{cfg['id_no']} {cfg['name']}", 12.5, 18); centre("Instructor in-Charge Dr. Maneesha", 13, 20)
        centre("Prepared for Assignment Fulfillment of the course", 12, 2); centre("MATH F432 Applied Statistical Methods", 13.5, 36)
        st.append(Image(str(ROOT / "assets" / "logo.png"), width=135, height=135)); st.append(Spacer(1, 28))
        centre("BITS Pilani, Dubai Campus<br/>Dubai International Academic City, Dubai<br/>UAE")
        if cfg["site_url"]: para(f'Online version: <a href="{cfg["site_url"]}" color="blue">{cfg["site_url"]}</a>', S("on", alignment=1))
        st.append(PageBreak())
        def listing(rows, widths):
            if not rows: return
            data = [[Paragraph(str(x), S("l", fontSize=9.3, leading=10.6, spaceAfter=0, alignment=2 if j == len(r_) - 1 else 0)) for j, x in enumerate(r_)] for r_ in rows]
            t = Table(data, colWidths=widths); t.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), .6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2)])); st.append(t)
        pg = lambda key: pages.get(key, 0)
        para("CONTENTS", S("c1", alignment=1))
        listing([["<i>Softwares Used</i>", "", pg("soft")], ["Topic 1", "FORECASTING USING TIME SERIES ANALYSIS", pg("t1")], ["Topic 2", "CLASSIFICATION USING LOGISTIC REGRESSION", pg("t2")], ["REFERENCES", "", pg("ref")]], [85, 345, 40])
        st.append(Spacer(1, 8)); para("LIST OF FIGURES", S("c2", alignment=1)); listing([[l, t, pg(l)] for l, t in figs], [65, 365, 40])
        st.append(Spacer(1, 8)); para("LIST OF TABLES", S("c3", alignment=1)); listing([[l, t, pg(l)] for l, t in tabs], [65, 365, 40])
        st.append(PageBreak()); st.append(Mark("soft", found)); para("SOFTWARES USED", S("c4", alignment=1, spaceAfter=12))
        for t, x in SOFT: para(t, S("sw", spaceBefore=6, keepWithNext=1)); para(x)
        for kind, v in blocks:
            if kind == "topic":
                st.append(PageBreak()); st.append(Mark(f"t{v[0]}", found)); para(f"<b>TOPIC {v[0]}</b> – {v[1]}", S("tp", fontSize=13, leading=16, spaceAfter=8))
            elif kind == "h": para(v[0], sec)
            elif kind == "blue": para(v[0], blu)
            elif kind == "p": para(v[0])
            elif kind == "answers": para("ANSWERS TO QUESTION", S("an", keepWithNext=1))
            elif kind == "items":
                blk = [Paragraph(t, S("it", leftIndent=34, bulletIndent=14, spaceAfter=2), bulletText=l) for l, t in v[0]]
                head = [st.pop()] if st and isinstance(st[-1], Paragraph) and st[-1].getPlainText() in ("QUESTION:", "ANSWERS TO QUESTION") else []
                st.append(KeepTogether(head + blk + [Spacer(1, 4)]))
            elif kind == "maths":
                blk = [Paragraph(t, S("m", leftIndent=28, leading=15, spaceAfter=3)) for t in v[0]]
                st.append(KeepTogether(lead() + blk))
            elif kind == "table":
                tn, title, rows, w, size = v; nt[tn] += 1; lab = f"Table {tn}.{nt[tn]}"; ntab.append((lab, title))
                if w is None: w = [max(pdfmetrics.stringWidth(str(r_[i]), "T-B", size) for r_ in rows) + 14 for i in range(len(rows[0]))]
                if sum(w) > PW: w = [x * PW / sum(w) for x in w]
                cs = S("cell", fontSize=size, leading=size * 1.13, spaceAfter=0)
                left = [j == 0 or any(len(str(r_[j])) > 32 for r_ in rows) for j in range(len(rows[0]))]
                data = [[Paragraph(f"<b>{x}</b>" if i == 0 else str(x), ParagraphStyle("a", parent=cs, alignment=0 if left[j] else 2)) for j, x in enumerate(r_)] for i, r_ in enumerate(rows)]
                t = Table(data, colWidths=w)
                t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), .9, colors.black), ("LINEBELOW", (0, 0), (-1, 0), .6, colors.black), ("LINEBELOW", (0, -1), (-1, -1), .9, colors.black),
                    ("LINEBELOW", (0, 1), (-1, -2), .25, colors.HexColor("#cccccc")), ("BACKGROUND", (0, 1), (0, -1), colors.HexColor("#e8e8e8")),
                    ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]))
                st.append(KeepTogether(lead() + [Mark(lab, found), Paragraph(f"{lab}. {title}", S("ct", alignment=1, spaceAfter=2)), t, Spacer(1, 7)]))
            elif kind == "fig":
                name, title, scale = v; nf[0] += 1; lab = f"Figure {nf[0]}"; nfig.append((lab, title))
                file = OUT / f"{name}.png"; iw, ih = ImageReader(str(file)).getSize(); wd = PW * scale
                st.append(KeepTogether(lead() + [Mark(lab, found), Image(str(file), width=wd, height=wd * ih / iw), Paragraph(f"Fig {nf[0]}. {title}", S("cf", alignment=1, spaceAfter=7))]))
        st.append(PageBreak()); st.append(Mark("ref", found)); para("REFERENCES", S("rh", spaceAfter=12))
        for i, t in enumerate(REFS, 1): st.append(Paragraph(t, S("ref", leftIndent=28, spaceAfter=9), bulletText=f"[{i}]"))
        return st, found, nfig, ntab
    def frame(cv, doc):
        W, H = letter; cv.setStrokeColor(colors.black); cv.setLineWidth(2.2); cv.rect(26, 26, W - 52, H - 52); cv.setLineWidth(.6); cv.rect(30.5, 30.5, W - 61, H - 61)
        if doc.page > 1: cv.setFont("T", 10.5); cv.drawCentredString(W / 2, 39, str(doc.page))
    path = ROOT / "report" / f"ASM_Assignment_{'_'.join(cfg['name'].split())}{'_' + cfg['id_no'] if cfg['id_no'] else ''}.pdf"; path.parent.mkdir(exist_ok=True)
    state = ({}, [], [])
    for i in range(4):
        st, found, nfig, ntab = story(*state)
        SimpleDocTemplate(str(path), pagesize=letter, leftMargin=56, rightMargin=56, topMargin=48, bottomMargin=54, title="ASM Assignment: Forecasting and Classification", author=cfg["name"]).build(st, onFirstPage=frame, onLaterPages=frame)
        if i >= 2 and found == state[0]: break
        state = (found, nfig, ntab)
    else: raise SystemExit("contents page numbers did not settle")
    print("PDF:", path, "| figures", len(nfig), "| tables", len(ntab))

# ======================================================================= WEB (no ID number on the public page)
def web():
    out, nf, nt = [], 0, {1: 0, 2: 0}
    for kind, v in blocks:
        if kind == "topic": out.append(f'<h2 id="t{v[0]}">Topic {v[0]}: {v[1].capitalize()}</h2>')
        elif kind == "h": out.append(f"<h3>{v[0]}</h3>")
        elif kind == "blue": out.append(f"<h4>{v[0]}</h4>")
        elif kind == "p": out.append(f"<p>{v[0]}</p>")
        elif kind == "answers": out.append("<h4>Answers to question</h4>")
        elif kind == "items": out.append('<ul class="q">' + "".join(f"<li>{l} {t}</li>" for l, t in v[0]) + "</ul>")
        elif kind == "maths": out.append('<div class="maths">' + "".join(f"<div>{t}</div>" for t in v[0]) + "</div>")
        elif kind == "table":
            tn, title, rows = v[:3]; nt[tn] += 1
            out.append(f'<div class="scroll"><table><caption>Table {tn}.{nt[tn]}. {title}</caption><tr>' + "".join(f"<th>{x}</th>" for x in rows[0]) + "</tr>" +
                       "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r_) + "</tr>" for r_ in rows[1:]) + "</table></div>")
        elif kind == "fig":
            nf += 1; out.append(f'<figure><img src="outputs/{v[0]}.png" alt="{v[1]}"><figcaption>Fig {nf}. {v[1]}</figcaption></figure>')
    refs = "".join("<li>" + re.sub(r"(https://[^\s]+?)(?=\.\s|\.$|\s|$)", r'<a href="\1">\1</a>', t) + "</li>" for t in REFS)
    model, fu = B["model"], A["fut"]
    m1 = {str(i): [float(r_.trend), float(r_.SI), float(r_.decomp)] for i, r_ in fu.iterrows()}
    cli = B["clients"][B["x_vars"]]
    m2 = {"coef": model.params.to_dict(), "start": cli.loc["Client A"].to_dict(),
          "range": {v_: [float(B["d"][v_].min()), float(B["d"][v_].max())] for v_ in B["x_vars"]}}
    calc = (ROOT / "code" / "calculators.html").read_text().replace("__M1__", json.dumps(m1)).replace("__M2__", json.dumps(m2))
    tab = A["table"]; h5 = B["cls"][("Holdout", .5)]
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Forecasting and Logistic Regression | {cfg['name']}</title>
<style>
body{{margin:0;font:16px/1.6 system-ui,sans-serif;color:#1d2733;background:#fff}}header{{background:#14365c;color:#fff;padding:32px 20px}}
header div,main,nav div{{max-width:860px;margin:auto}}h1{{margin:0 0 8px;font-size:1.7rem}}nav{{position:sticky;top:0;background:#eef2f7;padding:10px 20px;border-bottom:1px solid #d5dde8}}
nav a{{margin-right:16px;color:#14365c;font-size:.9rem}}main{{padding:10px 20px 60px}}h2,h3,h4{{color:#14365c;scroll-margin-top:70px}}h2{{margin-top:48px;border-bottom:2px solid #14365c;padding-bottom:6px}}
img{{max-width:100%;height:auto}}figure{{margin:16px 0}}figcaption,caption{{font-weight:600;font-size:.9rem;text-align:left;padding:4px 0}}
.maths{{background:#eef4fb;border-left:4px solid #14365c;padding:10px 16px;margin:12px 0;overflow-wrap:anywhere}}.q{{list-style:none;padding-left:8px}}
.scroll{{overflow-x:auto;margin:16px 0}}table{{border-collapse:collapse;width:100%;font-size:.85rem}}td,th{{border:1px solid #d5dde8;padding:4px 8px;text-align:left}}th{{background:#eef2f7}}a{{overflow-wrap:anywhere}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:20px 0}}.kpis div{{border:1px solid #d5dde8;border-radius:8px;padding:12px;font-size:.85rem}}.kpis b{{display:block;font-size:1.5rem;color:#14365c}}
.calc{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}}.calc label{{display:block;font-size:.85rem}}.calc select,.calc input{{width:100%;padding:6px;font:inherit;box-sizing:border-box}}output{{display:block;font-size:1.25rem;font-weight:700;color:#14365c;margin:14px 0}}
</style></head><body>
<header><div><h1>Forecasting and Logistic Regression</h1>MATH F432 Applied Statistical Methods<br>{cfg['name']}, BITS Pilani Dubai Campus</div></header>
<nav aria-label="Sections"><div><a href="#t1">Topic 1</a><a href="#t2">Topic 2</a><a href="#try">Try the models</a><a href="#code">Code and data</a></div></nav><main>
<div class="kpis"><div><b>{tab.SSE.min():,.0f}</b>SSE of the chosen forecasting method</div><div><b>A${fu.decomp.iloc[:4].sum():,.1f}m</b>forecast for the next four quarters</div>
<div><b>{h5['correct']:.2%}</b>holdout cases classified correctly (all No: {B['all_no']:.2%})</div><div><b>{B['time_cls'][.2]['correct']:.1%}</b>classified correctly on later data at cut-off 0.2</div></div>
{chr(10).join(out)}
{calc}
<h2>References</h2><ol>{refs}</ol>
<h2 id="code">Code and data</h2><ul><li><a href="code/topic1_forecasting.py">Topic 1 script</a></li><li><a href="code/topic2_logistic.py">Topic 2 script</a></li>
<li><a href="data/aus_accommodation.csv">Accommodation data (CSV)</a></li><li><a href="data/bank_marketing.csv">Bank marketing data (CSV)</a></li><li><a href="requirements.txt">Package versions</a></li></ul>
</main></body></html>"""
    assert not cfg["id_no"] or cfg["id_no"] not in page
    (ROOT / "index.html").write_text(page); print("Web:", ROOT / "index.html")

pdf(); web()
