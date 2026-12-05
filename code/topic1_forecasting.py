"""MATH F432 | Topic 1: Forecasting quarterly accommodation takings (methods from the course handout)."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 180, "font.size": 9, "axes.grid": True, "grid.alpha": .3})
def fig(name): plt.tight_layout(); plt.savefig(OUT / f"{name}.png"); plt.close()

raw = pd.read_csv(ROOT / "data" / "aus_accommodation.csv")
y = raw.groupby("Date")["Takings"].sum()                      # national total
y.index = pd.PeriodIndex(y.index.str.replace(" ", ""), freq="Q"); y = y.sort_index()
df = pd.DataFrame({"y": y.values, "t": np.arange(1, len(y) + 1), "Q": y.index.quarter}, index=y.index)
n = len(df); x = y.index.to_timestamp()

# ---- centred moving average, seasonal indices (multiplicative model)
df["cma"] = df.y.rolling(4).mean().rolling(2).mean().shift(-2)
df["ratio"] = df.y / df.cma
mean_ratio = df.groupby("Q").ratio.mean()
SI = mean_ratio * 4 / mean_ratio.sum()
df["SI"] = df.Q.map(SI); df["deseason"] = df.y / df.SI
r = df.dropna(subset=["ratio"])
aov = stats.f_oneway(*[g.ratio.values for _, g in r.groupby("Q")])

# ---- trend projection and dummy variable regression
trend = smf.ols("deseason ~ t", df).fit()
for q in (2, 3, 4): df[f"Q{q}"] = (df.Q == q).astype(int)
dummy = smf.ols("y ~ t + Q2 + Q3 + Q4", df).fit()

# ---- smoothing methods (one-period-ahead forecasts)
def exp_smooth(a):
    f = [np.nan, df.y.iloc[0]]
    for v in df.y.iloc[1:-1]: f.append(a * v + (1 - a) * f[-1])
    return np.array(f)
alphas = {a: np.nansum((df.y - exp_smooth(a)).iloc[4:] ** 2) for a in np.round(np.arange(.1, 1.0, .1), 1)}
best_a = min(alphas, key=alphas.get)
fc = {"4-quarter moving average": df.y.rolling(4).mean().shift(1),
      f"Exponential smoothing (alpha = {best_a})": pd.Series(exp_smooth(best_a), df.index),
      "Linear trend projection (no seasonality)": smf.ols("y ~ t", df).fit().fittedvalues,
      "Dummy variable regression": dummy.fittedvalues,
      "Trend with seasonal indices": trend.fittedvalues * df.SI}
# compare every method on the same quarters (from the 5th onwards)
def acc(f):
    e = (df.y - f).iloc[4:]
    return {"SSE": (e ** 2).sum()}
table = pd.DataFrame({k: acc(v) for k, v in fc.items()}).T
best = table.SSE.idxmin()

# ---- residual analysis of the chosen model
df["fit"] = fc[best]; df["res"] = df.y - df.fit
s = np.sqrt((df.res ** 2).sum() / (n - 2))
df["std_res"] = df.res / s
outliers = df[df.std_res.abs() > 2]

# ---- forecasts for the next 8 quarters with the chosen model
idx = pd.period_range(df.index[-1] + 1, periods=8, freq="Q")
fut = pd.DataFrame({"t": np.arange(n + 1, n + 9), "Q": idx.quarter}, index=idx)
for q in (2, 3, 4): fut[f"Q{q}"] = (fut.Q == q).astype(int)
fut["trend"] = trend.predict(fut); fut["SI"] = fut.Q.map(SI)
fut["decomp"] = fut.trend * fut.SI; fut["dummy"] = dummy.predict(fut)

# ---- charts
plt.figure(figsize=(7.2, 2.9)); plt.plot(x, df.y, marker="o", ms=2.5, label="Actual takings")
plt.plot(x, df.cma, lw=2, label="Centred 4-quarter moving average"); plt.ylabel("A$ million"); plt.legend(); fig("t1_series")
plt.figure(figsize=(7.2, 2.7)); plt.scatter(df.t, df.deseason, s=12, label="Deseasonalised takings")
plt.plot(df.t, trend.fittedvalues, color="C1", label="Linear trend"); plt.xlabel("t"); plt.ylabel("A$ million"); plt.legend(); fig("t1_trend")
plt.figure(figsize=(7.2, 2.4)); plt.stem(df.t, df.std_res, basefmt="k-"); plt.axhline(2, ls="--", color="r"); plt.axhline(-2, ls="--", color="r")
plt.xlabel("t"); plt.ylabel("Standardised residual"); fig("t1_resid")
plt.figure(figsize=(7.2, 2.7)); plt.plot(x[30:], df.y.iloc[30:], label="Actual"); plt.plot(x[30:], df.fit.iloc[30:], ls="--", label="Fitted")
plt.plot(idx.to_timestamp(), fut.decomp if best == "Trend with seasonal indices" else fut.dummy, marker="o", ms=3, label="Forecast")
plt.ylabel("A$ million"); plt.legend(); fig("t1_forecast")

if __name__ == "__main__":
    print("Seasonal indices\n", SI.round(4), "\nSeasonality F =", round(aov.statistic, 2), "p =", aov.pvalue)
    print(trend.summary()); print(dummy.summary())
    print("SSE by alpha", {float(k): round(v) for k, v in alphas.items()})
    print(table.round(2)); print("Chosen:", best)
    print(outliers[["y", "fit", "res", "std_res"]].round(2))
    print(fut.round(2))
