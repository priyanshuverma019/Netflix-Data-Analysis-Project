# %% [markdown]
# # Task 4 – Trend Prediction Analysis (Netflix Dataset)
# **Netflix Data Analysis Project – Data Science Project** · Author: YOUR NAME
# Forecast future content growth from historical release-year trends.
# Models: Linear, Exponential, Polynomial (deg 2 & 3) and Holt's damped-trend smoothing - all built with NumPy/scikit-learn.

# %% Step 1: Prepare release-year data
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error

sns.set_theme(style="whitegrid")
RED, DARK, GREY = "#E50914", "#221F1F", "#8C8C8C"
df = pd.read_csv("../data/Netflix_Cleaned.csv", parse_dates=["date_added"])

# 2021 is incomplete (data ends 25 Sep 2021) -> excluded from model fitting to avoid a false "decline"
LAST_FULL = 2020
START = 2000
series = df[(df.release_year >= START) & (df.release_year <= LAST_FULL)].groupby("release_year").size()
by_type = df[(df.release_year >= START) & (df.release_year <= LAST_FULL)].groupby(["release_year", "type"]).size().unstack(fill_value=0)
print(series.tail(8))
print("2021 (partial, not used for fitting):", int((df.release_year == 2021).sum()))

# %% Step 2: Analyze yearly content trends
trend = pd.DataFrame({"titles": series})
trend["yoy_change"] = trend["titles"].diff()
trend["yoy_growth_%"] = (trend["titles"].pct_change() * 100).round(1)
trend["movie_share_%"] = (by_type["Movie"] / by_type.sum(axis=1) * 100).round(1)
print(trend.tail(12))
peak_year = series.idxmax()
print(f"\nPeak release year: {peak_year} ({series.max()} titles)")
print(f"CAGR 2010-2018: {((series[2018]/series[2010])**(1/8)-1)*100:.1f}% per year")
print(f"Change 2018 -> 2020: {(series[2020]/series[2018]-1)*100:.1f}%")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
ax[0].plot(series.index, series.values, marker="o", color=RED); ax[0].axvline(peak_year, ls="--", color=GREY)
ax[0].set_title("Titles by Release Year (2000-2020)"); ax[0].set_ylabel("Titles")
by_type.plot(kind="area", stacked=True, color=[RED, DARK], alpha=.85, ax=ax[1]); ax[1].set_title("Movies vs TV Shows by Release Year")
plt.tight_layout(); plt.savefig("charts/01_historical_trend.png", dpi=130); plt.show()

# %% Step 3: Build forecasting models
def holt_damped(y, alpha, beta, phi, h):
    """Holt's linear trend with damping. Returns fitted values (1-step ahead) and h-step forecast."""
    l, b = y[0], y[1] - y[0]
    fitted = [y[0]]
    for t in range(1, len(y)):
        fitted.append(l + phi * b)
        l_new = alpha * y[t] + (1 - alpha) * (l + phi * b)
        b = beta * (l_new - l) + (1 - beta) * phi * b
        l = l_new
    fc = [l + sum(phi ** k for k in range(1, i + 1)) * b for i in range(1, h + 1)]
    return np.array(fitted), np.array(fc)

def fit_predict(name, years_train, y_train, years_future):
    Xtr, Xf = years_train.reshape(-1, 1) - START, years_future.reshape(-1, 1) - START
    if name == "Linear":
        m = LinearRegression().fit(Xtr, y_train); return m.predict(Xf)
    if name == "Exponential (log-linear)":
        m = LinearRegression().fit(Xtr, np.log(y_train)); return np.exp(m.predict(Xf))
    if name.startswith("Polynomial"):
        d = int(name[-2]); pf = PolynomialFeatures(d)
        m = LinearRegression().fit(pf.fit_transform(Xtr), y_train); return np.maximum(m.predict(pf.transform(Xf)), 0)
    if name == "Holt damped trend":
        best = None
        for a in np.arange(.2, 1.0, .1):
            for b in np.arange(.1, 1.0, .1):
                for p in (.8, .9, .98):
                    f, _ = holt_damped(y_train, a, b, p, 1)
                    sse = ((f[1:] - y_train[1:]) ** 2).sum()
                    if best is None or sse < best[0]: best = (sse, a, b, p)
        _, a, b, p = best
        return holt_damped(y_train, a, b, p, len(years_future))[1]

MODELS = ["Linear", "Exponential (log-linear)", "Polynomial (deg 2)", "Polynomial (deg 3)", "Holt damped trend"]

# %% Step 3b: Evaluate with rolling-origin (walk-forward) validation
# A single 3-year hold-out is unreliable here: the series peaks in 2018, so a model trained on 2000-2017 can never "see" the turn.
# Instead we train on 2000..T and forecast T+1 and T+2 for every origin T = 2012..2018, then average the errors.
years = series.index.values; y = series.values.astype(float)
ORIGINS = range(2012, 2019)
records = {m: [] for m in MODELS + ["Naive (last value)"]}
for T in ORIGINS:
    tr = years <= T; fut = years[(years > T) & (years <= T + 2)]
    yt = y[np.isin(years, fut)]
    for m in MODELS:
        p = fit_predict(m, years[tr], y[tr], fut)
        records[m] += list(zip(yt, p))
    records["Naive (last value)"] += list(zip(yt, np.repeat(y[tr][-1], len(fut))))

rows = []
for m, pairs in records.items():
    act, pr = np.array(pairs).T
    rows.append({"Model": m, "MAE": mean_absolute_error(act, pr), "RMSE": np.sqrt(mean_squared_error(act, pr)),
                 "MAPE_%": np.mean(np.abs((act - pr) / act)) * 100})
metrics = pd.DataFrame(rows).set_index("Model").round(1).sort_values("RMSE")
print(metrics)
best_model = metrics.drop("Naive (last value)").index[0]
print("\nBest forecasting model (rolling-origin RMSE):", best_model)

plt.figure(figsize=(10, 4.8))
sns.barplot(x=metrics["RMSE"], y=metrics.index, color=RED)
plt.title("Model Comparison - Rolling-Origin RMSE (lower is better)"); plt.xlabel("RMSE (titles)")
plt.tight_layout(); plt.savefig("charts/02_model_comparison.png", dpi=130); plt.show()

# %% Step 4: Visualize future predictions (refit on all full years 2000-2020, forecast 2021-2025)
future = np.arange(LAST_FULL + 1, LAST_FULL + 6)
fc = pd.DataFrame({m: fit_predict(m, years, y, future) for m in MODELS}, index=future).round(0)
print(fc)

# Prediction band from hold-out RMSE of the best model
rmse = metrics.loc[best_model, "RMSE"]
# Sanity check against the partial 2021 actuals (data ends 25 Sep = day 268)
partial_2021 = int((df.release_year == 2021).sum()); annualised_2021 = partial_2021 * 365 / 268
print(f"2021 actual so far: {partial_2021} titles (~{annualised_2021:.0f} annualised) vs {best_model} forecast {fc[best_model].iloc[0]:.0f}")
best_fc = fc[best_model]
plt.figure(figsize=(11, 5.5))
plt.plot(years, y, "o-", color=DARK, label="Historical (2000-2020)")
plt.plot(future, best_fc, "o--", color=RED, label=f"Forecast - {best_model}")
plt.fill_between(future, np.maximum(best_fc - 1.96 * rmse, 0), best_fc + 1.96 * rmse, color=RED, alpha=.15, label="Approx. 95% band (rolling-origin RMSE)")
for m in MODELS:
    if m != best_model: plt.plot(future, fc[m], ":", lw=1.3, label=m)
plt.scatter([2021], [(df.release_year == 2021).sum()], marker="*", s=150, color="gold", edgecolor=DARK, zorder=5, label="2021 actual so far (partial)")
plt.title("Netflix Titles by Release Year - Forecast 2021-2025"); plt.ylabel("Titles"); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig("charts/03_forecast.png", dpi=130); plt.show()

# Forecast by type (Movies vs TV Shows) with the chosen model
type_fc = {}
for t in ["Movie", "TV Show"]:
    type_fc[t] = fit_predict(best_model, years, by_type[t].values.astype(float), future)
type_fc = pd.DataFrame(type_fc, index=future).round(0)
print(type_fc)
fig, ax = plt.subplots(figsize=(11, 5))
for t, c in zip(["Movie", "TV Show"], [RED, DARK]):
    ax.plot(by_type.index, by_type[t], "o-", color=c, label=f"{t} (actual)"); ax.plot(future, type_fc[t], "o--", color=c, alpha=.7, label=f"{t} (forecast)")
ax.set_title(f"Movies vs TV Shows Forecast ({best_model})"); ax.legend()
plt.tight_layout(); plt.savefig("charts/04_forecast_by_type.png", dpi=130); plt.show()

# %% Step 4b: Supplementary view - titles added to Netflix per year (date_added)
added = df[df.year_added.between(2014, 2020)].groupby("year_added").size() if "year_added" in df else None
print(added)

# %% Step 5: Interpret results
out = fc.copy(); out["Best-model band low"] = np.maximum(best_fc - 1.96 * rmse, 0); out["Best-model band high"] = best_fc + 1.96 * rmse
out.to_csv("forecast_2021_2025.csv"); metrics.to_csv("model_metrics.csv")
print(f"""
INTERPRETATION
- Content released per year grew strongly from {series[2010]} (2010) to a peak of {series.max()} in {peak_year}, then declined to {series[2020]} in 2020.
- Best model by rolling-origin validation: {best_model}. Forecast for 2021-2025: {', '.join(f'{int(v)}' for v in best_fc)} titles/year.
- Trend-only models cannot know about real-world events (pandemic production slowdowns, licensing/strategy changes); treat as scenarios.
- This catalogue is a sample of Netflix titles, so counts show relative trend direction, not Netflix's true output.
""")
