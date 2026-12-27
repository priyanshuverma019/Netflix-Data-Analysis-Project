"""Task 6 - Business Insights Dashboard: aggregates the cleaned data (Task 1), EDA (Task 2), forecast (Task 4) and classifier (Task 5) into one interactive dashboard."""
import json, pandas as pd
from collections import Counter

df = pd.read_csv("../data/Netflix_Cleaned.csv")
fc = pd.read_csv("../task4_trend_prediction/forecast_2021_2025.csv", index_col=0)["Holt damped trend"].round().astype(int)
mc = pd.read_csv("../task5_classification_model/model_comparison.csv", index_col=0)

def top(counter, n=10): return [[k, int(v)] for k, v in counter.most_common(n)]
def agg(d):
    countries = Counter(c.strip() for s in d.country for c in s.split(",") if c.strip() != "Unknown")
    genres = Counter(g for s in d.genre_list for g in s.split(", "))
    added = d[d.year_added >= 2014].groupby("year_added").size()
    months = d.month_added.value_counts().reindex(range(1, 13), fill_value=0)
    return {"n": len(d), "countries": top(countries), "genres": top(genres),
            "added": [[int(k), int(v)] for k, v in added.items()],
            "audience": {k: int(v) for k, v in d.audience.value_counts().items()},
            "months": months.tolist(), "n_countries": len(countries),
            "unknown_dir": round((d.director == "Unknown").mean() * 100, 1)}

hist = df[(df.release_year.between(2010, 2020))].groupby("release_year").size()
data = {"All": agg(df), "Movie": agg(df[df.type == "Movie"]), "TV Show": agg(df[df.type == "TV Show"]),
        "release_hist": [[int(k), int(v)] for k, v in hist.items()],
        "forecast": [[int(k), int(v)] for k, v in fc.items()],
        "models": {k: round(float(v), 3) for k, v in mc["Test macro-F1"].items()},
        "peak_added": int(df.groupby("year_added").size().max())}
json.dump(data, open("dashboard_data.json", "w"), indent=1)
html = open("dashboard_template.html", encoding="utf-8").read().replace("__DATA__", json.dumps(data))
open("netflix_dashboard.html", "w", encoding="utf-8").write(html)
print(data["All"]["n"], data["All"]["months"], data["forecast"])
