"""Builds a Power BI-ready star-schema from the cleaned Netflix data (Tasks 1-5)."""
import pandas as pd, numpy as np
src = "../data/Netflix_Cleaned.csv"
df = pd.read_csv(src, parse_dates=["date_added"])

# ---- Fact_Titles: one row per title, no list columns, Power BI-friendly names ----
fact = pd.DataFrame({
    "Show ID": df.show_id, "Title": df.title, "Type": df.type, "Director": df.director, "Primary Director": df.primary_director,
    "Country": df.country, "Primary Country": df.primary_country, "Date Added": df.date_added.dt.date,
    "Release Year": df.release_year, "Year Added": df.year_added, "Rating": df.rating, "Audience": df.audience,
    "Genres": df.listed_in, "Primary Genre": df.primary_genre, "Genre Count": df.num_genres,
    "Duration Value": df.duration_value, "Duration Unit": df.duration_unit,
    "Movie Minutes": df.movie_minutes, "TV Seasons": df.tv_seasons, "Years To Netflix": df.lag_years,
    "Director Known": np.where(df.director == "Unknown", "No", "Yes"),
    "Country Known": np.where(df.country == "Unknown", "No", "Yes"),
    "Title Count": 1,   # handy for simple SUM visuals
})

# ---- Bridge tables for many-to-many fields (a title has several genres / countries) ----
bg = df[["show_id", "genre_list"]].assign(Genre=df.genre_list.str.split(", ")).explode("Genre")[["show_id", "Genre"]].rename(columns={"show_id": "Show ID"})
bc = None

# Top-10 helper columns keep Power BI bar charts readable
top_c = df.primary_country.value_counts().head(10).index
fact.insert(fact.columns.get_loc("Primary Country") + 1, "Country (Top 10)", df.primary_country.where(df.primary_country.isin(top_c), "Other"))
top_g = bg.Genre.value_counts().head(10).index
bg["Genre (Top 10)"] = bg.Genre.where(bg.Genre.isin(top_g), "Other")

# ---- Dim_Date: continuous calendar (required for time intelligence) ----
d = pd.DataFrame({"Date": pd.date_range("2008-01-01", "2025-12-31")})
dim_date = pd.DataFrame({"Date": d.Date.dt.date, "Year": d.Date.dt.year, "Quarter": "Q" + d.Date.dt.quarter.astype(str),
    "Month Number": d.Date.dt.month, "Month": d.Date.dt.strftime("%b"), "Year-Month": d.Date.dt.strftime("%Y-%m"),
    "Day Of Week": d.Date.dt.day_name()})

# ---- Dim_Rating with sort order ----
order = ["G","TV-Y","TV-G","TV-Y7","TV-Y7-FV","PG","TV-PG","PG-13","TV-14","R","TV-MA","NC-17","NR","UR"]
aud = df.drop_duplicates("rating").set_index("rating")["audience"]
dim_rating = pd.DataFrame({"Rating": order, "Audience": [str(aud.get(r, "Unrated")) for r in order], "Sort Order": range(1, len(order) + 1)})

# ---- Forecast (Task 4) and model metrics (Task 5) ----
hist = df[df.release_year.between(2000, 2020)].groupby("release_year").size()
fc = pd.read_csv("../task4_trend_prediction/forecast_2021_2025.csv", index_col=0)
fact_fc = pd.concat([pd.DataFrame({"Year": hist.index, "Titles": hist.values, "Series": "Actual", "Low": np.nan, "High": np.nan}),
    pd.DataFrame({"Year": fc.index, "Titles": fc["Holt damped trend"].values, "Series": "Forecast",
                  "Low": fc["Best-model band low"].values, "High": fc["Best-model band high"].values})])
metrics = pd.read_csv("../task5_classification_model/model_comparison.csv").rename(columns={"Model": "Model"})

tables = {"Fact_Titles": fact, "Bridge_Genre": bg, "Dim_Date": dim_date,
          "Dim_Rating": dim_rating, "Fact_Forecast": fact_fc, "Model_Metrics": metrics}
for n, t in tables.items(): t.to_csv(f"{n}.csv", index=False); print(n, t.shape)

with pd.ExcelWriter("Netflix_PowerBI_Data.xlsx", engine="openpyxl") as xw:
    for n, t in tables.items():
        t.to_excel(xw, sheet_name=n, index=False)
        ws = xw.sheets[n]; ws.freeze_panes = "A2"
        for c in ws[1]: setattr(c, "font", __import__("openpyxl").styles.Font(name="Arial", bold=True))
        for col in ws.columns: ws.column_dimensions[col[0].column_letter].width = min(max(len(str(col[0].value)) + 4, 12), 40)
