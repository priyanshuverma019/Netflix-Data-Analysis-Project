# %% [markdown]
# # Task 2 – Exploratory Data Analysis (Netflix Dataset)
# **Netflix Data Analysis Project – Data Science Project** · Author: YOUR NAME
# Uses the cleaned dataset produced in Task 1.

# %% Step 1: Analyze dataset structure and statistics
import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
from collections import Counter

sns.set_theme(style="whitegrid", palette=["#E50914", "#221F1F"])
RED, DARK = "#E50914", "#221F1F"
df = pd.read_csv("../data/Netflix_Cleaned.csv", parse_dates=["date_added"])
print("Shape:", df.shape)
df.info()
print(df[["release_year", "year_added", "lag_years", "movie_minutes", "tv_seasons", "num_genres"]].describe().round(2))
print(df.select_dtypes("object").nunique())

# %% Step 2: Content distribution by type
type_counts = df["type"].value_counts()
print(type_counts, "\n", (type_counts / len(df) * 100).round(1))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].pie(type_counts, labels=type_counts.index, autopct="%1.1f%%", colors=[RED, DARK], startangle=90,
          textprops={"color": "white", "weight": "bold"}, wedgeprops={"edgecolor": "white"})
ax[0].set_title("Movies vs TV Shows")
sns.countplot(data=df, x="audience", hue="type", order=["Kids", "Teens", "Adults", "Unrated"], palette=[RED, DARK], ax=ax[1])
ax[1].set_title("Content by Audience Category"); ax[1].set_xlabel("")
plt.tight_layout(); plt.savefig("charts/01_type_distribution.png", dpi=130); plt.show()

# %% Step 3: Top countries and categories (genres, ratings, directors)
countries = Counter(c.strip() for s in df["country"] for c in s.split(",") if c.strip() != "Unknown")
top_countries = pd.Series(countries).sort_values(ascending=False).head(10)
genres = Counter(g for lst in df["genre_list"].str.split(", ") for g in lst)
top_genres = pd.Series(genres).sort_values(ascending=False).head(10)
top_directors = df[df["director"] != "Unknown"]["primary_director"].value_counts().head(10)
print(top_countries, top_genres, top_directors, df["rating"].value_counts(), sep="\n\n")

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
sns.barplot(x=top_countries.values, y=top_countries.index, color=RED, ax=ax[0]); ax[0].set_title("Top 10 Countries (all producing countries)")
sns.barplot(x=top_genres.values, y=top_genres.index, color=DARK, ax=ax[1]); ax[1].set_title("Top 10 Genres / Categories")
plt.tight_layout(); plt.savefig("charts/02_top_countries_genres.png", dpi=130); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
order = df["rating"].value_counts().index
sns.countplot(data=df, y="rating", order=order, color=RED, ax=ax[0]); ax[0].set_title("Content by Rating")
sns.barplot(x=top_directors.values, y=top_directors.index, color=DARK, ax=ax[1]); ax[1].set_title("Top 10 Directors (excl. Unknown)")
plt.tight_layout(); plt.savefig("charts/03_ratings_directors.png", dpi=130); plt.show()

# %% Step 4: Visualizations for key metrics
# 4a. Growth of content added per year, by type
yearly = df.groupby(["year_added", "type"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
yearly.plot(kind="area", stacked=True, color=[RED, DARK], alpha=.85, ax=ax[0]); ax[0].set_title("Titles Added to Netflix per Year")
rel = df[df["release_year"] >= 1990].groupby("release_year").size()
rel.plot(ax=ax[1], color=RED, marker="o", ms=3); ax[1].set_title("Titles by Release Year (1990+)")
plt.tight_layout(); plt.savefig("charts/04_yearly_trends.png", dpi=130); plt.show()

# 4b. Duration distributions
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
sns.histplot(df["movie_minutes"].dropna(), bins=40, color=RED, ax=ax[0]); ax[0].set_title("Movie Duration (minutes)")
sns.countplot(x=df["tv_seasons"].dropna().astype(int), color=DARK, ax=ax[1]); ax[1].set_title("TV Show Seasons")
plt.tight_layout(); plt.savefig("charts/05_duration.png", dpi=130); plt.show()

# 4c. Seasonality & lag
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
months = ["January","February","March","April","May","June","July","August","September","October","November","December"]
sns.countplot(data=df, x="month_name_added", order=months, color=RED, ax=ax[0]); ax[0].set_title("Titles Added by Month")
ax[0].tick_params(axis="x", rotation=60); ax[0].set_xlabel("")
sns.boxplot(data=df, x="type", y="lag_years", palette=[RED, DARK], ax=ax[1]); ax[1].set_ylim(0, 30); ax[1].set_title("Years Between Release and Netflix Addition")
plt.tight_layout(); plt.savefig("charts/06_seasonality_lag.png", dpi=130); plt.show()

# 4d. Heatmap: top 8 countries x type
top8 = list(top_countries.index[:8])
ct = df[df["primary_country"].isin(top8)].pivot_table(index="primary_country", columns="type", aggfunc="size", fill_value=0)
plt.figure(figsize=(6, 5)); sns.heatmap(ct, annot=True, fmt="d", cmap="Reds"); plt.title("Primary Country x Type")
plt.tight_layout(); plt.savefig("charts/07_country_type_heatmap.png", dpi=130); plt.show()

# 4e. Correlation of numeric features
plt.figure(figsize=(6, 5))
sns.heatmap(df[["release_year", "year_added", "lag_years", "num_genres", "type_encoded"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Matrix"); plt.tight_layout(); plt.savefig("charts/08_correlation.png", dpi=130); plt.show()

# %% Step 5: Summarize findings
peak = yearly.sum(axis=1).idxmax()
findings = {
 "total_titles": len(df),
 "movie_share_pct": round((df.type == "Movie").mean() * 100, 1),
 "peak_year_added": int(peak), "peak_year_count": int(yearly.sum(axis=1).max()),
 "top_country": top_countries.index[0], "top_country_count": int(top_countries.iloc[0]),
 "top_genre": top_genres.index[0], "top_genre_count": int(top_genres.iloc[0]),
 "median_movie_min": float(df.movie_minutes.median()),
 "pct_tv_1_season": round((df.tv_seasons == 1).sum() / df.tv_seasons.notna().sum() * 100, 1),
 "most_common_rating": df.rating.value_counts().index[0],
 "median_lag_movie": float(df[df.type == "Movie"].lag_years.median()),
 "median_lag_tv": float(df[df.type == "TV Show"].lag_years.median()),
 "pct_director_unknown": round((df.director == "Unknown").mean() * 100, 1),
 "busiest_month": df.month_name_added.value_counts().index[0],
 "pct_after_2015_release": round((df.release_year >= 2015).mean() * 100, 1),
}
for k, v in findings.items(): print(f"{k}: {v}")

# %% [markdown]
# ## Summary of Findings
# 1. **Movies dominate:** 69.7% of 8,786 titles are movies, 30.3% are TV shows.
# 2. **Growth peaked in 2019:** 2,013 titles added that year; additions fell in 2020-2021 (2021 is a partial year - data ends Sept 2021).
# 3. **Recent content:** 70.6% of titles were released in 2015 or later.
# 4. **Top countries:** United States (3,240), India (1,056), United Kingdom (638), Pakistan (420), Canada (271).
# 5. **Top categories:** International Movies (2,751), Dramas (2,423), Comedies (1,673).
# 6. **Ratings:** TV-MA (3,204) and TV-14 (2,155) lead - the catalogue skews to mature/teen audiences.
# 7. **Duration:** median movie runs 98 minutes; 67.2% of TV shows have only 1 season.
# 8. **Freshness:** median movie is added 2 years after release; TV shows are typically added the same year.
# 9. **Data gap:** 29.4% of titles have no director listed, so director-level analysis is limited.
# 10. **Seasonality:** July is the busiest month for new additions.
