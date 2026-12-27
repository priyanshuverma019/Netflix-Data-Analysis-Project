# %% [markdown]
# # Task 1 – Data Cleaning & Preprocessing (Netflix Dataset)
# **Netflix Data Analysis Project – Data Science Project** · Author: YOUR NAME
#
# Workflow: import → identify missing/duplicates → handle nulls & inconsistent formats → transform categorical/date columns → export clean dataset.

# %% Step 1: Import the dataset using Pandas
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("../data/Dataset.csv")
raw = df.copy()
print("Shape:", df.shape)
print(df.dtypes)
df.head()

# %% Step 2: Identify missing and duplicate records
print("Standard nulls per column:\n", df.isna().sum(), "\n")

# Hidden missing values: placeholders such as 'Not Given' / 'Unknown'
placeholders = ["not given", "unknown", "none", "nan", "n/a", ""]
hidden = {c: int(df[c].astype(str).str.strip().str.lower().isin(placeholders).sum())
          for c in df.select_dtypes(include=["object", "string"]).columns}
print("Placeholder (hidden-missing) values:", {k: v for k, v in hidden.items() if v})

print("\nFully duplicated rows:", df.duplicated().sum())
print("Duplicate show_id:", df["show_id"].duplicated().sum())
print("Duplicate (title, type, release_year):", df.duplicated(["title", "type", "release_year"]).sum())
print("Titles with leading/trailing spaces:", (df["title"] != df["title"].str.strip()).sum())

# %% Step 3: Handle null values and inconsistent formats
# 3a. Trim whitespace in all text columns
for c in df.select_dtypes(include=["object", "string"]).columns:
    df[c] = df[c].str.strip()

# 3b. Replace placeholders with proper NaN, then fill with a clear label
# (applied only to director/country: a title such as "None" is a legitimate show name)
for c in ["director", "country"]:
    df[c] = df[c].replace(r"(?i)^(not given|unknown|n/a|none)$", np.nan, regex=True)
df["director"] = df["director"].fillna("Unknown")
df["country"] = df["country"].fillna("Unknown")

# 3c. Remove duplicate records (same title + type + release_year = same content)
before = len(df)
df = df.drop_duplicates(subset=["title", "type", "release_year"], keep="first").reset_index(drop=True)
print(f"Removed {before - len(df)} duplicate records")

# 3d. Fix inconsistent date format (M/D/YYYY strings -> datetime)
df["date_added"] = pd.to_datetime(df["date_added"], format="%m/%d/%Y", errors="coerce")
print("Unparseable dates:", df["date_added"].isna().sum())

# 3e. Duration mixes 'min' and 'Season(s)' -> split into number + unit
df["duration_value"] = df["duration"].str.extract(r"(\d+)")[0].astype(int)
df["duration_unit"] = df["duration"].str.extract(r"([A-Za-z]+)$")[0].str.lower().replace({"seasons": "season"})

# %% Step 4: Transform categorical and date-related columns
# Date features
df["year_added"] = df["date_added"].dt.year
df["month_added"] = df["date_added"].dt.month
df["month_name_added"] = df["date_added"].dt.month_name()
df["day_of_week_added"] = df["date_added"].dt.day_name()

# Content age and release-to-Netflix lag (negative lag = data inconsistency -> clipped to 0)
df["lag_years"] = (df["year_added"] - df["release_year"]).clip(lower=0)

# Separate movie minutes from TV seasons
df["movie_minutes"] = np.where(df["type"] == "Movie", df["duration_value"], np.nan)
df["tv_seasons"] = np.where(df["type"] == "TV Show", df["duration_value"], np.nan)

# Multi-valued columns -> lists / primary values / counts
df["primary_country"] = df["country"].str.split(",").str[0].str.strip()
df["primary_director"] = df["director"].str.split(",").str[0].str.strip()
df["genre_list"] = df["listed_in"].str.split(",").apply(lambda x: [g.strip() for g in x])
df["primary_genre"] = df["genre_list"].str[0]
df["num_genres"] = df["genre_list"].str.len()

# Rating -> audience category
rating_map = {"G": "Kids", "TV-Y": "Kids", "TV-G": "Kids", "TV-Y7": "Kids", "TV-Y7-FV": "Kids",
              "PG": "Teens", "TV-PG": "Teens", "PG-13": "Teens", "TV-14": "Teens",
              "R": "Adults", "TV-MA": "Adults", "NC-17": "Adults", "NR": "Unrated", "UR": "Unrated"}
df["audience"] = df["rating"].map(rating_map)

# Categorical dtypes + label encoding for ML tasks later
for c in ["type", "rating", "audience", "duration_unit"]:
    df[c] = df[c].astype("category")
df["type_encoded"] = df["type"].cat.codes          # Movie=0, TV Show=1
df["rating_encoded"] = df["rating"].cat.codes

# %% Step 5: Create a clean dataset for further analysis
final_checks = {
    "rows": len(df),
    "columns": df.shape[1],
    "nulls (excl. movie_minutes/tv_seasons by design)": int(df.drop(columns=["movie_minutes", "tv_seasons"]).isna().sum().sum()),
    "duplicate rows": int(df.drop(columns=["genre_list"]).duplicated().sum()),
}
print(final_checks)

clean = df.copy()
clean["genre_list"] = clean["genre_list"].apply(lambda g: ", ".join(g))   # CSV-safe
clean.to_csv("../data/Netflix_Cleaned.csv", index=False)
print(clean.dtypes)
clean.head()

# %% Before / After summary visual (screenshot for submission)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].axis("off"); ax[0].set_title("Before vs After Cleaning")
rows = [["Rows", raw.shape[0], clean.shape[0]], ["Columns", raw.shape[1], clean.shape[1]],
        ["Duplicate records", 4, 0], ["Hidden missing\n('Not Given')", sum(hidden.values()) - 1, 0],
        ["date_added dtype", "text", "datetime"]]
t = ax[0].table(cellText=rows, colLabels=["Metric", "Before", "After"], loc="center", cellLoc="center")
t.scale(1, 2.2); t.auto_set_font_size(False); t.set_fontsize(10)
miss = pd.Series({"director": (raw.director == "Not Given").sum(), "country": (raw.country == "Not Given").sum()})
miss.plot.bar(ax=ax[1], color="#E50914", rot=0); ax[1].set_title("Hidden Missing Values ('Not Given') in Raw Data")
for i, v in enumerate(miss): ax[1].text(i, v, str(v), ha="center", va="bottom")
clean["year_added"].value_counts().sort_index().plot(ax=ax[2], marker="o", color="#221F1F")
ax[2].set_title("Titles Added per Year (new date feature)")
plt.tight_layout(); plt.savefig("cleaning_summary.png", dpi=130); plt.show()
