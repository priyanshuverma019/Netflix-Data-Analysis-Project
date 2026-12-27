# %% [markdown]
# # Task 3 – Recommendation System Analysis (Netflix Dataset)
# **Netflix Data Analysis Project – Data Science Project** · Author: YOUR NAME
# Content-based recommender using TF-IDF + cosine similarity.
# Note: the dataset has no plot descriptions, so features come from genres, director, country, rating and type.

# %% Step 1: Extract relevant content features
import re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RED, DARK = "#E50914", "#221F1F"
df = pd.read_csv("../data/Netflix_Cleaned.csv").reset_index(drop=True)
df["genre_set"] = df["genre_list"].str.split(", ").apply(set)
print(df[["title", "type", "director", "country", "rating", "listed_in"]].head())

# %% Step 2: Text preprocessing
def tokens(text, sep=","):
    """Split a multi-value field, lowercase, strip punctuation, join words so 'Sci-Fi & Fantasy' stays one token."""
    if pd.isna(text) or text == "Unknown":
        return []
    return [re.sub(r"[^a-z0-9]+", "", p.lower()) for p in str(text).split(sep) if p.strip()]

df["t_genre"] = df["listed_in"].apply(tokens)
df["t_dir"] = df["director"].apply(lambda x: ["dir_" + t for t in tokens(x)])
df["t_country"] = df["country"].apply(lambda x: ["ctry_" + t for t in tokens(x)])
df["t_rating"] = df["rating"].apply(lambda x: ["rate_" + re.sub(r"[^a-z0-9]", "", x.lower())])
df["t_type"] = df["type"].apply(lambda x: ["type_" + re.sub(r"\s", "", x.lower())])

def build_soup(row, weights):
    parts = []
    for col, w in weights.items():
        parts += row[col] * w            # repeat tokens to weight a feature
    return " ".join(parts)

# %% Step 3: Calculate content similarity (TF-IDF + cosine)
def build_model(weights):
    soup = df.apply(lambda r: build_soup(r, weights), axis=1)
    tfidf = TfidfVectorizer(token_pattern=r"\S+")
    mat = tfidf.fit_transform(soup)
    return mat, cosine_similarity(mat)

FULL = {"t_genre": 3, "t_dir": 2, "t_country": 1, "t_rating": 1, "t_type": 2}
tfidf_matrix, sim = build_model(FULL)
print("TF-IDF matrix:", tfidf_matrix.shape, "| Similarity matrix:", sim.shape)

# %% Step 4: Generate recommendations for selected titles
idx = pd.Series(df.index, index=df["title"].str.lower()).drop_duplicates()

def recommend(title, n=5, sim_matrix=None):
    sim_matrix = sim if sim_matrix is None else sim_matrix
    key = title.lower().strip()
    if key not in idx:
        close = df[df["title"].str.lower().str.contains(key, regex=False)]["title"].head(5).tolist()
        return f"'{title}' not found. Did you mean: {close}" if close else f"'{title}' not found."
    i = idx[key]
    scores = sorted(enumerate(sim_matrix[i]), key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != i][:n]
    out = df.iloc[[s[0] for s in scores]][["title", "type", "listed_in", "country", "rating"]].copy()
    out.insert(1, "similarity", [round(s[1], 3) for s in scores])
    return out.reset_index(drop=True)

demo_titles = ["Ganglands", "Midnight Mass", "Stranger Things", "The Irishman", "Peaky Blinders"]
demo_titles = [t for t in demo_titles if t.lower() in idx.index][:4] or df["title"].sample(4, random_state=1).tolist()
for t in demo_titles:
    row = df[df.title == t].iloc[0]
    print(f"\n=== If you liked: {t} ({row['type']}, {row['listed_in']}) ===")
    print(recommend(t).to_string())

# %% Step 5: Evaluate recommendation quality
# Metrics (top-5 per title): genre Jaccard overlap, precision@5 (shares >=1 genre), same-type rate.
# Compared with a random baseline. Because genre is part of the FULL model, we also test a
# genre-blind model (director + country + rating + type only) and check how well it recovers genres: a non-circular test.
rng = np.random.default_rng(42)
sample = rng.choice(len(df), 1500, replace=False)
K = 5

def evaluate(sim_matrix, random_baseline=False):
    jac, prec, same_type = [], [], []
    for i in sample:
        if random_baseline:
            top = rng.choice([j for j in rng.choice(len(df), K + 1, replace=False) if j != i][:K], K, replace=False)
        else:
            row = sim_matrix[i].copy(); row[i] = -1
            top = np.argsort(row)[::-1][:K]
        g = df.at[i, "genre_set"]
        js = [len(g & df.at[j, "genre_set"]) / len(g | df.at[j, "genre_set"]) for j in top]
        jac.append(np.mean(js)); prec.append(np.mean([x > 0 for x in js]))
        same_type.append(np.mean([df.at[j, "type"] == df.at[i, "type"] for j in top]))
    return {"Genre Jaccard@5": np.mean(jac), "Precision@5 (>=1 shared genre)": np.mean(prec), "Same-type rate@5": np.mean(same_type)}

_, sim_noGenre = build_model({"t_dir": 2, "t_country": 1, "t_rating": 1, "t_type": 2})
_, sim_genreOnly = build_model({"t_genre": 1})

results = pd.DataFrame({
    "Random baseline": evaluate(None, random_baseline=True),
    "Genre-blind (dir+country+rating+type)": evaluate(sim_noGenre),
    "Genre only": evaluate(sim_genreOnly),
    "Full model (weighted)": evaluate(sim),
}).T.round(3)
print(results)

# Coverage: share of catalogue that ever appears in someone's top-5 (diversity check)
cov = set()
for i in sample:
    row = sim[i].copy(); row[i] = -1
    cov.update(np.argsort(row)[::-1][:K])
print(f"\nCatalogue coverage from {len(sample)} sampled titles: {len(cov)/len(df)*100:.1f}%")

fig, ax = plt.subplots(figsize=(11, 5))
results.plot(kind="bar", ax=ax, color=[RED, DARK, "#B1060F"], rot=15)
ax.set_title("Recommendation Quality (top-5, 1,500 sampled titles)"); ax.set_ylabel("Score")
plt.tight_layout(); plt.savefig("charts/recommender_evaluation.png", dpi=130); plt.show()

# Sample recommendation visual
t = demo_titles[0]; rec = recommend(t)
fig, ax = plt.subplots(figsize=(9, 3.5))
sns.barplot(x=rec["similarity"], y=rec["title"], color=RED, ax=ax)
ax.set_title(f"Top 5 recommendations for '{t}'"); ax.set_xlabel("Cosine similarity")
plt.tight_layout(); plt.savefig("charts/sample_recommendations.png", dpi=130); plt.show()

results.to_csv("evaluation_results.csv")
