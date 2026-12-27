# %% [markdown]
# # Task 5 – Machine Learning Classification Model (Netflix Dataset)
# **Netflix Data Analysis Project – Data Science Project** · Author: YOUR NAME
#
# **Goal:** predict a title's *audience category* (Kids / Teens / Adults) from its other attributes.
#
# **Leakage control:** `rating` and `rating_encoded` are excluded because the target is derived from them.
# (Predicting Movie vs TV Show was avoided: duration units and genre names such as "TV Dramas" give the answer away.)

# %% Step 1: Select and prepare features
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

RED, DARK = "#E50914", "#221F1F"
df = pd.read_csv("../data/Netflix_Cleaned.csv")
df = df[df["audience"] != "Unrated"].reset_index(drop=True)      # 'Unrated' has no real audience meaning
print("Target distribution:\n", df["audience"].value_counts(), "\n", (df["audience"].value_counts(normalize=True) * 100).round(1))

# Genre multi-hot (genres appearing in >= 50 titles)
genres = df["genre_list"].str.split(", ")
mlb = MultiLabelBinarizer(); G = pd.DataFrame(mlb.fit_transform(genres), columns=["genre_" + c for c in mlb.classes_])
G = G.loc[:, G.sum() >= 50]

# Country (top 15 primary countries, rest = Other)
top_c = df["primary_country"].value_counts().head(15).index
C = pd.get_dummies(df["primary_country"].where(df["primary_country"].isin(top_c), "Other"), prefix="country")

num = pd.DataFrame({
    "is_tv_show": (df["type"] == "TV Show").astype(int),
    "release_year": df["release_year"], "year_added": df["year_added"], "lag_years": df["lag_years"],
    "duration_value": df["duration_value"], "num_genres": df["num_genres"],
    "director_known": (df["director"] != "Unknown").astype(int), "country_known": (df["country"] != "Unknown").astype(int),
})
X = pd.concat([num, G, C], axis=1).astype(float)
y = df["audience"].astype(str)
print("Feature matrix:", X.shape)

# %% Step 2: Split data into training and testing sets (stratified 80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print("Train:", X_train.shape, "Test:", X_test.shape)

# %% Step 3: Train classification models
models = {
    "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "KNN (k=15)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42),
    "Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
fitted, rows = {}, []
for name, m in models.items():
    cv_f1 = cross_val_score(m, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1).mean()
    m.fit(X_train, y_train); fitted[name] = m
    p = m.predict(X_test)
    rows.append({"Model": name, "CV macro-F1": cv_f1, "Test accuracy": accuracy_score(y_test, p),
                 "Test macro-F1": f1_score(y_test, p, average="macro"), "Test weighted-F1": f1_score(y_test, p, average="weighted")})
    print(f"{name:28s} CV F1={cv_f1:.3f}  test acc={rows[-1]['Test accuracy']:.3f}  test macro-F1={rows[-1]['Test macro-F1']:.3f}")

# %% Step 4: Evaluate model performance (light tuning of the strongest tree-based model)
res = pd.DataFrame(rows).set_index("Model").round(3)
cand = res.drop("Baseline (majority class)")["CV macro-F1"].idxmax()
print("\nBest by cross-validation:", cand)

grid = GridSearchCV(RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=42),
                    {"n_estimators": [200, 400], "max_depth": [None, 12, 20], "min_samples_leaf": [1, 3]},
                    cv=cv, scoring="f1_macro", n_jobs=-1).fit(X_train, y_train)
print("Tuned Random Forest params:", grid.best_params_, "| CV macro-F1:", round(grid.best_score_, 3))
tuned = grid.best_estimator_; p = tuned.predict(X_test)
res.loc["Random Forest (tuned)"] = [grid.best_score_, accuracy_score(y_test, p), f1_score(y_test, p, average="macro"), f1_score(y_test, p, average="weighted")]
fitted["Random Forest (tuned)"] = tuned
res = res.round(3).sort_values("CV macro-F1", ascending=False)
print(res.to_string())

# Final model is chosen on cross-validation (training data only), not on the test set, to avoid optimistic bias
best_name = res.drop("Baseline (majority class)")["CV macro-F1"].idxmax(); best = fitted[best_name]; pred = best.predict(X_test)
print(f"\nFinal model: {best_name}\n"); print(classification_report(y_test, pred))

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Reds", ax=ax[0], colorbar=False); ax[0].set_title(f"Confusion Matrix - {best_name}")
ConfusionMatrixDisplay.from_predictions(y_test, pred, normalize="true", cmap="Reds", values_format=".2f", ax=ax[1], colorbar=False); ax[1].set_title("Normalised (recall per class)")
plt.tight_layout(); plt.savefig("charts/02_confusion_matrix.png", dpi=130); plt.show()

# %% Step 5: Compare model accuracy
plot = res[["Test accuracy", "Test macro-F1"]].sort_values("Test macro-F1")
ax = plot.plot(kind="barh", figsize=(10, 5.5), color=[DARK, RED]); ax.set_title("Model Comparison (test set)"); ax.set_xlabel("Score"); ax.set_xlim(0, 1)
for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=8, padding=2)
plt.tight_layout(); plt.savefig("charts/01_model_comparison.png", dpi=130); plt.show()

# Feature importance (Random Forest)
rf = fitted["Random Forest (tuned)"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(15)
plt.figure(figsize=(9, 5.5)); sns.barplot(x=imp.values, y=imp.index.str.replace("genre_", "").str.replace("country_", "country: "), color=RED)
plt.title("Top 15 Feature Importances (Random Forest)"); plt.tight_layout(); plt.savefig("charts/03_feature_importance.png", dpi=130); plt.show()

res.to_csv("model_comparison.csv")
# (model saving omitted: the file is ~29 MB, above the 25 MB GitHub web-upload limit)
print("\nTop features:\n", imp.head(8))
