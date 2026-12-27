# Netflix Data Analysis Project

**Author:** Priyanshu Kumar Verma

**Dataset:** `data/Dataset.csv` – 8,790 Netflix titles (movies and TV shows, added 2008 – Sep 2021)

An end-to-end data science project on the Netflix catalogue: cleaning, exploration, a recommender, trend forecasting, audience classification, and a business dashboard. Built with Python (pandas, matplotlib, seaborn, scikit-learn), plus an interactive HTML dashboard and a Power BI-ready data model.

## Results at a glance

| # | Task | Key result |
|---|---|---|
| 1 | Data Cleaning & Preprocessing | 8,790 → 8,786 rows. Found hidden missing values written as "Not Given" (2,588 directors, 287 countries), removed 4 duplicates, parsed dates, split duration, added 17 features. |
| 2 | Exploratory Data Analysis | 69.7% movies / 30.3% TV shows; peak additions in 2019 (2,013 titles); US, India and UK lead; TV-MA is the most common rating. |
| 3 | Recommendation System | Content-based TF-IDF + cosine similarity. A genre-blind version finds same-genre titles ~3× more often than random (Jaccard 0.286 vs 0.099). |
| 4 | Trend Prediction | Release volume peaked at 1,144 titles (2018). Best model by rolling-origin validation: Holt damped trend, forecast 884 → 714 titles/year for 2021–2025. |
| 5 | ML Classification | Predicts audience (Kids / Teens / Adults); tuned Random Forest reaches ~72% accuracy vs a 46% baseline. |
| 6 | Business Insights Dashboard | Interactive dashboard, 7 data-backed recommendations, and a Power BI data model. |

## Repository structure
```
data/                         Dataset.csv (raw) and Netflix_Cleaned.csv (output of Task 1)
task1_data_cleaning/          cleaning script + notebook + summary chart
task2_eda/                    EDA script + notebook + 8 charts
task3_recommendation_system/  recommender + evaluation
task4_trend_prediction/       forecasting models + forecast CSVs
task5_classification_model/   classifiers + model comparison
task6_business_dashboard/     netflix_dashboard.html (open in any browser) + build script
powerbi/                      Power BI project (.pbip), star-schema tables, theme, DAX measures, guide
tools/make_notebooks.py       converts the task scripts into notebooks
```

## How to run
```bash
pip install -r requirements.txt
cd task1_data_cleaning && python task1_cleaning.py     # creates data/Netflix_Cleaned.csv (run this first)
cd ../task2_eda && python task2_eda.py                 # then tasks 2-5 in any order, then task 6
```
Each task is also available as a notebook (`.ipynb`) in its folder; open them in Jupyter or VS Code and run all cells.

## Highlights

**Task 1 – cleaning:** the dataset had no standard nulls, but missing values were hidden as the text "Not Given". Treating those correctly was the main cleaning step.
![cleaning](task1_data_cleaning/cleaning_summary.png)

**Task 2 – EDA**
![trends](task2_eda/charts/04_yearly_trends.png)
![countries and genres](task2_eda/charts/02_top_countries_genres.png)

**Task 3 – recommender evaluation** (genre-blind row is the fair, non-circular test)
![recommender](task3_recommendation_system/charts/recommender_evaluation.png)

**Task 4 – forecast** (a single hold-out misled model choice because the series peaks in 2018, so rolling-origin validation was used)
![forecast](task4_trend_prediction/charts/03_forecast.png)

**Task 5 – classification** (`rating` excluded to prevent target leakage; final model chosen by cross-validation, not the test set)
![confusion](task5_classification_model/charts/02_confusion_matrix.png)

## Business recommendations (Task 6)
1. Shift investment toward series – TV was 46% of 2020 releases vs roughly 20–27% in the early 2010s.
2. Expand international catalogues (India, South Korea, Japan, Spain, Mexico).
3. Grow kids and family content (only ~10% of the catalogue).
4. Prioritise quality over volume as release volume stabilises.
5. Add teen-focused titles – Teens is the hardest audience class to separate from Adults.
6. Align marketing with July, the busiest month for additions.
7. Improve metadata – 29% of titles have no director listed.

## Dashboards
- **Interactive HTML dashboard:** `task6_business_dashboard/netflix_dashboard.html` (needs internet for the Chart.js library).
- **Power BI:** open `powerbi/Netflix Data Analysis Project.pbip` in Power BI Desktop (data is embedded). If you prefer to build it manually, `powerbi/Netflix_PowerBI_Data.xlsx` and `powerbi/POWERBI_GUIDE.md` have the tables, relationships and DAX measures. Add screenshots to a `screenshots/` folder.

## Limitations
- Counts describe this dataset sample, not Netflix's full catalogue; there are no viewing or revenue figures.
- The dataset has no plot descriptions, so the recommender uses genre, director, country, rating and type only.
- Forecasts are trend-based and cannot anticipate events such as production disruptions.
- 2021 is a partial year (data ends 25 Sep 2021) and was excluded from model fitting.
