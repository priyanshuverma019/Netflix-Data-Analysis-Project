"""Converts each task script (cells marked with '# %%') into a Jupyter notebook placed next to it."""
import json, glob, os
NAMES = {"task1_cleaning.py": "Task1_Data_Cleaning", "task2_eda.py": "Task2_EDA", "task3_recommender.py": "Task3_Recommendation_System",
         "task4_trend_prediction.py": "Task4_Trend_Prediction", "task5_classification.py": "Task5_Classification_Model"}
for path in glob.glob(os.path.join(os.path.dirname(__file__), "..", "task*", "*.py")):
    base = os.path.basename(path)
    if base not in NAMES: continue
    cells, cur, kind = [], [], "code"
    def flush():
        global cur
        t = "".join(cur).strip("\n")
        if t:
            if kind == "markdown":
                t = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in t.split("\n"))
                cells.append({"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)})
            else:
                cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(True)})
        cur = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("# %%"):
            flush(); kind = "markdown" if "[markdown]" in line else "code"
            if kind == "code" and line.strip() != "# %%": cur.append("# " + line[5:].strip() + "\n")
        else: cur.append(line)
    flush()
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(os.path.dirname(path), NAMES[base] + ".ipynb")
    json.dump(nb, open(out, "w", encoding="utf-8"), indent=1); print("wrote", out)
