"""Generates a Power BI Project (.pbip): semantic model with the data embedded (no file paths needed), relationships, DAX measures and a one-page dashboard."""
import json, zlib, base64, uuid, os, shutil
import pandas as pd

NAME = "Netflix Data Analysis Project"
ROOT = NAME + ".pbip"
SM, RP = f"{NAME}.SemanticModel", f"{NAME}.Report"
for p in (SM, RP): shutil.rmtree(p, ignore_errors=True)
os.makedirs(SM); os.makedirs(RP)

TEXT_DATE = {"Date Added", "Date"}                      # date columns
NUM_INT = {"Release Year", "Year Added", "Genre Count", "Duration Value", "Title Count", "Years To Netflix", "Year", "Month Number", "Sort Order", "Low", "High", "Titles"}
SORT_NONE = True

def load(name):
    return pd.read_csv(f"{name}.csv", dtype=str)

def classify(col, df):
    if col in TEXT_DATE: return "date"
    if col in NUM_INT: return "int"
    try:
        pd.to_numeric(df[col].dropna()); 
        if df[col].dropna().str.match(r"^-?\d+(\.\d+)?(e[+-]?\d+)?$").all(): return "num"
    except Exception: pass
    return "text"

def mexpr(df, kinds):
    rows = [[None if pd.isna(v) else v for v in r] for r in df.itertuples(index=False)]
    raw = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    c = zlib.compressobj(9, zlib.DEFLATED, -15); z = c.compress(raw) + c.flush()
    b64 = base64.b64encode(z).decode()
    names = ", ".join(json.dumps(c) for c in df.columns)
    types = ", ".join('{%s, %s}' % (json.dumps(c), {"text": "type text", "num": "type number", "int": "type number", "date": "type date"}[kinds[c]]) for c in df.columns)
    return ["let",
            f'    Source = Table.FromRows(Json.Document(Binary.Decompress(Binary.FromText("{b64}", BinaryEncoding.Base64), Compression.Deflate)), {{{names}}}),',
            f'    #"Changed Type" = Table.TransformColumnTypes(Source, {{{types}}}, "en-US")',
            "in", '    #"Changed Type"']

MEASURES = {
 "Fact_Titles": [
  ("Total Titles", "COUNTROWS(Fact_Titles)", "#,0"),
  ("Movies", 'CALCULATE([Total Titles], Fact_Titles[Type] = "Movie")', "#,0"),
  ("TV Shows", 'CALCULATE([Total Titles], Fact_Titles[Type] = "TV Show")', "#,0"),
  ("Movie %", "DIVIDE([Movies], [Total Titles])", "0.0%"),
  ("Countries", "DISTINCTCOUNT(Fact_Titles[Primary Country])", "#,0"),
  ("Avg Movie Minutes", "AVERAGE(Fact_Titles[Movie Minutes])", "0.0"),
  ("Avg Years To Netflix", "AVERAGE(Fact_Titles[Years To Netflix])", "0.0"),
  ("Unknown Director %", 'DIVIDE(CALCULATE([Total Titles], Fact_Titles[Director Known] = "No"), [Total Titles])', "0.0%"),
 ],
 "Fact_Forecast": [("Forecast Titles", "SUM(Fact_Forecast[Titles])", "#,0")],
}
SORT_BY = {("Dim_Date", "Month"): "Month Number", ("Dim_Rating", "Rating"): "Sort Order"}

tables, order = [], ["Fact_Titles", "Bridge_Genre", "Dim_Date", "Dim_Rating", "Fact_Forecast", "Model_Metrics"]
for t in order:
    df = load(t); kinds = {c: classify(c, df) for c in df.columns}
    cols = []
    for c in df.columns:
        k = kinds[c]; col = {"name": c, "dataType": {"text": "string", "num": "double", "int": "double", "date": "dateTime"}[k],
                             "sourceColumn": c, "summarizeBy": "none", "lineageTag": str(uuid.uuid4())}
        if k == "int": col["formatString"] = "0"
        if k == "date": col["formatString"] = "Long Date"
        if (t, c) in SORT_BY: col["sortByColumn"] = SORT_BY[(t, c)]
        if t == "Dim_Date" and c == "Date": col["isKey"] = True
        cols.append(col)
    tb = {"name": t, "lineageTag": str(uuid.uuid4()), "columns": cols,
          "partitions": [{"name": t, "mode": "import", "source": {"type": "m", "expression": mexpr(df, kinds)}}]}
    if t == "Dim_Date": tb["dataCategory"] = "Time"
    if t in MEASURES:
        tb["measures"] = [{"name": n, "expression": e, "formatString": f, "lineageTag": str(uuid.uuid4())} for n, e, f in MEASURES[t]]
    tables.append(tb)

def rel(frm, fc, to, tc, both=False):
    r = {"name": str(uuid.uuid4()), "fromTable": frm, "fromColumn": fc, "toTable": to, "toColumn": tc}
    if both: r["crossFilteringBehavior"] = "bothDirections"
    return r
model = {"name": "SemanticModel", "compatibilityLevel": 1567, "model": {
    "culture": "en-US", "dataAccessOptions": {"legacyRedirects": True, "returnErrorValuesAsNull": True},
    "defaultPowerBIDataSourceVersion": "powerBI_V3", "sourceQueryCulture": "en-US", "tables": tables,
    "relationships": [rel("Fact_Titles", "Date Added", "Dim_Date", "Date"),
                      rel("Fact_Titles", "Rating", "Dim_Rating", "Rating"),
                      rel("Bridge_Genre", "Show ID", "Fact_Titles", "Show ID", both=True)],
    "annotations": [{"name": "__PBI_TimeIntelligenceEnabled", "value": "0"}]}}
json.dump(model, open(f"{SM}/model.bim", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
json.dump({"version": "1.0"}, open(f"{SM}/definition.pbism", "w"))
json.dump({"version": "1.0", "artifacts": [{"report": {"path": RP}}], "settings": {"enableAutoRecovery": True}}, open(ROOT, "w"), indent=2)
json.dump({"version": "1.0", "datasetReference": {"byPath": {"path": f"../{SM}"}, "byConnection": None}}, open(f"{RP}/definition.pbir", "w"), indent=2)

# ---------------- report page ----------------
ALIAS = {"Fact_Titles": "f", "Bridge_Genre": "b", "Dim_Date": "d", "Fact_Forecast": "p"}
def sel(kind, ent, prop):
    expr = {"Expression": {"SourceRef": {"Source": ALIAS[ent]}}, "Property": prop}
    return {("Column" if kind == "c" else "Measure"): expr, "Name": f"{ent}.{prop}"}
def lit(s): return {"expr": {"Literal": {"Value": "'" + s + "'"}}}
def visual(vt, x, y, w, h, roles, title=None, order_by=None, extra=None):
    ents = []; selects = []; proj = {}
    for role, items in roles.items():
        proj[role] = []
        for kind, ent, prop in items:
            if ent not in ents: ents.append(ent)
            q = f"{ent}.{prop}"; proj[role].append({"queryRef": q, **({"active": True} if role in ("Category", "Values") and kind == "c" else {})})
            if not any(s["Name"] == q for s in selects): selects.append(sel(kind, ent, prop))
    pq = {"Version": 2, "From": [{"Name": ALIAS[e], "Entity": e, "Type": 0} for e in ents], "Select": selects}
    if order_by:
        k, e, p = order_by; pq["OrderBy"] = [{"Direction": 2, "Expression": sel(k, e, p)[("Column" if k == "c" else "Measure")]}]
    sv = {"visualType": vt, "projections": proj, "prototypeQuery": pq, "drillFilterOtherVisuals": True}
    if title: sv["vcObjects"] = {"title": [{"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}, "text": lit(title)}}]}
    if extra: sv.update(extra)
    vid = uuid.uuid4().hex[:20]
    cfg = {"name": vid, "layouts": [{"id": 0, "position": {"x": x, "y": y, "z": 0, "width": w, "height": h}}], "singleVisual": sv}
    return {"config": json.dumps(cfg, separators=(",", ":")), "filters": "[]", "height": h, "width": w, "x": x, "y": y, "z": 0}

M = lambda ent, p: ("m", ent, p); C = lambda ent, p: ("c", ent, p)
dropdown = {"objects": {"data": [{"properties": {"mode": lit("Dropdown")}}]}}
vis = []
head = {"visualType": "textbox", "objects": {"general": [{"properties": {"paragraphs": [{"textRuns": [{"value": NAME, "textStyle": {"fontWeight": "bold", "fontSize": "24pt", "color": "#E50914"}}]}]}}]}}
vis.append({"config": json.dumps({"name": uuid.uuid4().hex[:20], "layouts": [{"id": 0, "position": {"x": 20, "y": 10, "z": 0, "width": 720, "height": 55}}], "singleVisual": head}, separators=(",", ":")), "filters": "[]", "height": 55, "width": 720, "x": 20, "y": 10, "z": 0})
vis.append(visual("slicer", 760, 10, 230, 55, {"Values": [C("Fact_Titles", "Type")]}, extra=dropdown))
vis.append(visual("slicer", 1010, 10, 250, 55, {"Values": [C("Fact_Titles", "Audience")]}, extra=dropdown))
for i, (m, t) in enumerate([("Total Titles", "Total titles"), ("Movie %", "Movie share"), ("Countries", "Countries"), ("Unknown Director %", "Director missing")]):
    vis.append(visual("card", 20 + i * 315, 75, 295, 85, {"Values": [M("Fact_Titles", m)]}, title=t))
W, Y1, Y2, H1, H2 = 410, 170, 430, 250, 270
vis.append(visual("columnChart", 20, Y1, W, H1, {"Category": [C("Fact_Titles", "Year Added")], "Series": [C("Fact_Titles", "Type")], "Y": [M("Fact_Titles", "Total Titles")]}, title="Titles added per year (2021 partial)"))
vis.append(visual("barChart", 435, Y1, W, H1, {"Category": [C("Fact_Titles", "Country (Top 10)")], "Y": [M("Fact_Titles", "Total Titles")]}, title="Top 10 countries", order_by=M("Fact_Titles", "Total Titles")))
vis.append(visual("barChart", 850, Y1, W, H1, {"Category": [C("Bridge_Genre", "Genre (Top 10)")], "Y": [M("Fact_Titles", "Total Titles")]}, title="Top 10 genres", order_by=M("Fact_Titles", "Total Titles")))
vis.append(visual("donutChart", 20, Y2, W, H2, {"Category": [C("Fact_Titles", "Audience")], "Y": [M("Fact_Titles", "Total Titles")]}, title="Audience mix"))
vis.append(visual("columnChart", 435, Y2, W, H2, {"Category": [C("Dim_Date", "Month")], "Y": [M("Fact_Titles", "Total Titles")]}, title="Additions by month"))
vis.append(visual("lineChart", 850, Y2, W, H2, {"Category": [C("Fact_Forecast", "Year")], "Series": [C("Fact_Forecast", "Series")], "Y": [M("Fact_Forecast", "Forecast Titles")]}, title="Release volume: actual vs forecast"))

report = {"config": json.dumps({"version": "5.53", "themeCollection": {"baseTheme": {"name": "CY24SU06", "version": "5.55", "type": 2}},
                                "activeSectionIndex": 0, "defaultDrillFilterOtherVisuals": True,
                                "settings": {"useNewFilterPaneExperience": True, "allowChangeFilterTypes": True, "useStylableVisualContainerHeader": True}}, separators=(",", ":")),
          "layoutOptimization": 0,
          "resourcePackages": [{"resourcePackage": {"disabled": False, "items": [{"name": "CY24SU06", "path": "BaseThemes/CY24SU06.json", "type": 202}], "name": "SharedResources", "type": 2}}],
          "sections": [{"config": "{}", "displayName": "Netflix Data Analysis", "displayOption": 1, "filters": "[]", "height": 720.0, "name": "ReportSection1", "visualContainers": vis, "width": 1280.0}]}
json.dump(report, open(f"{RP}/report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
open(".gitignore", "w").write("**/.pbi/\n*.pbix.bak\n")
print("built", ROOT, [t["name"] for t in tables], len(vis), "visuals")
