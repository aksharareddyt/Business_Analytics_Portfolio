"""
Walmart sell-out dashboard - data preparation, forecast and promo analysis.

Input : data/raw/walmart_merged_dataset.csv  (store x department x week, Feb 2010 - Oct 2012)
Output: model/*.csv  (intermediate star-schema tables used by export_tableau.py) + model/analysis_summary.json

Run   : python pipeline/prepare_data.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "walmart_merged_dataset.csv"
OUT = ROOT / "model"
OUT.mkdir(exist_ok=True)

TRACKED_FROM = pd.Timestamp("2011-11-11")   # first week with markdown data
CUTOFF = pd.Timestamp("2012-04-27")         # last training week; 26 weeks held out
LY = pd.Timedelta(days=364)                 # same week last year (Friday -> Friday)

HOLIDAYS = {
    "2010-02-12": "Super Bowl", "2010-09-10": "Labor Day",
    "2010-11-26": "Thanksgiving", "2010-12-31": "Christmas",
    "2011-02-11": "Super Bowl", "2011-09-09": "Labor Day",
    "2011-11-25": "Thanksgiving", "2011-12-30": "Christmas",
    "2012-02-10": "Super Bowl", "2012-09-07": "Labor Day",
}

# The dataset's holiday flag marks the week ending Dec 31/30 as "Christmas" but NOT the peak
# pre-Christmas week, so an explicit extra event is added to the calendar.
EVENTS = dict(HOLIDAYS)
EVENTS.update({"2010-12-24": "Pre-Christmas Peak", "2011-12-23": "Pre-Christmas Peak"})

summary = {}

# --------------------------------------------------------------------------- load
df = pd.read_csv(RAW, parse_dates=["Date"])
md_cols = [f"MarkDown{i}" for i in range(1, 6)]
df["Markdown_Total"] = df[md_cols].fillna(0).clip(lower=0).sum(axis=1)
df["Promo_Flag"] = ((df["Date"] >= TRACKED_FROM) & (df["Markdown_Total"] > 0)).astype(int)
df["Markdown_Tracked"] = (df["Date"] >= TRACKED_FROM).astype(int)
df["Is_Return_Week"] = (df["Weekly_Sales"] < 0).astype(int)
df["IsHoliday"] = df["IsHoliday"].astype(int)

summary["rows"] = int(len(df))
summary["weeks"] = int(df["Date"].nunique())
summary["first_week"] = str(df["Date"].min().date())
summary["last_week"] = str(df["Date"].max().date())
summary["negative_sales_rows"] = int((df["Weekly_Sales"] < 0).sum())

# --------------------------------------------------------------------------- dimensions
# dim_date: daily calendar so DATEADD/time-intelligence works; facts join on week-ending Friday
days = pd.date_range("2010-01-01", "2012-12-31", freq="D")
dim_date = pd.DataFrame({"Date": days})
dim_date["Year"] = dim_date["Date"].dt.year
dim_date["Quarter"] = "Q" + dim_date["Date"].dt.quarter.astype(str)
dim_date["Month Number"] = dim_date["Date"].dt.month
dim_date["Month"] = dim_date["Date"].dt.strftime("%b")
dim_date["Year-Month"] = dim_date["Date"].dt.strftime("%Y-%m")
dim_date["Week Ending (Fri)"] = dim_date["Date"] + pd.to_timedelta((4 - dim_date["Date"].dt.weekday) % 7, unit="D")
dim_date["Is Sales Week"] = dim_date["Date"].isin(df["Date"].unique()).astype(int)
dim_date["Holiday Week"] = dim_date["Date"].dt.strftime("%Y-%m-%d").map(HOLIDAYS).fillna("None")
dim_date["Event Week"] = dim_date["Date"].dt.strftime("%Y-%m-%d").map(EVENTS).fillna("None")
dim_date["Season"] = dim_date["Month Number"].map(
    {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
     6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"})
dim_date.to_csv(OUT / "dim_date.csv", index=False)

# dim_store: the dataset has no geography, so "Market" = store type (A/B/C)
stores = df.groupby("Store").agg(Type=("Type", "first"), Size=("Size", "first")).reset_index()
stores["Market"] = "Market " + stores["Type"]
stores["Store Name"] = "Store " + stores["Store"].astype(str).str.zfill(2)
stores["Size Tier"] = pd.qcut(stores["Size"], 3, labels=["Small", "Medium", "Large"]).astype(str)
stores = stores.rename(columns={"Size": "Store Size (sq ft)"})[
    ["Store", "Store Name", "Market", "Store Size (sq ft)", "Size Tier"]]
stores.to_csv(OUT / "dim_store.csv", index=False)

# dim_category: departments are anonymised numbers; add ABC tier by cumulative sales share
cat = df.groupby("Dept")["Weekly_Sales"].sum().sort_values(ascending=False).reset_index()
cat["Share"] = cat["Weekly_Sales"] / cat["Weekly_Sales"].sum()
cat["Cum Share"] = cat["Share"].cumsum()
cat["Category Tier"] = np.where(cat["Cum Share"] <= 0.70, "A (top 70% of sales)",
                        np.where(cat["Cum Share"] <= 0.90, "B (next 20%)", "C (last 10%)"))
cat["Category"] = "Dept " + cat["Dept"].astype(str).str.zfill(2)
cat["Sales Rank"] = np.arange(1, len(cat) + 1)
cat[["Dept", "Category", "Category Tier", "Sales Rank"]].to_csv(OUT / "dim_category.csv", index=False)

# --------------------------------------------------------------------------- fact_sales
fact = df[["Store", "Dept", "Date", "Weekly_Sales", "IsHoliday",
           "Promo_Flag", "Markdown_Tracked", "Is_Return_Week",
           "Temperature", "Fuel_Price", "CPI", "Unemployment"]].copy()
fact = fact.rename(columns={"Weekly_Sales": "Sales", "IsHoliday": "Holiday Flag"})
fact.to_csv(OUT / "fact_sales.csv", index=False, date_format="%Y-%m-%d")

# --------------------------------------------------------------------------- headline KPIs
s = df[["Store", "Dept", "Date", "Weekly_Sales"]].copy()
s_ly = s.copy()
s_ly["Date"] = s_ly["Date"] + LY
s_ly = s_ly.rename(columns={"Weekly_Sales": "Sales_LY"})
m = s.merge(s_ly, on=["Store", "Dept", "Date"], how="left")   # sales + same week last year

by_year = df.groupby(df["Date"].dt.year)["Weekly_Sales"].sum()
summary["sales_by_calendar_year"] = {int(k): round(float(v)) for k, v in by_year.items()}

# comparable-week YoY (only weeks that have a last-year twin, matched on store-dept)
both = m.dropna(subset=["Sales_LY"])
for yr in (2011, 2012):
    b = both[both["Date"].dt.year == yr]
    summary[f"yoy_{yr}_matched"] = round(float(b["Weekly_Sales"].sum() / b["Sales_LY"].sum() - 1), 4)
    summary[f"yoy_{yr}_weeks"] = int(b["Date"].nunique())

mk = both.merge(stores[["Store", "Market"]], on="Store")
yoy_mkt = {}
for yr in (2011, 2012):
    b = mk[mk["Date"].dt.year == yr].groupby("Market")[["Weekly_Sales", "Sales_LY"]].sum()
    yoy_mkt[yr] = (b["Weekly_Sales"] / b["Sales_LY"] - 1).round(4).to_dict()
summary["yoy_by_market"] = {int(k): v for k, v in yoy_mkt.items()}

mkt = df.merge(stores[["Store", "Market", "Store Size (sq ft)"]], on="Store")
mt = mkt.groupby("Market").agg(sales=("Weekly_Sales", "sum"), stores=("Store", "nunique"))
mt["share"] = mt["sales"] / mt["sales"].sum()
sq = mkt.groupby(["Market", "Store"]).agg(s=("Weekly_Sales", "sum"), sz=("Store Size (sq ft)", "first")).reset_index()
sq_m = sq.groupby("Market").apply(lambda g: g["s"].sum() / g["sz"].sum()).round(1)
mt["sales_per_sqft"] = sq_m
summary["market"] = {k: {kk: (round(float(vv), 4) if kk == "share" else round(float(vv), 1))
                         for kk, vv in row.items()} for k, row in mt.iterrows()}

# categories
cat_sales = df.groupby("Dept")["Weekly_Sales"].sum().sort_values(ascending=False)
tot = cat_sales.sum()
summary["top10_depts"] = {int(k): round(float(v / tot), 4) for k, v in cat_sales.head(10).items()}
summary["bottom10_depts"] = {int(k): round(float(v / tot), 5) for k, v in cat_sales.tail(10).items()}
summary["top10_share"] = round(float(cat_sales.head(10).sum() / tot), 4)
summary["depts_for_70pct"] = int((cat["Cum Share"] <= 0.70).sum() + 1)
summary["depts_total"] = int(len(cat))

# store concentration
st_sales = df.groupby("Store")["Weekly_Sales"].sum().sort_values(ascending=False)
summary["top5_stores"] = {int(k): round(float(v / tot), 4) for k, v in st_sales.head(5).items()}
summary["bottom5_stores"] = {int(k): round(float(v / tot), 4) for k, v in st_sales.tail(5).items()}

# holiday and seasonality
dfh = df.assign(h=df["Date"].dt.strftime("%Y-%m-%d").map(HOLIDAYS))
wk = df.groupby("Date")["Weekly_Sales"].sum()
base = wk[~wk.index.strftime("%Y-%m-%d").isin(list(HOLIDAYS))].median()
hol = wk[wk.index.strftime("%Y-%m-%d").isin(list(HOLIDAYS))]
summary["median_normal_week_sales"] = round(float(base))
summary["holiday_week_index_vs_normal"] = {
    HOLIDAYS[d.strftime("%Y-%m-%d")] + " " + str(d.year): round(float(v / base), 3) for d, v in hol.items()}
pre_xmas = wk[(wk.index.month == 12) & (wk.index.day <= 24)]
summary["pre_christmas_week_index"] = {str(d.date()): round(float(v / base), 3) for d, v in pre_xmas.items()}

# returns / negative sales
neg = df[df["Weekly_Sales"] < 0]
summary["negative_sales_depts_top"] = {int(k): int(v) for k, v in neg["Dept"].value_counts().head(5).items()}
summary["negative_sales_total"] = round(float(neg["Weekly_Sales"].sum()))

# --------------------------------------------------------------------------- forecast vs actual
train = s[s["Date"] <= CUTOFF].merge(s_ly[["Store", "Dept", "Date", "Sales_LY"]], on=["Store", "Dept", "Date"], how="left")
last13 = train[train["Date"] > CUTOFF - pd.Timedelta(weeks=13)].dropna(subset=["Sales_LY"])
g = last13.groupby(["Store", "Dept"]).agg(cur=("Weekly_Sales", "sum"), ly=("Sales_LY", "sum")).reset_index()
g["Trend Factor"] = np.where((g["cur"] > 0) & (g["ly"] > 0), (g["cur"] / g["ly"]).clip(0.7, 1.3), 1.0)

test = m[m["Date"] > CUTOFF].merge(g[["Store", "Dept", "Trend Factor"]], on=["Store", "Dept"], how="left")
test["Trend Factor"] = test["Trend Factor"].fillna(1.0)
test = test.rename(columns={"Weekly_Sales": "Actual", "Sales_LY": "Forecast Seasonal Naive"})
test["Forecast Trend Adjusted"] = test["Forecast Seasonal Naive"] * test["Trend Factor"]
fc = test.dropna(subset=["Forecast Seasonal Naive"]).copy()
fc[["Store", "Dept", "Date", "Actual", "Forecast Seasonal Naive", "Forecast Trend Adjusted"]].to_csv(
    OUT / "fact_forecast.csv", index=False, date_format="%Y-%m-%d")


def wmape(a, f):
    return float(np.abs(a - f).sum() / np.abs(a).sum())


def bias(a, f):
    return float((f.sum() - a.sum()) / a.sum())


fc = fc.merge(stores[["Store", "Market"]], on="Store")
fcm = {"test_weeks": int(fc["Date"].nunique()), "rows": int(len(fc)),
       "coverage_of_actual": round(float(fc["Actual"].sum() / test["Actual"].sum()), 4)}
for col in ("Forecast Seasonal Naive", "Forecast Trend Adjusted"):
    key = "naive" if "Naive" in col else "trend"
    fcm[key] = {
        "wmape_store_dept_week": round(wmape(fc["Actual"], fc[col]), 4),
        "bias_total": round(bias(fc["Actual"], fc[col]), 4),
    }
    sw = fc.groupby(["Store", "Date"])[["Actual", col]].sum()
    fcm[key]["wmape_store_week"] = round(wmape(sw["Actual"], sw[col]), 4)
    tw = fc.groupby("Date")[["Actual", col]].sum()
    fcm[key]["wmape_total_week"] = round(wmape(tw["Actual"], tw[col]), 4)
    fcm[key]["by_market_wmape_store_week"] = {
        mk_: round(wmape(x["Actual"], x[col]), 4)
        for mk_, x in fc.groupby(["Market", "Store", "Date"])[["Actual", col]].sum().reset_index().groupby("Market")}
summary["forecast"] = fcm

# --------------------------------------------------------------------------- promo uplift (markdown intensity)
# Markdown data exists only from 2011-11-11 and is positive in EVERY store-week, so there is no
# "no-promo" control period. Instead compare stores with high vs low markdown intensity in the same
# week, using year-over-year growth so each store is compared with its own history.
sw = both.groupby(["Store", "Date"])[["Weekly_Sales", "Sales_LY"]].sum().reset_index()
sw["YoY"] = sw["Weekly_Sales"] / sw["Sales_LY"] - 1
mdw = df.groupby(["Store", "Date"]).agg(md=("Markdown_Total", "first"), size=("Size", "first"),
                                        hol=("IsHoliday", "first")).reset_index()
sw = sw.merge(mdw, on=["Store", "Date"])
sw["Intensity"] = sw["md"] / sw["size"] * 1000           # markdown $ per 1,000 sq ft
tr = sw[sw["Date"] >= TRACKED_FROM].copy()

# store baseline YoY from the pre-tracking window (Feb-Nov 2011 vs 2010) removes store-specific trend
base_yoy = sw[(sw["Date"] < TRACKED_FROM)].groupby("Store")["YoY"].mean().rename("Base YoY")
tr = tr.merge(base_yoy, on="Store", how="left")
tr["Excess YoY"] = tr["YoY"] - tr["Base YoY"]
tr["Tercile"] = tr.groupby("Date")["Intensity"].transform(
    lambda x: pd.qcut(x.rank(method="first"), 3, labels=["Low", "Mid", "High"]))
nh = tr[tr["hol"] == 0]
res = nh.groupby("Tercile", observed=True)[["YoY", "Excess YoY"]].mean()
uplift_raw = float(res.loc["High", "YoY"] - res.loc["Low", "YoY"])
uplift_adj = float(res.loc["High", "Excess YoY"] - res.loc["Low", "Excess YoY"])
# elasticity: within-week demeaned regression of YoY on log(1+intensity)
x = np.log1p(nh["Intensity"]); y = nh["YoY"]
xd = x - x.groupby(nh["Date"]).transform("mean"); yd = y - y.groupby(nh["Date"]).transform("mean")
slope = float((xd * yd).sum() / (xd ** 2).sum())
corr = float(np.corrcoef(xd, yd)[0, 1])
summary["promo"] = {
    "tracked_weeks": int(tr["Date"].nunique()),
    "share_store_weeks_with_markdown": round(float((df[df["Date"] >= TRACKED_FROM].groupby(["Store", "Date"])["Markdown_Total"].first() > 0).mean()), 3),
    "yoy_by_tercile_non_holiday": {k: round(float(v), 4) for k, v in res["YoY"].items()},
    "excess_yoy_by_tercile_non_holiday": {k: round(float(v), 4) for k, v in res["Excess YoY"].items()},
    "uplift_high_vs_low_pp_raw": round(uplift_raw * 100, 2),
    "uplift_high_vs_low_pp_store_adjusted": round(uplift_adj * 100, 2),
    "slope_yoy_per_log_intensity": round(slope, 4),
    "within_week_correlation": round(corr, 3),
}
# by-market view
mk_res = nh.merge(stores[["Store", "Market"]], on="Store").groupby(["Market", "Tercile"], observed=True)["Excess YoY"].mean().unstack()
summary["promo"]["excess_yoy_by_market_tercile"] = {k: {kk: round(float(vv), 4) for kk, vv in r.items()} for k, r in mk_res.iterrows()}
# markdown mix (which markdown type moves with sales)
mt_corr = {}
for c in md_cols:
    wkc = df[df["Date"] >= TRACKED_FROM].groupby(["Store", "Date"])[c].first().fillna(0).clip(lower=0).reset_index()
    z = sw.merge(wkc, on=["Store", "Date"])
    z = z[(z["hol"] == 0)]
    zd = np.log1p(z[c]) - np.log1p(z[c]).groupby(z["Date"]).transform("mean")
    yd2 = z["YoY"] - z["YoY"].groupby(z["Date"]).transform("mean")
    mt_corr[c] = round(float(np.corrcoef(zd, yd2)[0, 1]), 3)
summary["promo"]["within_week_corr_by_markdown_type"] = mt_corr

tr_out = tr[["Store", "Date", "md", "Intensity", "YoY", "Base YoY", "Excess YoY", "Tercile", "hol"]].copy()
tr_out = tr_out.rename(columns={"md": "Markdown Total", "Intensity": "Markdown per 1k sq ft",
                                "YoY": "Store YoY", "Base YoY": "Store Baseline YoY",
                                "Excess YoY": "Excess YoY", "Tercile": "Markdown Tercile",
                                "hol": "Holiday Flag"})
tr_out["Markdown Tercile"] = tr_out["Markdown Tercile"].astype(str)
tr_out.to_csv(OUT / "fact_promo_store_week.csv", index=False, date_format="%Y-%m-%d")

# growth contribution by department, 2012 vs 2011 (matched weeks)
b12 = both[both["Date"].dt.year == 2012].groupby("Dept")[["Weekly_Sales", "Sales_LY"]].sum()
b12["delta"] = b12["Weekly_Sales"] - b12["Sales_LY"]
tot_ly = b12["Sales_LY"].sum()
b12["contrib_pp"] = b12["delta"] / tot_ly * 100
summary["dept_growth_2012_top"] = {int(k): round(float(v), 3) for k, v in b12["contrib_pp"].sort_values(ascending=False).head(5).items()}
summary["dept_growth_2012_bottom"] = {int(k): round(float(v), 3) for k, v in b12["contrib_pp"].sort_values().head(5).items()}
summary["dept_yoy_2012"] = {int(k): round(float(v), 4) for k, v in (b12["Weekly_Sales"] / b12["Sales_LY"] - 1).loc[
    list(summary["dept_growth_2012_top"]) + list(summary["dept_growth_2012_bottom"])].items()}

# Q4 share of annual sales (2010, 2011 full-year weeks)
for yr in (2010, 2011):
    y = df[df["Date"].dt.year == yr]
    summary[f"q4_share_{yr}"] = round(float(y[y["Date"].dt.month >= 11]["Weekly_Sales"].sum() / y["Weekly_Sales"].sum()), 4)

# store-level 2012 YoY spread and forecast store accuracy
st12 = both[both["Date"].dt.year == 2012].groupby("Store")[["Weekly_Sales", "Sales_LY"]].sum()
st12["yoy"] = st12["Weekly_Sales"] / st12["Sales_LY"] - 1
summary["store_yoy_2012_top3"] = {int(k): round(float(v), 4) for k, v in st12["yoy"].sort_values(ascending=False).head(3).items()}
summary["store_yoy_2012_bottom3"] = {int(k): round(float(v), 4) for k, v in st12["yoy"].sort_values().head(3).items()}
summary["stores_declining_2012"] = int((st12["yoy"] < 0).sum())
fs = fc.groupby(["Store", "Date"])[["Actual", "Forecast Trend Adjusted"]].sum().reset_index()
fs_err = fs.groupby("Store").apply(lambda x: wmape(x["Actual"], x["Forecast Trend Adjusted"]))
summary["forecast_store_best3"] = {int(k): round(float(v), 4) for k, v in fs_err.sort_values().head(3).items()}
summary["forecast_store_worst3"] = {int(k): round(float(v), 4) for k, v in fs_err.sort_values(ascending=False).head(3).items()}

# unmatched (network-total) YoY, for reconciliation with the Tableau view without matching
ws = df.groupby("Date")["Weekly_Sales"].sum()
ly_ws = ws.copy(); ly_ws.index = ly_ws.index + LY
for yr in (2011, 2012):
    cur = ws[(ws.index.year == yr) & ws.index.isin(ly_ws.index)]
    summary[f"yoy_{yr}_unmatched"] = round(float(cur.sum() / ly_ws.loc[cur.index].sum() - 1), 4)

with open(OUT / "analysis_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)
print(json.dumps(summary, indent=2, default=str))
