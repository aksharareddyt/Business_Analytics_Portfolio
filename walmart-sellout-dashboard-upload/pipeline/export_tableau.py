"""
Export flat, Tableau-ready data sources from the model/ tables.

Run AFTER prepare_data.py:   python pipeline/export_tableau.py
Output: tableau/data/*.csv

Why flat files: Tableau Public works best with a few denormalised sources, and precomputing
"same week last year" (matched store-department) keeps the Tableau calculations simple.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model"
OUT = ROOT / "tableau" / "data"
OUT.mkdir(parents=True, exist_ok=True)
LY = pd.Timedelta(days=364)

fs = pd.read_csv(MODEL / "fact_sales.csv", parse_dates=["Date"])
st = pd.read_csv(MODEL / "dim_store.csv")
ct = pd.read_csv(MODEL / "dim_category.csv")
dd = pd.read_csv(MODEL / "dim_date.csv", parse_dates=["Date"], keep_default_na=False)
fc = pd.read_csv(MODEL / "fact_forecast.csv", parse_dates=["Date"])
pr = pd.read_csv(MODEL / "fact_promo_store_week.csv", parse_dates=["Date"])

dd_cols = dd[["Date", "Year", "Quarter", "Month Number", "Month", "Year-Month",
              "Holiday Week", "Event Week", "Season"]]

# ----------------------------------------------------------------------------- 1. sales (421k rows)
ly = fs[["Store", "Dept", "Date", "Sales"]].copy()
ly["Date"] = ly["Date"] + LY
ly = ly.rename(columns={"Sales": "Sales LY"})
t = fs.merge(ly, on=["Store", "Dept", "Date"], how="left")
t["Has LY"] = t["Sales LY"].notna().astype(int)
t["Sales Comparable"] = np.where(t["Has LY"] == 1, t["Sales"], np.nan)

# Sq ft per row so SUM([Sqft Weeks]) over any slice = store size x weeks, with no double counting
n = t.groupby(["Store", "Date"])["Dept"].transform("count")
t = t.merge(st, on="Store").merge(ct, on="Dept").merge(dd_cols, on="Date")
t["Sqft Weeks"] = t["Store Size (sq ft)"] / n

# Network weekly index: week total / median "normal" week (weeks with no holiday/event) = 1.00
wk = t.groupby("Date")["Sales"].sum()
normal = wk[wk.index.isin(dd.loc[(dd["Event Week"] == "None") & (dd["Is Sales Week"] == 1), "Date"])].median()
t["Network Weekly Index"] = t["Date"].map(wk / normal)

keep = ["Store", "Store Name", "Market", "Store Size (sq ft)", "Size Tier",
        "Dept", "Category", "Category Tier", "Sales Rank",
        "Date", "Year", "Quarter", "Month Number", "Month", "Year-Month", "Season",
        "Holiday Week", "Event Week", "Holiday Flag", "Network Weekly Index",
        "Sales", "Sales LY", "Sales Comparable", "Has LY", "Sqft Weeks",
        "Promo_Flag", "Is_Return_Week"]
t[keep].rename(columns={"Promo_Flag": "Promo Flag", "Is_Return_Week": "Return Week Flag"}).to_csv(
    OUT / "tableau_sales.csv", index=False, date_format="%Y-%m-%d")

# ----------------------------------------------------------------------------- 2. forecast, store-week
# Actuals for ALL weeks (for the history line) + forecasts for the 26 held-out weeks only.
act = fs.groupby(["Store", "Date"])["Sales"].sum().rename("Actual (all depts)").reset_index()
fb = fc.groupby(["Store", "Date"]).agg(**{
    "Actual (forecast basis)": ("Actual", "sum"),
    "Forecast Seasonal Naive": ("Forecast Seasonal Naive", "sum"),
    "Forecast Trend Adjusted": ("Forecast Trend Adjusted", "sum")}).reset_index()
sw = act.merge(fb, on=["Store", "Date"], how="left")
sw["Test Week"] = sw["Forecast Trend Adjusted"].notna().astype(int)
sw["Abs Error Trend"] = (sw["Actual (forecast basis)"] - sw["Forecast Trend Adjusted"]).abs()
sw["Abs Error Naive"] = (sw["Actual (forecast basis)"] - sw["Forecast Seasonal Naive"]).abs()
sw = sw.merge(st[["Store", "Store Name", "Market"]], on="Store").merge(dd_cols[["Date", "Year", "Month", "Year-Month"]], on="Date")
sw.to_csv(OUT / "tableau_forecast_store_week.csv", index=False, date_format="%Y-%m-%d")

# ----------------------------------------------------------------------------- 3. forecast, dept-week
fd = fc.merge(st[["Store", "Store Name", "Market"]], on="Store").merge(ct[["Dept", "Category", "Category Tier"]], on="Dept")
fd["Abs Error Trend"] = (fd["Actual"] - fd["Forecast Trend Adjusted"]).abs()
fd["Abs Error Naive"] = (fd["Actual"] - fd["Forecast Seasonal Naive"]).abs()
fd.to_csv(OUT / "tableau_forecast_dept_week.csv", index=False, date_format="%Y-%m-%d")

# ----------------------------------------------------------------------------- 4. promotions, store-week
pr = pr.merge(st[["Store", "Store Name", "Market"]], on="Store").merge(dd_cols[["Date", "Year", "Month", "Year-Month"]], on="Date")
pr.to_csv(OUT / "tableau_promo_store_week.csv", index=False, date_format="%Y-%m-%d")

for f in sorted(OUT.glob("*.csv")):
    d = pd.read_csv(f)
    print(f"{f.name}: {len(d):,} rows, {f.stat().st_size/1e6:.1f} MB")

# reconciliation numbers used in the build guide
c = t[t["Has LY"] == 1]
for yr in (2011, 2012):
    b = c[c["Year"] == yr]
    print(yr, "matched YoY %.4f" % (b["Sales"].sum() / b["Sales LY"].sum() - 1))
print("weekly sales per sq ft:", (t.groupby("Market").apply(lambda g: g["Sales"].sum() / g["Sqft Weeks"].sum())).round(2).to_dict())
print("network index:", {str(k.date()): round(float(v), 3) for k, v in t[t["Event Week"] != "None"].groupby("Date")["Network Weekly Index"].first().items()})
