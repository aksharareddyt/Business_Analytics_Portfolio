Note: `tableau/data/tableau_sales.csv` (72 MB) is not included. Recreate it by downloading the Kaggle data and running `python pipeline/prepare_data.py` followed by `python pipeline/export_tableau.py` (see "Re-running the data pipeline" below). The published Tableau Public dashboard does not need it.

# Retail Sell-Out Dashboard (Tableau): Walmart store and department sales

An end-to-end Tableau project on 421k weekly store-department sales records (45 stores, 81 departments,
143 weeks, Feb 2010 – Oct 2012): multi-market sell-out reporting, year-over-year and rolling-period
comparisons, markdown (promotion) analysis, top and bottom categories, a 26-week forecast-vs-actual view,
and a one-page insight memo with recommendations.

## What is in this repo
| Path | Contents |
|---|---|
| `tableau/data/` | 4 ready-to-connect CSV data sources (sales, promo, forecast store-week, forecast dept-week) |
| `pipeline/` | `prepare_data.py` (clean, forecast, promo analysis) and `export_tableau.py` (flat Tableau sources) |
| `model/` | Intermediate star-schema tables and `analysis_summary.json` (all numbers quoted in the memo) |

## Quick start (Mac or Windows)
1. Install **Tableau Public** (free): https://public.tableau.com.
2. Connect to the four CSVs in `tableau/data/`.
3. Create the calculated fields

Re-running the data pipeline is optional. Download the Kaggle competition data "Walmart Recruiting – Store Sales Forecasting" (train, stores and features merged on Store, Date and IsHoliday into `data/raw/walmart_merged_dataset.csv`), then:
`pip install -r requirements.txt`, `python pipeline/prepare_data.py`, `python pipeline/export_tableau.py`.

## The 7 dashboards
1. **Executive overview:** sales, YoY, sales per sq ft, weekly sales vs last year, sales by market.
2. **Market and store performance:** market scorecard, store YoY ranking, size vs productivity, market × size heatmap.
3. **Category and product mix:** Pareto, top/bottom 10 categories, growth contribution, category × market.
4. **Period comparisons and seasonality:** WoW, rolling 4/13-week, event-week index, month heatmap.
5. **Promotions:** growth by markdown-intensity tercile, uplift, scatter, by market.
6. **Forecast vs actual:** history and 26-week forecast, accuracy and bias, store variance table.
7. **About and data notes.**

## Headline findings
- Sales growth: –0.3% in 2011, +2.5% in 2012 (matched weeks); 8 of 45 stores declined in 2012.
- Market C (small stores) earns $11.66 per sq ft per week vs $7.77 in A and $8.13 in B, and grew fastest.
- 10 of 81 departments make 46% of sales; the largest sales week (pre-Christmas, 1.75×) is not the flagged holiday.
- Markdown intensity shows no reliable link to faster growth (+0.8 pp, correlation 0.04).
- Forecast error (WMAPE): 2.3% total, 4.3% store-week, 10.2% store-department-week; beats the seasonal-naive benchmark at store level.

## Limitations (stated honestly)
No geography (market = store type), anonymised departments, no unit volumes, markdown present in every week from Nov 2011 (so promotion findings are correlational), and one hold-out period for the forecast.

Links: 
Github: https://github.com/aksharareddyt/AnalyticsProjects
Tableau Public dashboard: https://public.tableau.com:9443/views/Retailsell-outdashboard-Walmart/About?:language=en-US&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link
