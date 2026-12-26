# Zippto Night Owl: Does 00:00–04:00 delivery create a habit or burn cash?

**Data Analyst case study | India AI Open, Round 2 | Dataset v1.1**

This repository contains a reproducible analysis of Zippto's midnight-to-4 AM grocery delivery launch in Bengaluru, Mumbai, Gurugram and Hyderabad. It includes the data-quality pipeline, 12 SQL answer queries, randomized experiment analysis, unit economics, a 4-week demand forecast, a Streamlit dashboard, and the CFO report.

## Executive answer

**Do not expand blanket free night delivery. Keep the night service only where store-level economics can be improved, and test targeted pricing/thresholds rather than waiving every delivery fee.**

- Clean delivered orders across the full 16-week dataset: **316,981**.
- Since launch: **173,726** delivered orders, of which **29,343 (16.89%)** were placed from 00:00 through 03:59 IST.
- Fully loaded contribution: **-₹21.52 per night order** versus **+₹97.17 per day order**. Night contribution is -₹631,513 after ₹2,060,800 of fixed night-store costs.
- The free-delivery group placed **0.7467** night orders per assigned user versus **0.6501** in control (**+14.85%**, 95% bootstrap CI +10.02% to +19.72%; p=1.66e-10). But night conversion was not significantly different (+0.35 percentage points; p=0.377), AOV was unchanged (+₹0.99; p=0.884), and variable contribution fell **₹12.48 per assigned user** (95% CI -₹14.15 to -₹10.79; p=5.50e-48).
- The frequency effect decayed from **+36.57% in week 1** to **-0.03% in week 8**. The data supports a short-run frequency response, not a durable conversion lift.

## Repository layout

```text
.
├── data/
│   ├── raw/zippto_night_owl_v1.1.zip
│   └── processed/                 # compressed dashboard-ready launch dataset and cost calendar
├── dashboard/app.py               # Streamlit interactive dashboard
├── notebooks/zippto_night_owl_analysis.ipynb
├── outputs/                       # answer table, audit, economics, experiment, forecast CSV/JSONs
├── reports/
│   ├── zippto_night_owl_analysis_report.pdf
│   ├── zippto_cfo_memo.pdf
│   └── Zippto_Analysis_Report.md
├── sql/answers.sql                # DuckDB SQL for all 12 questions
├── src/build_analysis.py          # reproducible cleaning + analysis pipeline
└── requirements.txt
```

## Run locally

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/build_analysis.py
```

The script extracts the original ZIP to `data/raw/extracted/`, normalizes the source data, and recreates the cleaned CSVs and outputs. It uses a fixed random seed for the customer-level bootstrap.

Run the answer queries with DuckDB:

```bash
pip install duckdb
# In Python: import duckdb; duckdb.sql(open('sql/answers.sql').read())
```

Some SQL questions reference `data/raw/extracted/orders.csv` and `data/processed/delivered_orders_all_16_weeks.csv`; run the pipeline first so those generated files exist.

## Run the dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard supports filters for city, hour band, launch week and experiment group, and includes order/GMV/AOV/contribution/on-time/repeat KPIs, charts, experiment readout, forecast and order-level drill-down.

### Deploying the dashboard

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, choose **New app**, select this repository and set the main file path to `dashboard/app.py`.
3. Streamlit Cloud installs from `requirements.txt`. The compressed processed files are included for a quick app boot. To rebuild them from source, run `python src/build_analysis.py` locally before pushing.
4. Add the public Streamlit URL to this README after deployment.

## Data-quality treatment

| Issue | Raw / before | After | Treatment |
|---|---:|---:|---|
| Raw order rows | 340,249 | — | Source order file rows |
| Duplicate extra rows | 3,702 | 0 | One record per `order_id`; duplicates matched after city/time normalization, with no transaction-field conflicts |
| Exact duplicate rows | 1,133 | — | Raw rows identical across all columns |
| City alias/case/whitespace rows | 102,359 | 0 non-canonical | Map 9 observed variants to Bengaluru, Mumbai, Gurugram, Hyderabad |
| Explicit UTC timestamps | 102,224 | 0 unconverted | Parse `Z` / `+00:00` as UTC and convert to Asia/Kolkata; naive app timestamps treated as IST |
| Test orders | 917 raw rows / 900 unique IDs | 0 | Deduplicate, then exclude `is_test=True` |
| Refund rows | 10,005 unique | retained separately | Negative GMV rows linked to delivered parent by `-R` suffix; no unmatched parents |
| Cancelled business rows | 8,661 | excluded from delivered analysis | Not delivered |
| Customer foreign-key misses | 900 before test removal | 0 | All belonged to test orders |

The raw file's maximum timestamp is a **refund event** at 23 Nov 2026 05:03:47 IST. The maximum cleaned delivered-order timestamp is 22 Nov 2026 23:59:33 IST. Therefore, the delivered launch analysis and night-store cost calendar run from 28 Sep through 22 Nov: **56 nights × 16 enabled stores = 896 store-nights**. No store-night has zero delivered night orders in this dataset; the cost calendar is still generated from the full store × date product, not from observed orders.

## Metric definitions

- Night: created at local IST hour 0, 1, 2 or 3. Day: all other hours.
- Launch cohort: delivered orders created on/after 28 Sep 2026 00:00 IST.
- Net GMV: delivered-order GMV plus linked negative refund GMV.
- Net revenue after discounts: `22% × (GMV − discount) + delivery_fee`.
- Variable contribution: net revenue − hourly rider cost − ₹7 packaging.
- Fully loaded night contribution: variable contribution − ₹2,300 per night-enabled store per calendar night. Fixed costs are counted for every enabled store-night, including any with zero orders, then allocated across that store-night's orders for the per-order view.
- Experiment conversion: share of all assigned users with at least one cleaned delivered night order. Frequency uses all assigned users, including non-buyers, in the denominator. The assignment table has 42,000 customers.

## Experiment design and inference

The assignment table contains 21,098 free-delivery users and 20,902 control users. Allocation is consistent with 50/50 randomization (p=0.339); city mix (p=0.492), pre-launch orders per user (p=0.826) and pre-launch GMV per user (p=0.534) show no detectable imbalance. The analysis compares users at the assigned-customer level. Frequency and user-level contribution use Welch tests; conversion uses a two-proportion z-test and Newcombe interval; AOV and ratio/mean metrics use a seeded customer-level bootstrap (3,000 resamples).

The randomized free-delivery intervention increases order frequency but not the probability of ordering at night. It also reduces variable contribution per assigned user. Fixed store-night costs are excluded from the causal treatment-vs-control margin comparison because they are common costs that are not individually randomized; fully loaded night economics are reported separately for the CFO decision.

## CFO recommendation

Do not roll out free delivery to every night customer. Preserve the service only in stores/cities that can reach break-even, and test alternatives such as a minimum basket, targeted delivery-fee discounts, and rider/dispatch efficiency. The highest-priority city intervention is Hyderabad (-₹52.14 per night order), followed by Gurugram (-₹50.65). Bengaluru is closest to break-even (-₹1.77), so it is the best candidate for an operational pilot. Continue measuring repeat orders after the novelty window; the treatment's frequency lift is almost zero by week 8.

## AI judgment disclosure

AI assistance was used to draft code structure, SQL and report language. The calculations were validated against independent row-count and data-integrity checks: unique order IDs, timestamp conversion, refund-parent joins, foreign keys, treatment allocation and totals across order/city/hour-band tables. One AI-generated draft incorrectly treated the latest raw timestamp (23 Nov 05:03 IST) as evidence of an additional analysis day. Inspection showed that row is a `REFUNDED` event, not a delivered order; the latest delivered order is 22 Nov 23:59:33. The final 56-night cost calendar uses the delivered-order window, while the late refund remains linked to its parent order for net GMV/refund analysis.

## Submission links

- Report PDF: `reports/zippto_night_owl_analysis_report.pdf`
- One-page CFO memo: `reports/zippto_cfo_memo.pdf`
- Dashboard source: `dashboard/app.py` (deploy on Streamlit Community Cloud to create the live dashboard URL)
- SQL answer queries: `sql/answers.sql`
- Answer table with the full SQL query text for each question: `reports/answer_table_with_queries.csv`
- Reproducible Python pipeline: `src/build_analysis.py`

**Public repository URL:** add after creating/publishing the GitHub repository.  
**Live dashboard URL:** add after deploying the Streamlit app.
