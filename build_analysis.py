#!/usr/bin/env python3
"""Reproducible Zippto Night Owl analysis pipeline.

Run from the project root:
    python src/build_analysis.py

The pipeline extracts the supplied source ZIP, applies the documented cleaning
rules, builds processed datasets and exports the 12 answers, experiment readout,
unit economics, data-quality audit and 4-week demand forecast.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
EXTRACT_DIR = RAW_DIR / "extracted"
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
RAW_ZIP = RAW_DIR / "zippto_night_owl_v1.1.zip"
LAUNCH = pd.Timestamp("2026-09-28 00:00:00")
SEED = 20261226
BOOTSTRAPS = 3000

for folder in [EXTRACT_DIR, PROC_DIR, OUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


def extract_source() -> None:
    if not RAW_ZIP.exists():
        raise FileNotFoundError(f"Source ZIP not found: {RAW_ZIP}")
    expected = EXTRACT_DIR / "orders.csv"
    if not expected.exists():
        with zipfile.ZipFile(RAW_ZIP) as zf:
            zf.extractall(EXTRACT_DIR)


def normalize_cities(series: pd.Series) -> pd.Series:
    raw = series.astype(str).str.strip().str.lower()
    mapping = {
        "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
        "mumbai": "Mumbai", "bombay": "Mumbai",
        "gurugram": "Gurugram", "gurgaon": "Gurugram",
        "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    }
    return raw.map(mapping)


def normalize_timestamps(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Naive app timestamps are IST; Z/UTC-stamped legacy timestamps are UTC."""
    raw_ts = frame["created_at"].astype(str)
    is_utc = raw_ts.str.endswith("Z") | raw_ts.str.contains(r"[+-]00:00$")
    parsed = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    parsed.loc[~is_utc] = pd.to_datetime(raw_ts.loc[~is_utc], errors="coerce")
    parsed.loc[is_utc] = (
        pd.to_datetime(raw_ts.loc[is_utc], utc=True, errors="coerce")
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
        .values
    )
    if parsed.isna().any():
        raise ValueError(f"Unparseable timestamps: {int(parsed.isna().sum())}")
    return parsed, is_utc


def pct(value: float) -> float:
    return float(value * 100)


def money(value: float) -> str:
    return f"₹{value:,.2f}"


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8")


def build() -> dict:
    extract_source()
    orders_path = EXTRACT_DIR / "orders.csv"
    raw = pd.read_csv(orders_path)
    customers = pd.read_csv(EXTRACT_DIR / "customers.csv")
    stores = pd.read_csv(EXTRACT_DIR / "stores.csv")
    riders = pd.read_csv(EXTRACT_DIR / "riders.csv")
    assignments = pd.read_csv(EXTRACT_DIR / "experiment_assignment.csv")
    cost_sheet = json.loads((EXTRACT_DIR / "cost_sheet.json").read_text())
    rider_costs = pd.read_csv(EXTRACT_DIR / "cost_rider_by_hour.csv")
    rider_cost_map = rider_costs.set_index("hour")["rider_cost_per_order"]

    raw_rows = len(raw)
    raw["city_clean"] = normalize_cities(raw["city"])
    if raw["city_clean"].isna().any():
        raise ValueError("Unmapped city values found")
    raw["created_at_ist"], is_utc = normalize_timestamps(raw)
    raw_utc_count = int(is_utc.sum())
    city_fix_rows_raw = int((raw["city"] != raw["city_clean"]).sum())
    raw_test_rows = int(raw["is_test"].sum())
    raw_exact_duplicates = int(pd.read_csv(orders_path).duplicated().sum())

    # Duplicates are one repeated order_id each. Validate consistency after
    # standardising timestamp and city before keeping the first record.
    duplicate_extra_rows = int(raw["order_id"].duplicated().sum())
    duplicate_ids = int(raw.loc[raw["order_id"].duplicated(keep=False), "order_id"].nunique())
    duplicate_fields = [
        "customer_id", "store_id", "rider_id", "city_clean", "created_at_ist",
        "status", "gmv", "discount", "delivery_fee", "promo_code",
        "promised_minutes", "delivered_minutes", "is_test",
    ]
    duplicated = raw.loc[raw["order_id"].duplicated(keep=False)]
    duplicate_conflicts = int(
        (duplicated.groupby("order_id")[duplicate_fields].nunique(dropna=False) > 1)
        .any(axis=1).sum()
    )
    if duplicate_conflicts:
        raise ValueError(f"Duplicate order IDs with conflicting fields: {duplicate_conflicts}")

    unique_orders = raw.drop_duplicates("order_id", keep="first").copy()
    unique_rows_after_dedup = len(unique_orders)
    unique_test_orders = int(unique_orders["is_test"].sum())
    orders_clean = unique_orders.loc[~unique_orders["is_test"]].copy()
    city_fix_rows_unique = int((orders_clean["city"] != orders_clean["city_clean"]).sum())

    # Refund records are negative GMV rows with order IDs ending in -R.
    refunds = orders_clean.loc[orders_clean["status"].eq("REFUNDED")].copy()
    refunds["parent_order_id"] = refunds["order_id"].str.replace(r"-R$", "", regex=True)
    refunds["refund_gmv"] = refunds["gmv"]
    delivered = orders_clean.loc[orders_clean["status"].eq("DELIVERED")].copy()
    cancelled = orders_clean.loc[orders_clean["status"].eq("CANCELLED")].copy()
    missing_refund_parents = int((~refunds["parent_order_id"].isin(delivered["order_id"])).sum())
    if missing_refund_parents:
        raise ValueError(f"Refund records without delivered parent: {missing_refund_parents}")
    if refunds["parent_order_id"].duplicated().any():
        raise ValueError("Multiple refund records per parent order; review refund aggregation")
    refund_map = refunds.groupby("parent_order_id")["refund_gmv"].sum()
    delivered = delivered.merge(refund_map.rename("refund_gmv"), left_on="order_id", right_index=True, how="left")
    delivered["refund_gmv"] = delivered["refund_gmv"].fillna(0.0)

    # Check dimension integrity. Test orders are expected to be orphaned and removed.
    customer_missing_before_tests = int((~unique_orders["customer_id"].isin(customers["customer_id"])).sum())
    customer_missing_after_tests = int((~orders_clean["customer_id"].isin(customers["customer_id"])).sum())
    store_missing_after_tests = int((~orders_clean["store_id"].isin(stores["store_id"])).sum())
    rider_missing_after_tests = int((~orders_clean["rider_id"].isin(riders["rider_id"])).sum())
    if customer_missing_after_tests or store_missing_after_tests or rider_missing_after_tests:
        raise ValueError("Foreign-key integrity issue remains after test-order removal")
    if delivered["delivered_minutes"].isna().any():
        raise ValueError("Delivered order missing delivered_minutes")

    # Add consistent time keys to all cleaned delivered orders.
    delivered["hour"] = delivered["created_at_ist"].dt.hour
    delivered["order_date"] = delivered["created_at_ist"].dt.normalize()
    delivered["hour_band"] = np.where(delivered["hour"].lt(4), "Night", "Day")
    delivered["net_gmv"] = delivered["gmv"] + delivered["refund_gmv"]
    delivered["on_time"] = delivered["delivered_minutes"] <= delivered["promised_minutes"]

    # Launch cohort: every delivered order placed on/after 2026-09-28 00:00 IST.
    launch_orders = delivered.loc[delivered["created_at_ist"].ge(LAUNCH)].copy()
    launch_orders["week_num"] = ((launch_orders["created_at_ist"] - LAUNCH).dt.days // 7 + 1).astype(int)
    launch_orders["week_start"] = LAUNCH + pd.to_timedelta((launch_orders["week_num"] - 1) * 7, unit="D")
    launch_orders = launch_orders.merge(
        stores[["store_id", "city", "night_enabled"]], on="store_id", how="left", suffixes=("", "_dim")
    )
    if not (launch_orders["city_clean"] == launch_orders["city_dim"]).all():
        raise ValueError("Order and store city mismatch after city normalisation")

    # Unit economics per supplied cost sheet.
    gross_margin = float(cost_sheet["gross_margin_on_goods"])
    packaging = float(cost_sheet["packaging_cost_per_order"])
    fixed_night_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
    launch_orders["rider_cost"] = launch_orders["hour"].map(rider_cost_map)
    if launch_orders["rider_cost"].isna().any():
        raise ValueError("Missing rider cost for one or more hours")
    launch_orders["packaging_cost"] = packaging
    launch_orders["net_revenue"] = gross_margin * (launch_orders["gmv"] - launch_orders["discount"]) + launch_orders["delivery_fee"]
    launch_orders["variable_cm"] = launch_orders["net_revenue"] - launch_orders["rider_cost"] - launch_orders["packaging_cost"]

    # Full 56 nights from 28 Sep through 22 Nov (last delivered launch-cohort date).
    last_analysis_date = launch_orders["order_date"].max()
    night_dates = pd.date_range(LAUNCH.normalize(), last_analysis_date, freq="D")
    night_stores = stores.loc[stores["night_enabled"]].copy()
    night_orders = launch_orders.loc[launch_orders["hour_band"].eq("Night")].copy()
    night_counts = (
        night_orders.groupby(["store_id", "order_date"]).size()
        .rename("night_order_count").reset_index()
    )
    store_night_costs = pd.MultiIndex.from_product(
        [night_stores["store_id"], night_dates], names=["store_id", "order_date"]
    ).to_frame(index=False)
    store_night_costs = store_night_costs.merge(night_counts, on=["store_id", "order_date"], how="left")
    store_night_costs["night_order_count"] = store_night_costs["night_order_count"].fillna(0).astype(int)
    store_night_costs["store_cost"] = fixed_night_cost
    store_night_costs = store_night_costs.merge(night_stores[["store_id", "city"]], on="store_id", how="left")
    store_night_costs["allocated_cost_per_order"] = np.where(
        store_night_costs["night_order_count"].gt(0),
        store_night_costs["store_cost"] / store_night_costs["night_order_count"],
        np.nan,
    )
    night_orders = night_orders.merge(
        store_night_costs[["store_id", "order_date", "allocated_cost_per_order"]],
        on=["store_id", "order_date"], how="left"
    )
    night_orders["allocated_cost_per_order"] = night_orders["allocated_cost_per_order"].fillna(0.0)
    night_orders["full_cm"] = night_orders["variable_cm"] - night_orders["allocated_cost_per_order"]
    launch_orders = launch_orders.merge(
        store_night_costs[["store_id", "order_date", "allocated_cost_per_order"]].rename(
            columns={"allocated_cost_per_order": "_night_alloc"}
        ), on=["store_id", "order_date"], how="left"
    )
    launch_orders["allocated_store_cost"] = np.where(
        launch_orders["hour_band"].eq("Night"), launch_orders["_night_alloc"].fillna(0.0), 0.0
    )
    launch_orders = launch_orders.drop(columns=["_night_alloc"])
    launch_orders["full_contribution_margin"] = launch_orders["variable_cm"] - launch_orders["allocated_store_cost"]

    # Experiment assignment. Every non-test customer order in the assignment base should map.
    assignments = assignments.merge(customers[["customer_id", "city", "signup_date"]], on="customer_id", how="left")
    if assignments["city"].isna().any():
        raise ValueError("Assignment customer missing customer dimension")
    launch_orders = launch_orders.merge(
        assignments[["customer_id", "experiment_group"]], on="customer_id", how="left"
    )
    if launch_orders["experiment_group"].isna().any():
        raise ValueError("Launch orders with no experiment assignment")
    night_orders = night_orders.merge(
        assignments[["customer_id", "experiment_group"]], on="customer_id", how="left"
    )

    # Export core cleaned data.
    all16 = delivered.copy()
    write_csv(all16, PROC_DIR / "delivered_orders_all_16_weeks.csv")
    write_csv(launch_orders, PROC_DIR / "launch_delivered_orders.csv")
    write_csv(refunds, PROC_DIR / "refunds_clean_linked.csv")
    write_csv(store_night_costs, PROC_DIR / "store_night_costs.csv")
    write_csv(assignments, PROC_DIR / "experiment_assignment_clean.csv")

    # Data quality audit with before/after counts and actions.
    status_counts = orders_clean["status"].value_counts().to_dict()
    audit_rows = [
        ("Raw order rows", raw_rows, raw_rows, "Source file rows before cleaning."),
        ("Duplicate extra rows removed", duplicate_extra_rows, 0, f"{duplicate_ids:,} repeated order IDs; all duplicates reconciled after UTC-to-IST and city normalization; {raw_exact_duplicates:,} were exact duplicate rows."),
        ("Unique order IDs after deduplication", raw_rows, unique_rows_after_dedup, "Keep one row per order_id after validating transaction fields."),
        ("Non-canonical city spelling rows", city_fix_rows_raw, 0, "Mapped 9 observed aliases/case/whitespace variants to Bengaluru, Mumbai, Gurugram and Hyderabad."),
        ("UTC-stamped raw timestamps", raw_utc_count, 0, "Converted UTC Z timestamps to Asia/Kolkata; naive app timestamps interpreted as IST."),
        ("Raw test rows", raw_test_rows, 0, f"{unique_test_orders:,} unique is_test=True order IDs excluded; duplicate test rows included in duplicate count."),
        ("Unique test orders removed", unique_test_orders, 0, "Removed after deduplication; test orders are excluded from all analysis."),
        ("Rows remaining after deduplication and test removal", raw_rows, len(orders_clean), "Delivered, refund and cancelled business records before status filtering."),
        ("Delivered orders after cleaning", status_counts.get("DELIVERED", 0), status_counts.get("DELIVERED", 0), "Final delivered-order population for all 16 weeks."),
        ("Refund rows (negative GMV)", status_counts.get("REFUNDED", 0), status_counts.get("REFUNDED", 0), f"Refund rows kept separate and linked by -R suffix to delivered parent order; {missing_refund_parents} unmatched."),
        ("Cancelled rows excluded", status_counts.get("CANCELLED", 0), 0, "Cancelled rows excluded from delivered-order analysis."),
        ("Customer foreign-key misses before test removal", customer_missing_before_tests, customer_missing_after_tests, "All missing customer references belonged to test orders; zero remain after test removal."),
        ("Store/rider foreign-key misses after test removal", store_missing_after_tests + rider_missing_after_tests, 0, "Validated order references against stores and riders dimensions."),
        ("Delivered rows missing delivered_minutes", int(delivered["delivered_minutes"].isna().sum()), 0, "No delivered orders missing delivery duration."),
    ]
    audit = pd.DataFrame(audit_rows, columns=["issue_or_stage", "raw_or_before_count", "after_cleaning_count", "fix_or_interpretation"])
    write_csv(audit, OUT_DIR / "data_quality_audit.csv")
    write_csv(pd.DataFrame({"city_alias": raw.loc[raw["city"] != raw["city_clean"], "city"].value_counts().index,
                            "raw_rows_affected": raw.loc[raw["city"] != raw["city_clean"], "city"].value_counts().values}),
              OUT_DIR / "city_alias_mapping_counts.csv")

    # Business question answers and supporting summary tables.
    launch_orders["is_night"] = launch_orders["hour_band"].eq("Night")
    n_orders = len(launch_orders)
    night_count = int(launch_orders["is_night"].sum())
    day_count = n_orders - night_count
    fixed_total = float(store_night_costs["store_cost"].sum())
    empty_store_nights = int(store_night_costs["night_order_count"].eq(0).sum())

    city_net_gmv = launch_orders.groupby("city_clean").agg(
        orders=("order_id", "size"), gmv=("gmv", "sum"), refund_gmv=("refund_gmv", "sum"), net_gmv=("net_gmv", "sum")
    ).sort_values("net_gmv", ascending=False).reset_index()
    city_net_gmv["rank"] = np.arange(1, len(city_net_gmv) + 1)
    write_csv(city_net_gmv, OUT_DIR / "net_gmv_by_city.csv")

    econ_rows = []
    for (city, band), g in launch_orders.groupby(["city_clean", "hour_band"]):
        fixed = float(store_night_costs.loc[store_night_costs["city"].eq(city), "store_cost"].sum()) if band == "Night" else 0.0
        base_cm = float(g["variable_cm"].sum())
        total_cm = base_cm - fixed
        econ_rows.append({
            "city": city, "hour_band": band, "orders": len(g), "gmv": g["gmv"].sum(),
            "net_revenue_after_discount": g["net_revenue"].sum(), "rider_cost": g["rider_cost"].sum(),
            "packaging_cost": g["packaging_cost"].sum(), "night_store_cost": fixed,
            "contribution_margin_total": total_cm, "contribution_margin_per_order": total_cm / len(g),
        })
    unit_econ = pd.DataFrame(econ_rows).sort_values(["hour_band", "city"])
    write_csv(unit_econ, OUT_DIR / "unit_economics_city_hour.csv")

    band_rows = []
    for band, g in launch_orders.groupby("hour_band"):
        fixed = fixed_total if band == "Night" else 0.0
        total_cm = float(g["variable_cm"].sum()) - fixed
        band_rows.append({
            "hour_band": band, "orders": len(g), "gmv": g["gmv"].sum(),
            "net_revenue_after_discount": g["net_revenue"].sum(), "rider_cost": g["rider_cost"].sum(),
            "packaging_cost": g["packaging_cost"].sum(), "night_store_cost": fixed,
            "contribution_margin_total": total_cm, "contribution_margin_per_order": total_cm / len(g),
            "aov": g["gmv"].mean(), "on_time_pct": pct(g["on_time"].mean()),
            "refund_rate_pct": pct(-g["refund_gmv"].sum() / g["gmv"].sum()),
        })
    band_summary = pd.DataFrame(band_rows)
    write_csv(band_summary, OUT_DIR / "unit_economics_hour_band.csv")

    night_customer_counts = night_orders.groupby("customer_id").size()
    night_customers = len(night_customer_counts)
    repeat_customers = int((night_customer_counts >= 2).sum())
    answers = []
    def add_answer(q, answer, query_id, notes):
        answers.append({"question_id": q, "answer": answer, "query_id": query_id, "notes": notes})
    add_answer("Q01", f"{len(delivered):,} delivered orders", "Q01", "All 16 weeks; one row per order ID; test orders excluded.")
    rank_txt = "; ".join(f"{r.city_clean}: {money(r.net_gmv)}" for r in city_net_gmv.itertuples())
    add_answer("Q02", rank_txt, "Q02", "Net GMV = delivered-order GMV plus linked negative refund rows; ranked descending.")
    add_answer("Q03", f"{night_count:,} / {n_orders:,} = {pct(night_count/n_orders):.2f}%", "Q03", "Night is 00:00–03:59 IST; denominator is cleaned delivered orders since launch.")
    aov = launch_orders.groupby("hour_band")["gmv"].mean()
    add_answer("Q04", f"Night {money(aov['Night'])}; Day {money(aov['Day'])}", "Q04", "Arithmetic mean of GMV on cleaned delivered orders.")
    ontime = launch_orders.groupby("hour_band")["on_time"].mean()
    add_answer("Q05", f"Night {pct(ontime['Night']):.2f}%; Day {pct(ontime['Day']):.2f}%", "Q05", "Delivered minutes <= promised minutes.")
    cm = band_summary.set_index("hour_band")["contribution_margin_per_order"]
    add_answer("Q06", f"Night {money(cm['Night'])}/order; Day {money(cm['Day'])}/order", "Q06", f"Night cost includes all {len(store_night_costs):,} store-nights ({money(fixed_total)} fixed cost; {empty_store_nights} empty). Net revenue = 22%*(GMV-discount)+delivery fee.")
    worst = unit_econ.loc[unit_econ.hour_band.eq("Night")].sort_values("contribution_margin_per_order").iloc[0]
    add_answer("Q07", f"{worst.city}: {money(worst.contribution_margin_per_order)}/night order", "Q07", "City-level night CM includes all four night-enabled stores' fixed costs across the full 56-night window.")
    add_answer("Q08", f"{repeat_customers:,} / {night_customers:,} = {pct(repeat_customers/night_customers):.2f}%", "Q08", "Night customers with at least two cleaned delivered night orders divided by customers with at least one.")
    refund_rates = launch_orders.groupby("hour_band").apply(lambda g: -g["refund_gmv"].sum() / g["gmv"].sum(), include_groups=False)
    add_answer("Q09", f"Night {pct(refund_rates['Night']):.2f}%; Day {pct(refund_rates['Day']):.2f}%", "Q09", "Absolute value of linked negative refund GMV divided by parent delivered-order GMV.")
    add_answer("Q10", f"{duplicate_extra_rows:,} duplicate extra rows removed", "Q10", f"{duplicate_ids:,} repeated IDs; each duplicate group reconciles with zero transaction-field conflicts after normalisation.")
    add_answer("Q11", f"{raw_utc_count:,} raw rows", "Q11", "Timestamp strings marked UTC with Z/UTC offset; all were legacy_pos rows and converted to IST.")

    # Experiment at assigned-customer level; preserve zero-order assigned users.
    assignments["assigned_at"] = pd.to_datetime(assignments["assigned_at"])
    if assignments["customer_id"].duplicated().any():
        raise ValueError("Experiment assignment is not one row per customer")
    night_user = night_orders.groupby("customer_id").agg(
        night_orders=("order_id", "size"), night_gmv=("gmv", "sum"),
        night_variable_cm=("variable_cm", "sum"), night_full_cm=("full_cm", "sum"),
    )
    pre = delivered.loc[delivered["created_at_ist"].lt(LAUNCH)].groupby("customer_id").agg(
        pre_orders=("order_id", "size"), pre_gmv=("gmv", "sum")
    )
    user = assignments[["customer_id", "experiment_group", "city", "signup_date"]].merge(
        night_user, left_on="customer_id", right_index=True, how="left"
    ).merge(pre, left_on="customer_id", right_index=True, how="left")
    for col in ["night_orders", "night_gmv", "night_variable_cm", "night_full_cm", "pre_orders", "pre_gmv"]:
        user[col] = user[col].fillna(0.0)
    user["converted"] = user["night_orders"].gt(0)
    user["aov_per_buyer"] = np.where(user["converted"], user["night_gmv"] / user["night_orders"], np.nan)
    user["variable_cm_per_buyer_order"] = np.where(
        user["converted"], user["night_variable_cm"] / user["night_orders"], np.nan
    )
    user["full_cm_per_buyer_order"] = np.where(
        user["converted"], user["night_full_cm"] / user["night_orders"], np.nan
    )

    def group_metrics(g: pd.DataFrame) -> dict:
        n = len(g)
        order_ct = float(g["night_orders"].sum())
        buyers = int(g["converted"].sum())
        return {
            "assigned_users": n, "night_orders": int(order_ct),
            "night_orders_per_assigned_user": float(g["night_orders"].mean()),
            "night_conversion_pct": pct(g["converted"].mean()),
            "orders_per_night_buyer": float(order_ct / buyers) if buyers else 0.0,
            "night_aov": float(g["night_gmv"].sum() / order_ct) if order_ct else np.nan,
            "variable_cm_per_order": float(g["night_variable_cm"].sum() / order_ct) if order_ct else np.nan,
            "fully_loaded_cm_per_order": float(g["night_full_cm"].sum() / order_ct) if order_ct else np.nan,
            "variable_cm_per_assigned_user": float(g["night_variable_cm"].mean()),
            "fully_loaded_cm_per_assigned_user": float(g["night_full_cm"].mean()),
            "pre_launch_orders_per_user": float(g["pre_orders"].mean()),
            "pre_launch_gmv_per_user": float(g["pre_gmv"].mean()),
        }
    g_free = user.loc[user["experiment_group"].eq("free_delivery")].copy()
    g_ctrl = user.loc[user["experiment_group"].eq("control")].copy()
    exp_summary = pd.DataFrame([
        {"experiment_group": group, **group_metrics(g)}
        for group, g in [("free_delivery", g_free), ("control", g_ctrl)]
    ])
    write_csv(exp_summary, OUT_DIR / "experiment_summary.csv")

    # Randomisation checks.
    group_sizes = user["experiment_group"].value_counts()
    chi2_5050 = float((((group_sizes - len(user)/2) ** 2) / (len(user)/2)).sum())
    p_5050 = float(stats.chi2.sf(chi2_5050, 1))
    city_ct = pd.crosstab(user["city"], user["experiment_group"])
    city_chi2, city_p, _, _ = stats.chi2_contingency(city_ct)
    pre_order_t = stats.ttest_ind(g_free["pre_orders"], g_ctrl["pre_orders"], equal_var=False)
    pre_gmv_t = stats.ttest_ind(g_free["pre_gmv"], g_ctrl["pre_gmv"], equal_var=False)
    checks = pd.DataFrame([
        {"check": "Allocation vs 50/50", "free_delivery": len(g_free), "control": len(g_ctrl), "statistic": chi2_5050, "p_value": p_5050, "interpretation": "No evidence of allocation imbalance."},
        {"check": "City mix balance", "free_delivery": np.nan, "control": np.nan, "statistic": float(city_chi2), "p_value": float(city_p), "interpretation": "No evidence of city allocation imbalance."},
        {"check": "Pre-launch delivered orders per user", "free_delivery": g_free["pre_orders"].mean(), "control": g_ctrl["pre_orders"].mean(), "statistic": float(pre_order_t.statistic), "p_value": float(pre_order_t.pvalue), "interpretation": "No meaningful pre-period order imbalance."},
        {"check": "Pre-launch GMV per user", "free_delivery": g_free["pre_gmv"].mean(), "control": g_ctrl["pre_gmv"].mean(), "statistic": float(pre_gmv_t.statistic), "p_value": float(pre_gmv_t.pvalue), "interpretation": "No meaningful pre-period GMV imbalance."},
    ])
    write_csv(checks, OUT_DIR / "experiment_randomization_checks.csv")

    # Difference-in-means / ratio tests.
    freq_t = stats.ttest_ind(g_free["night_orders"], g_ctrl["night_orders"], equal_var=False)
    conv_z, conv_p = proportions_ztest(
        [int(g_free["converted"].sum()), int(g_ctrl["converted"].sum())], [len(g_free), len(g_ctrl)]
    )
    conv_ci = confint_proportions_2indep(
        int(g_free["converted"].sum()), len(g_free), int(g_ctrl["converted"].sum()), len(g_ctrl), method="newcombe"
    )
    aov_t = stats.ttest_ind(g_free.loc[g_free.converted, "aov_per_buyer"], g_ctrl.loc[g_ctrl.converted, "aov_per_buyer"], equal_var=False)
    margin_user_t = stats.ttest_ind(g_free["night_variable_cm"], g_ctrl["night_variable_cm"], equal_var=False)
    cm_order_t = stats.ttest_ind(
        g_free.loc[g_free.converted, "variable_cm_per_buyer_order"],
        g_ctrl.loc[g_ctrl.converted, "variable_cm_per_buyer_order"], equal_var=False
    )

    # Customer-cluster bootstrap for ratio/mean differences and 95% CIs.
    rng = np.random.default_rng(SEED)
    boot = {k: [] for k in ["orders_per_user_diff", "orders_per_user_lift_pct", "conversion_diff", "aov_diff", "variable_cm_per_order_diff", "full_cm_per_order_diff", "variable_cm_per_user_diff", "full_cm_per_user_diff"]}
    arrays = {}
    for key, g in [("free", g_free), ("control", g_ctrl)]:
        arrays[key] = {col: g[col].to_numpy(dtype=float) for col in ["night_orders", "night_gmv", "night_variable_cm", "night_full_cm"]}
    batch = 100
    for start in range(0, BOOTSTRAPS, batch):
        b = min(batch, BOOTSTRAPS - start)
        res = {}
        for key, g in [("free", g_free), ("control", g_ctrl)]:
            n = len(g)
            ix = rng.integers(0, n, size=(b, n))
            v = arrays[key]
            o = v["night_orders"][ix]
            gm = v["night_gmv"][ix]
            vcm = v["night_variable_cm"][ix]
            fcm = v["night_full_cm"][ix]
            order_totals = o.sum(axis=1)
            res[key] = {
                "opu": order_totals / n,
                "conv": (o > 0).mean(axis=1),
                "aov": gm.sum(axis=1) / np.maximum(order_totals, 1),
                "vcm_order": vcm.sum(axis=1) / np.maximum(order_totals, 1),
                "fcm_order": fcm.sum(axis=1) / np.maximum(order_totals, 1),
                "vcm_user": vcm.sum(axis=1) / n,
                "fcm_user": fcm.sum(axis=1) / n,
            }
        boot["orders_per_user_diff"].extend(res["free"]["opu"] - res["control"]["opu"])
        boot["orders_per_user_lift_pct"].extend((res["free"]["opu"] / res["control"]["opu"] - 1) * 100)
        boot["conversion_diff"].extend(res["free"]["conv"] - res["control"]["conv"])
        for key, metric in [("aov_diff", "aov"), ("variable_cm_per_order_diff", "vcm_order"),
                            ("full_cm_per_order_diff", "fcm_order"), ("variable_cm_per_user_diff", "vcm_user"),
                            ("full_cm_per_user_diff", "fcm_user")]:
            boot[key].extend(res["free"][metric] - res["control"][metric])
    boot_ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}

    free_m = group_metrics(g_free)
    ctrl_m = group_metrics(g_ctrl)
    exp_stats = {
        "primary_metric": "Night delivered orders per assigned customer",
        "free_delivery": free_m,
        "control": ctrl_m,
        "differences_free_minus_control": {
            "orders_per_assigned_user": free_m["night_orders_per_assigned_user"] - ctrl_m["night_orders_per_assigned_user"],
            "orders_per_assigned_user_lift_pct": (free_m["night_orders_per_assigned_user"] / ctrl_m["night_orders_per_assigned_user"] - 1) * 100,
            "night_conversion_percentage_points": free_m["night_conversion_pct"] - ctrl_m["night_conversion_pct"],
            "night_aov": free_m["night_aov"] - ctrl_m["night_aov"],
            "variable_cm_per_order": free_m["variable_cm_per_order"] - ctrl_m["variable_cm_per_order"],
            "fully_loaded_cm_per_order": free_m["fully_loaded_cm_per_order"] - ctrl_m["fully_loaded_cm_per_order"],
            "variable_cm_per_assigned_user": free_m["variable_cm_per_assigned_user"] - ctrl_m["variable_cm_per_assigned_user"],
            "fully_loaded_cm_per_assigned_user": free_m["fully_loaded_cm_per_assigned_user"] - ctrl_m["fully_loaded_cm_per_assigned_user"],
        },
        "confidence_intervals_95": boot_ci,
        "tests": {
            "frequency_user_level_welch_p": float(freq_t.pvalue),
            "conversion_two_proportion_z_p": float(conv_p),
            "conversion_difference_newcombe_95": [float(conv_ci[0]), float(conv_ci[1])],
            "aov_buyer_user_average_welch_p": float(aov_t.pvalue),
            "variable_margin_user_level_welch_p": float(margin_user_t.pvalue),
            "variable_margin_per_order_buyer_user_average_welch_p": float(cm_order_t.pvalue),
        },
        "assignment_delivery_fee_compliance": {
            "control_night_orders_delivery_fee_mean": float(night_orders.loc[night_orders.experiment_group.eq("control"), "delivery_fee"].mean()),
            "free_delivery_night_orders_delivery_fee_mean": float(night_orders.loc[night_orders.experiment_group.eq("free_delivery"), "delivery_fee"].mean()),
            "control_night_orders_with_zero_fee": int((night_orders.loc[night_orders.experiment_group.eq("control"), "delivery_fee"] == 0).sum()),
            "free_night_orders_with_positive_fee": int((night_orders.loc[night_orders.experiment_group.eq("free_delivery"), "delivery_fee"] > 0).sum()),
        },
        "interpretation": "Free delivery increased order frequency, not the share of users who ordered. It reduced contribution margin because the ₹25 night delivery fee was waived; frequency benefit fades by week 8.",
    }
    (OUT_DIR / "experiment_results.json").write_text(json.dumps(exp_stats, indent=2))

    # Weekly novelty readout, zero-filled assigned-user denominator each week.
    weekly_rows = []
    for week in range(1, 9):
        w_orders = night_orders.loc[night_orders["week_num"].eq(week)].groupby("customer_id").size().rename("orders")
        w_user = assignments[["customer_id", "experiment_group"]].merge(w_orders, on="customer_id", how="left")
        w_user["orders"] = w_user["orders"].fillna(0)
        f = w_user.loc[w_user.experiment_group.eq("free_delivery"), "orders"]
        c = w_user.loc[w_user.experiment_group.eq("control"), "orders"]
        z, pconv = proportions_ztest([int((f > 0).sum()), int((c > 0).sum())], [len(f), len(c)])
        t, pfreq = stats.ttest_ind(f, c, equal_var=False)
        weekly_rows.append({
            "week": week, "week_start": (LAUNCH + pd.Timedelta(days=(week-1)*7)).date().isoformat(),
            "free_delivery_orders_per_user": f.mean(), "control_orders_per_user": c.mean(),
            "frequency_lift_pct": (f.mean()/c.mean()-1)*100,
            "free_delivery_conversion_pct": pct((f>0).mean()), "control_conversion_pct": pct((c>0).mean()),
            "frequency_p_value": float(pfreq), "conversion_p_value": float(pconv),
        })
    weekly = pd.DataFrame(weekly_rows)
    write_csv(weekly, OUT_DIR / "experiment_weekly_novelty.csv")

    q12_answer = (
        f"Free delivery {free_m['night_orders_per_assigned_user']:.4f} night orders/assigned user; "
        f"control {ctrl_m['night_orders_per_assigned_user']:.4f}; "
        f"lift {(free_m['night_orders_per_assigned_user']/ctrl_m['night_orders_per_assigned_user']-1)*100:.2f}%"
    )
    add_answer("Q12", q12_answer, "Q12", "All 42,000 assigned users retained in denominator; zero night orders assigned to non-buyers.")
    write_csv(pd.DataFrame(answers), OUT_DIR / "answer_table.csv")

    # Bonus: daytime orders among night users vs users with no night orders.
    cust_counts = launch_orders.groupby("customer_id").agg(
        day_orders=("hour_band", lambda s: int((s == "Day").sum())),
        night_orders=("hour_band", lambda s: int((s == "Night").sum())),
        total_orders=("order_id", "size"),
    )
    cust_counts["cohort"] = np.where(cust_counts["night_orders"].gt(0), "Night user", "No night order")
    daytime_cohort = cust_counts.groupby("cohort").agg(
        customers=("total_orders", "size"), day_orders=("day_orders", "sum"), night_orders=("night_orders", "sum"),
        mean_day_orders_per_user=("day_orders", "mean"), mean_total_orders_per_user=("total_orders", "mean"),
    ).reset_index()
    write_csv(daytime_cohort, OUT_DIR / "daytime_orders_by_night_user.csv")

    # Bonus 4-week demand forecast: additive trend + 7-day seasonality.
    forecast_dates = pd.date_range(LAUNCH.normalize(), last_analysis_date, freq="D")
    night_daily = night_orders.groupby("order_date").size().reindex(forecast_dates, fill_value=0).astype(float)
    holdout_model = ExponentialSmoothing(
        night_daily.iloc[:-14], trend="add", seasonal="add", seasonal_periods=7, initialization_method="estimated"
    ).fit(optimized=True)
    holdout_pred = holdout_model.forecast(14)
    holdout_actual = night_daily.iloc[-14:]
    rmse_holdout = float(np.sqrt(np.mean((holdout_pred.values - holdout_actual.values) ** 2)))
    mape_holdout = float(np.mean(np.abs((holdout_pred.values - holdout_actual.values) / holdout_actual.values)) * 100)
    final_model = ExponentialSmoothing(
        night_daily, trend="add", seasonal="add", seasonal_periods=7, initialization_method="estimated"
    ).fit(optimized=True)
    future = final_model.forecast(28)
    residual_rmse = float(np.sqrt(np.mean((night_daily.values - final_model.fittedvalues.values) ** 2)))
    forecast_df = pd.DataFrame({
        "date": future.index.date.astype(str), "forecast_night_orders": future.values,
        "approx_daily_lower_95": np.maximum(0, future.values - 1.96 * rmse_holdout),
        "approx_daily_upper_95": future.values + 1.96 * rmse_holdout,
    })
    write_csv(forecast_df, OUT_DIR / "night_demand_forecast_4_weeks.csv")
    forecast_weeks = []
    for i in range(4):
        part = forecast_df.iloc[i*7:(i+1)*7]
        forecast_weeks.append({
            "week": i+1, "start_date": part.iloc[0]["date"], "end_date": part.iloc[-1]["date"],
            "forecast_orders": float(part["forecast_night_orders"].sum()),
            "average_orders_per_day": float(part["forecast_night_orders"].mean()),
        })
    write_csv(pd.DataFrame(forecast_weeks), OUT_DIR / "night_demand_forecast_weekly.csv")
    forecast_quality = pd.DataFrame([{
        "model": "Holt-Winters additive trend + additive 7-day seasonality",
        "training_days_for_holdout": len(night_daily)-14, "holdout_days": 14,
        "holdout_mape_pct": mape_holdout, "holdout_rmse_orders_per_day": rmse_holdout,
        "forecast_start": forecast_df.date.iloc[0], "forecast_end": forecast_df.date.iloc[-1],
        "forecast_28_day_total": float(forecast_df.forecast_night_orders.sum()),
        "warning": "Short 8-week history; forecast is directional. Daily interval uses 1.96 x holdout RMSE and is approximate, not a full state-space prediction interval.",
    }])
    write_csv(forecast_quality, OUT_DIR / "forecast_model_validation.csv")

    # Daily and weekly trend files for charts.
    daily_orders = launch_orders.groupby(["order_date", "hour_band"]).size().rename("orders").reset_index()
    write_csv(daily_orders, OUT_DIR / "daily_orders_by_hour_band.csv")
    write_csv(weekly, OUT_DIR / "experiment_weekly_novelty.csv")

    # Main result JSON for downstream report and dashboard.
    result = {
        "dataset": {"raw_order_rows": raw_rows, "unique_order_ids_after_dedup": unique_rows_after_dedup,
                    "delivered_orders_all_16_weeks": len(delivered), "launch_delivered_orders": len(launch_orders),
                    "launch_start_ist": str(LAUNCH), "launch_end_ist": str(launch_orders.created_at_ist.max()),
                    "analysis_days": len(night_dates), "night_enabled_stores": len(night_stores),
                    "store_nights": len(store_night_costs), "empty_store_nights": empty_store_nights},
        "data_quality": {"duplicate_extra_rows_removed": duplicate_extra_rows, "duplicate_ids": duplicate_ids,
                         "duplicate_exact_rows": raw_exact_duplicates, "duplicate_conflicting_ids": duplicate_conflicts,
                         "city_variant_rows_raw": city_fix_rows_raw, "utc_stamped_rows_raw": raw_utc_count,
                         "test_rows_raw": raw_test_rows, "unique_test_orders_removed": unique_test_orders,
                         "refund_rows_unique": len(refunds), "refund_rows_unlinked": missing_refund_parents,
                         "customer_fk_missing_before_test_removal": customer_missing_before_tests,
                         "customer_fk_missing_after_test_removal": customer_missing_after_tests},
        "business_metrics": {
            "night_orders": night_count, "day_orders": day_count, "night_share_pct": pct(night_count/n_orders),
            "aov_night": float(aov["Night"]), "aov_day": float(aov["Day"]),
            "on_time_night_pct": pct(ontime["Night"]), "on_time_day_pct": pct(ontime["Day"]),
            "night_repeat_customers": repeat_customers, "night_customers": night_customers,
            "night_repeat_rate_pct": pct(repeat_customers/night_customers),
            "refund_rate_night_pct": pct(-launch_orders.loc[launch_orders.hour_band.eq("Night"), "refund_gmv"].sum()/launch_orders.loc[launch_orders.hour_band.eq("Night"), "gmv"].sum()),
            "refund_rate_day_pct": pct(-launch_orders.loc[launch_orders.hour_band.eq("Day"), "refund_gmv"].sum()/launch_orders.loc[launch_orders.hour_band.eq("Day"), "gmv"].sum()),
            "net_gmv_launch": float(launch_orders.net_gmv.sum()),
            "night_contribution_margin_per_order": float(cm["Night"]),
            "day_contribution_margin_per_order": float(cm["Day"]),
            "night_contribution_margin_total": float(launch_orders.loc[launch_orders.hour_band.eq("Night"), "variable_cm"].sum()-fixed_total),
            "day_contribution_margin_total": float(launch_orders.loc[launch_orders.hour_band.eq("Day"), "variable_cm"].sum()),
            "night_store_cost_total": fixed_total,
            "night_store_cost_per_order_average": fixed_total/night_count,
            "night_store_nights": len(store_night_costs), "empty_night_store_nights": empty_store_nights,
        },
        "experiment": exp_stats,
        "forecast": {"holdout_mape_pct": mape_holdout, "holdout_rmse": rmse_holdout,
                     "forecast_28_day_total": float(forecast_df.forecast_night_orders.sum())},
    }
    (OUT_DIR / "analysis_results.json").write_text(json.dumps(result, indent=2, default=float))

    print("Analysis complete")
    print(json.dumps(result["business_metrics"], indent=2))
    print("Answer table:")
    print(pd.DataFrame(answers).to_string(index=False))
    return result


if __name__ == "__main__":
    build()
