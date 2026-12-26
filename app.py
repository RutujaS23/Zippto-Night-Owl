from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"

st.set_page_config(page_title="Zippto Night Owl | Unit Economics", page_icon="🦉", layout="wide")
st.title("🦉 Zippto Night Owl — Night Delivery Economics")
st.caption("Cleaned delivered orders · 28 Sep–22 Nov 2026 · All timestamps IST")

@st.cache_data
def load_data():
    orders = pd.read_csv(PROC / "launch_delivered_orders.csv.gz", parse_dates=["created_at_ist", "order_date", "week_start"])
    assignments = pd.read_csv(PROC / "experiment_assignment_clean.csv.gz")
    store_costs = pd.read_csv(PROC / "store_night_costs.csv", parse_dates=["order_date"])
    exp = json.loads((OUT / "experiment_results.json").read_text())
    weekly = pd.read_csv(OUT / "experiment_weekly_novelty.csv")
    return orders, assignments, store_costs, exp, weekly

orders, assignments, store_costs, exp_results, weekly = load_data()

# Sidebar filters
st.sidebar.header("Filters")
cities = sorted(orders["city_clean"].dropna().unique().tolist())
city_filter = st.sidebar.multiselect("City", cities, default=cities)
bands = ["Night", "Day"]
band_filter = st.sidebar.multiselect("Hour band", bands, default=bands)
weeks = sorted(orders["week_num"].dropna().unique().astype(int).tolist())
week_filter = st.sidebar.multiselect("Launch week", weeks, default=weeks)
groups = ["free_delivery", "control"]
group_filter = st.sidebar.multiselect("Experiment group", groups, default=groups)

f = orders.loc[
    orders["city_clean"].isin(city_filter)
    & orders["hour_band"].isin(band_filter)
    & orders["week_num"].isin(week_filter)
    & orders["experiment_group"].isin(group_filter)
].copy()

if f.empty:
    st.warning("No orders match these filters. Change one or more selections.")
    st.stop()

# KPIs based on currently selected delivered orders.
order_count = len(f)
gmv = f["gmv"].sum()
aov = f["gmv"].mean()
cm_per_order = f["full_contribution_margin"].mean()
on_time = 100 * f["on_time"].mean()
repeat_counts = f.groupby("customer_id").size()
repeat_rate = 100 * (repeat_counts.ge(2).sum() / len(repeat_counts)) if len(repeat_counts) else 0

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Delivered orders", f"{order_count:,.0f}")
c2.metric("Gross GMV", f"₹{gmv:,.0f}")
c3.metric("AOV", f"₹{aov:,.2f}")
c4.metric("Allocated CM / order", f"₹{cm_per_order:,.2f}")
c5.metric("On-time", f"{on_time:.1f}%")
c6.metric("Repeat rate*", f"{repeat_rate:.1f}%")
st.caption("*Repeat rate here is the share of customers with 2+ orders within the current filtered order set. Contribution margin/order includes allocated store-night fixed cost on night orders.")

left, right = st.columns(2)
with left:
    daily = f.groupby([f["created_at_ist"].dt.date, "hour_band"]).size().reset_index(name="orders")
    daily = daily.rename(columns={"created_at_ist": "date"})
    fig = px.line(daily, x="date", y="orders", color="hour_band", markers=True,
                  title="Daily delivered orders")
    st.plotly_chart(fig, use_container_width=True)
with right:
    city_band = f.groupby(["city_clean", "hour_band"]).agg(
        orders=("order_id", "size"), cm=("full_contribution_margin", "sum")
    ).reset_index()
    city_band["cm_per_order"] = city_band["cm"] / city_band["orders"]
    fig = px.bar(city_band, x="city_clean", y="cm_per_order", color="hour_band", barmode="group",
                 title="Allocated contribution margin per order by city", labels={"city_clean":"City", "cm_per_order":"₹ / order"})
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Experiment readout")
st.caption("The randomized comparison uses night orders and keeps all assigned customers, including zero-order users, in the denominator. For causal margin comparison, variable contribution excludes fixed store-night costs because those costs are shared and do not change with assignment.")

# Assignment denominator filtered to selected city/group. The experiment is night delivery; day filter does not alter treatment outcome.
a = assignments.loc[assignments["city"].isin(city_filter) & assignments["experiment_group"].isin(group_filter)].copy()
n = f.loc[f["hour_band"].eq("Night")].groupby("customer_id").agg(
    night_orders=("order_id", "size"), night_gmv=("gmv", "sum"), variable_cm=("variable_cm", "sum")
)
# For experiment week filters, recompute from the source order frame instead of the current hour-band filter.
exp_orders = orders.loc[
    orders["hour_band"].eq("Night")
    & orders["city_clean"].isin(city_filter)
    & orders["week_num"].isin(week_filter)
    & orders["experiment_group"].isin(group_filter)
]
n = exp_orders.groupby("customer_id").agg(
    night_orders=("order_id", "size"), night_gmv=("gmv", "sum"), variable_cm=("variable_cm", "sum")
)
u = a.merge(n, on="customer_id", how="left").fillna({"night_orders":0,"night_gmv":0,"variable_cm":0})
u["converted"] = u["night_orders"] > 0
exp_tbl = u.groupby("experiment_group").agg(
    assigned_users=("customer_id", "nunique"), night_orders=("night_orders", "sum"),
    buyers=("converted", "sum"), night_gmv=("night_gmv", "sum"), variable_cm=("variable_cm", "sum")
).reset_index()
exp_tbl["night_orders_per_assigned_user"] = exp_tbl["night_orders"] / exp_tbl["assigned_users"]
exp_tbl["night_conversion_pct"] = 100 * exp_tbl["buyers"] / exp_tbl["assigned_users"]
exp_tbl["night_aov"] = exp_tbl["night_gmv"] / exp_tbl["night_orders"].replace(0, pd.NA)
exp_tbl["variable_cm_per_assigned_user"] = exp_tbl["variable_cm"] / exp_tbl["assigned_users"]
st.dataframe(exp_tbl, use_container_width=True, hide_index=True)

novelty = weekly.loc[weekly["week"].isin(week_filter)]
novelty_series = []
if "free_delivery" in group_filter:
    novelty_series.append("free_delivery_orders_per_user")
if "control" in group_filter:
    novelty_series.append("control_orders_per_user")
if novelty_series:
    fig = px.line(novelty, x="week", y=novelty_series, markers=True,
                  title="Weekly night orders per assigned customer", labels={"value":"Orders / assigned user", "variable":"Experiment group", "week":"Launch week"})
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Night-demand forecast")
forecast = pd.read_csv(OUT / "night_demand_forecast_4_weeks.csv")
fig = px.line(forecast, x="date", y="forecast_night_orders", title="Directional 28-day night-order forecast")
st.plotly_chart(fig, use_container_width=True)
st.caption("Holt–Winters additive trend + 7-day seasonality; 14-day holdout MAPE 4.61%, RMSE 26.7 orders/day. Forecast is anchored to the 22 Nov 2026 data cutoff (23 Nov–20 Dec 2026), a historical case-study forecast rather than a current forward forecast.")

st.subheader("Filtered order drill-down")
show_cols = ["order_id","created_at_ist","city_clean","store_id","customer_id","hour_band","week_num","experiment_group","gmv","discount","delivery_fee","rider_cost","packaging_cost","allocated_store_cost","full_contribution_margin","on_time"]
st.dataframe(f[show_cols].sort_values("created_at_ist", ascending=False), use_container_width=True, hide_index=True)

with st.expander("Interpretation and metric definitions"):
    st.markdown("""
    - Night means local IST hours 00:00–03:59; day means all other hours.
    - Delivered orders only; duplicate order IDs deduplicated, test orders removed, city aliases normalized and UTC timestamps converted to IST.
    - Net revenue = 22% × (GMV − discount) + delivery fee.
    - Variable contribution = net revenue − rider cost − packaging cost.
    - Fully loaded contribution subtracts each enabled store's ₹2,300 night cost allocated over that store-night's night orders. The cost calendar includes all 16 enabled stores × 56 nights.
    - For experiment inference, use variable contribution per assigned customer; fixed store-night costs are common costs and are not changed by user-level assignment.
    """)
