#!/usr/bin/env python3
"""Create the full PDF analysis report, one-page CFO memo and report figures."""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, Image, KeepTogether)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
REPORTS = ROOT / "reports"
FIG = ROOT / "figures"
REPORTS.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# Unicode font for rupee symbol and Indian city names.
font_regular = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font_bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
if Path(font_regular).exists():
    pdfmetrics.registerFont(TTFont("DejaVu", font_regular))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", font_bold))
    FONT, BOLD = "DejaVu", "DejaVu-Bold"
else:
    FONT, BOLD = "Helvetica", "Helvetica-Bold"

results = json.loads((OUT / "analysis_results.json").read_text())
exp = results["experiment"]
metrics = results["business_metrics"]
audit = pd.read_csv(OUT / "data_quality_audit.csv")
answers = pd.read_csv(OUT / "answer_table.csv")
city_econ = pd.read_csv(OUT / "unit_economics_city_hour.csv")
bands = pd.read_csv(OUT / "unit_economics_hour_band.csv")
weekly = pd.read_csv(OUT / "experiment_weekly_novelty.csv")
daytime = pd.read_csv(OUT / "daytime_orders_by_night_user.csv")
forecast_weekly = pd.read_csv(OUT / "night_demand_forecast_weekly.csv")
forecast_validation = pd.read_csv(OUT / "forecast_model_validation.csv").iloc[0]

# Create simple charts from exported analysis tables.
fig, ax = plt.subplots(figsize=(8.2, 3.5))
piv = city_econ.pivot(index="city", columns="hour_band", values="contribution_margin_per_order")
piv = piv.reindex(["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"])
piv.plot(kind="bar", ax=ax)
ax.axhline(0, linewidth=0.8)
ax.set_ylabel("Contribution margin / order (₹)")
ax.set_xlabel("")
ax.set_title("Fully loaded contribution margin by city and hour band")
ax.legend(title="Hour band", frameon=False)
ax.tick_params(axis="x", rotation=0)
fig.tight_layout()
fig.savefig(FIG / "city_hour_contribution.png", dpi=170)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8.2, 3.2))
ax.plot(weekly["week"], weekly["frequency_lift_pct"], marker="o", label="Free-delivery frequency lift")
ax.axhline(0, linewidth=0.8)
ax.set_xlabel("Week since launch")
ax.set_ylabel("Lift vs control (%)")
ax.set_title("Free-delivery frequency lift fades across the 8-week test")
ax.set_xticks(weekly["week"])
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "weekly_novelty.png", dpi=170)
plt.close(fig)

forecast_daily = pd.read_csv(OUT / "night_demand_forecast_4_weeks.csv")
fig, ax = plt.subplots(figsize=(8.2, 3.2))
ax.plot(pd.to_datetime(forecast_daily["date"]), forecast_daily["forecast_night_orders"], marker=".")
ax.fill_between(pd.to_datetime(forecast_daily["date"]), forecast_daily["approx_daily_lower_95"], forecast_daily["approx_daily_upper_95"], alpha=0.18)
ax.set_ylabel("Forecast night orders / day")
ax.set_title("Directional 28-day forecast (Holt–Winters trend + weekly seasonality)")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(FIG / "night_demand_forecast.png", dpi=170)
plt.close(fig)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleCustom", parent=styles["Title"], fontName=BOLD, fontSize=21, leading=25, textColor=colors.HexColor("#17324D"), spaceAfter=8))
styles.add(ParagraphStyle(name="SubTitle", parent=styles["Normal"], fontName=FONT, fontSize=9, leading=13, textColor=colors.HexColor("#536575"), spaceAfter=10))
styles.add(ParagraphStyle(name="H1Custom", parent=styles["Heading1"], fontName=BOLD, fontSize=15, leading=18, textColor=colors.HexColor("#17324D"), spaceBefore=5, spaceAfter=6))
styles.add(ParagraphStyle(name="H2Custom", parent=styles["Heading2"], fontName=BOLD, fontSize=10.5, leading=13, textColor=colors.HexColor("#245B7A"), spaceBefore=6, spaceAfter=4))
styles.add(ParagraphStyle(name="BodyCustom", parent=styles["BodyText"], fontName=FONT, fontSize=8.3, leading=11.3, spaceAfter=4))
styles.add(ParagraphStyle(name="SmallCustom", parent=styles["BodyText"], fontName=FONT, fontSize=7.2, leading=9.2, spaceAfter=2))
styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontName=BOLD, fontSize=10, leading=14, textColor=colors.HexColor("#17324D"), backColor=colors.HexColor("#EAF1F6"), borderPadding=8, spaceBefore=4, spaceAfter=8))
styles.add(ParagraphStyle(name="MemoTitle", parent=styles["Title"], fontName=BOLD, fontSize=18, leading=21, textColor=colors.HexColor("#17324D"), spaceAfter=5))
styles.add(ParagraphStyle(name="MemoBody", parent=styles["BodyText"], fontName=FONT, fontSize=8.5, leading=11.5, spaceAfter=4))


def P(txt, style="BodyCustom"):
    return Paragraph(txt, styles[style])

def money(v):
    return f"-₹{abs(v):,.2f}" if v < 0 else f"₹{v:,.2f}"

def fmt_p(p):
    return f"{p:.2e}" if p < 0.001 else f"{p:.3f}"

def make_table(data, widths=None, font_size=7.1, header=True):
    cell_style = ParagraphStyle(
        name=f"TableCell{font_size}", fontName=FONT, fontSize=font_size,
        leading=font_size + 1.4, spaceAfter=0, spaceBefore=0,
    )
    header_style = ParagraphStyle(
        name=f"TableHeader{font_size}", fontName=BOLD, fontSize=font_size,
        leading=font_size + 1.4, textColor=colors.white, spaceAfter=0, spaceBefore=0,
    )
    wrapped = []
    for row_index, row in enumerate(data):
        wrapped.append([
            cell if isinstance(cell, Paragraph) else Paragraph(str(cell), header_style if header and row_index == 0 else cell_style)
            for cell in row
        ])
    t = Table(wrapped, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("FONTNAME", (0,0), (-1,-1), FONT),
        ("FONTSIZE", (0,0), (-1,-1), font_size),
        ("LEADING", (0,0), (-1,-1), font_size + 1.5),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING", (0,0), (-1,-1), 5),
        ("RIGHTPADDING", (0,0), (-1,-1), 5),
        ("TOPPADDING", (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("LINEBELOW", (0,0), (-1,-1), 0.25, colors.HexColor("#D6DEE5")),
    ]
    if header:
        commands += [("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17324D")),
                     ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                     ("FONTNAME", (0,0), (-1,0), BOLD)]
    t.setStyle(TableStyle(commands))
    return t

def footer(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(colors.HexColor("#D6DEE5"))
    canvas.line(16*mm, 13*mm, w-16*mm, 13*mm)
    canvas.setFont(FONT, 7)
    canvas.setFillColor(colors.HexColor("#657786"))
    canvas.drawString(16*mm, 8*mm, "Zippto Night Owl | Data Analyst case study | Dataset v1.1")
    canvas.drawRightString(w-16*mm, 8*mm, f"Page {doc.page}")
    canvas.restoreState()

# Main report
story = []
story += [P("ZIPPTO NIGHT OWL", "TitleCustom"),
          P("Data-quality audit, unit economics, experiment readout and CFO recommendation | Analysis window: 28 Sep–22 Nov 2026 (IST)", "SubTitle"),
          P("Executive summary", "H1Custom"),
          P("<b>Decision:</b> Do not roll out blanket free night delivery. The night service is materially loss-making after fixed store-night costs, while free delivery increases order frequency but does not meaningfully increase the share of customers who order. The frequency lift fades to zero by week 8 and treatment reduces contribution per assigned user.", "Callout")]

kpi_data = [
    ["Clean delivered orders", "Since-launch orders", "Night share", "Night CM / order", "Day CM / order"],
    [f"{results['dataset']['delivered_orders_all_16_weeks']:,}", f"{results['dataset']['launch_delivered_orders']:,}", f"{metrics['night_share_pct']:.2f}%", money(metrics['night_contribution_margin_per_order']), money(metrics['day_contribution_margin_per_order'])]
]
story += [make_table(kpi_data, [34*mm,34*mm,27*mm,35*mm,35*mm], 7.2), Spacer(1, 6),
          P("Three pieces of evidence", "H2Custom"),
          P(f"1. <b>Night economics:</b> {money(metrics['night_contribution_margin_total'])} total night contribution, or {money(metrics['night_contribution_margin_per_order'])} per night order, after ₹{metrics['night_store_cost_total']:,.0f} of fixed store-night costs. Day contribution is {money(metrics['day_contribution_margin_per_order'])} per order.", "BodyCustom"),
          P(f"2. <b>Free-delivery trade-off:</b> order frequency rose {exp['differences_free_minus_control']['orders_per_assigned_user_lift_pct']:.2f}% (95% CI +10.02% to +19.72%; p={fmt_p(exp['tests']['frequency_user_level_welch_p'])}), but night conversion increased only {exp['differences_free_minus_control']['night_conversion_percentage_points']:.2f} percentage points (95% CI -0.44 to +1.11 pp; p={exp['tests']['conversion_two_proportion_z_p']:.3f}). Variable contribution fell ₹12.48 per assigned user (95% CI -₹14.15 to -₹10.79; p={fmt_p(exp['tests']['variable_margin_user_level_welch_p'])}).", "BodyCustom"),
          P(f"3. <b>Novelty fades:</b> frequency lift fell from {weekly.iloc[0]['frequency_lift_pct']:.2f}% in week 1 to {weekly.iloc[-1]['frequency_lift_pct']:.2f}% in week 8. The night repeat rate is {metrics['night_repeat_rate_pct']:.2f}%, which shows a repeat-user base, but does not make the current unit economics positive.", "BodyCustom"),
          P("Recommended action", "H2Custom"),
          P("Keep night service on a selective basis; do not fund a blanket delivery-fee waiver. Prioritise operational changes in Hyderabad and Gurugram, where fully loaded night contribution is most negative. Use Bengaluru as the first break-even pilot candidate. Test targeted fee support or minimum-basket thresholds, measure contribution per assigned user, and continue the cohort readout beyond the novelty period.", "BodyCustom"),
          PageBreak()]

# Data quality page
story += [P("1. Data quality and analysis scope", "H1Custom"),
          P("The order source contains duplicate order identifiers, case/alias differences in cities, mixed timezone conventions, test records, refunds as negative rows and cancelled orders. The pipeline validates and documents these transformations before computing any business metric.", "BodyCustom")]
audit_view = [ ["Issue / stage", "Before", "After", "Treatment"] ]
for r in audit.itertuples(index=False):
    audit_view.append([str(r.issue_or_stage), f"{int(r.raw_or_before_count):,}", f"{int(r.after_cleaning_count):,}", str(r.fix_or_interpretation)])
story += [make_table(audit_view, [37*mm,19*mm,19*mm,100*mm], 6.1), Spacer(1, 5),
          P("Important time-window reconciliation", "H2Custom"),
          P("The raw maximum timestamp is 23 Nov 2026 05:03:47 IST, but it belongs to a REFUNDED event (order ID suffix -R), not a delivered order. The maximum delivered order timestamp is 22 Nov 2026 23:59:33 IST. Since the question is answered on delivered orders, the launch window contains 56 calendar nights: 16 night-enabled stores × 56 dates = 896 store-nights (₹2,060,800 fixed cost). All store-night rows are generated from the full store-by-date calendar, not only observed order rows; there are zero empty store-nights in this dataset.", "BodyCustom"),
          P("Other reconciliation checks", "H2Custom"),
          P("There are 3,702 extra duplicate rows across 3,702 repeated order IDs; 1,133 are exact full-row duplicates. After city and timestamp normalization, repeated IDs have no conflicting business fields. The 900 unique test orders are removed. All 10,005 unique refund rows link to a delivered parent, and all 900 customer-key misses disappear after test-order removal. No delivered row is missing delivery duration and no store/rider foreign-key misses remain.", "BodyCustom"),
          PageBreak()]

# Answers page
story += [P("2. Answers to the 12 business questions", "H1Custom"),
          P("All figures below are computed from the cleaned population defined in questions.md. Night = local IST [00:00, 04:00); day = all other hours. Net GMV includes linked refund rows.", "BodyCustom")]
ans_data = [["Q", "Answer", "Method / query"]]
method_notes = {
"Q01":"COUNT(*) from all cleaned delivered orders, all 16 weeks.",
"Q02":"SUM(delivered GMV + linked negative refund GMV) by canonical city; rank descending.",
"Q03":"Night delivered orders / all delivered launch orders.",
"Q04":"AVG(gmv) by hour band; gross GMV AOV.",
"Q05":"AVG(delivered_minutes <= promised_minutes) by hour band.",
"Q06":"(22% × (GMV − discount) + delivery fee − rider − packaging − night store cost) / orders.",
"Q07":"City night variable CM minus city fixed night-store costs, divided by city night orders.",
"Q08":"Customers with >=2 night orders / customers with >=1 night order.",
"Q09":"Absolute linked refund GMV / parent delivered GMV by hour band.",
"Q10":"Raw row count − distinct order_id count.",
"Q11":"Count raw created_at timestamps explicitly marked Z or +00:00.",
"Q12":"Night delivered orders / all assigned users, including zero-order users; calculate treatment lift vs control."
}
for r in answers.itertuples(index=False):
    pretty_answer = str(r.answer).replace("₹-", "-₹")
    ans_data.append([r.question_id, pretty_answer, method_notes[r.question_id]])
story += [make_table(ans_data, [12*mm,62*mm,101*mm], 6.4), Spacer(1, 4),
          P("City net GMV ranking", "H2Custom")]
city_gmv = pd.read_csv(OUT / "net_gmv_by_city.csv")
city_data = [["Rank", "City", "Delivered orders", "Gross GMV", "Refunds", "Net GMV"]]
for r in city_gmv.itertuples(index=False):
    city_data.append([str(int(r.rank)), r.city_clean, f"{int(r.orders):,}", money(r.gmv), money(r.refund_gmv), money(r.net_gmv)])
story += [make_table(city_data, [13*mm,31*mm,28*mm,30*mm,27*mm,30*mm], 6.8), PageBreak()]

# Unit economics page
story += [P("3. Unit economics: night versus day", "H1Custom"),
          P("Net revenue = 22% × (GMV − discount) + delivery fee. Variable contribution subtracts rider cost (hour-specific) and ₹7 packaging per order. Fully loaded night contribution also subtracts ₹2,300 for each night-enabled store on each calendar night.", "BodyCustom")]
be = bands.set_index("hour_band")
unit_data = [["Metric", "Day", "Night"]]
for label, key, fmt in [
    ("Delivered orders","orders",lambda x:f"{int(x):,}"),
    ("Gross GMV","gmv",money),
    ("Net revenue after discounts","net_revenue_after_discount",money),
    ("Rider cost","rider_cost",money),
    ("Packaging cost","packaging_cost",money),
    ("Night store fixed cost","night_store_cost",money),
    ("Total contribution margin","contribution_margin_total",money),
    ("Contribution margin / order","contribution_margin_per_order",money),
    ("On-time %","on_time_pct",lambda x:f"{x:.2f}%"),
    ("Refund rate","refund_rate_pct",lambda x:f"{x:.2f}%"),
]:
    unit_data.append([label, fmt(be.loc['Day',key]), fmt(be.loc['Night',key])])
story += [make_table(unit_data, [68*mm,67*mm,67*mm], 7), Spacer(1, 5),
          Image(str(FIG / "city_hour_contribution.png"), width=176*mm, height=75*mm),
          P("City-level night margin per order", "H2Custom")]
city_night = city_econ.loc[city_econ.hour_band.eq("Night")].sort_values("contribution_margin_per_order")
city_night_data = [["City", "Night orders", "Fixed store cost", "CM / night order"]]
for r in city_night.itertuples(index=False):
    city_night_data.append([r.city, f"{int(r.orders):,}", money(r.night_store_cost), money(r.contribution_margin_per_order)])
story += [make_table(city_night_data, [47*mm,37*mm,50*mm,53*mm], 7),
          P("Interpretation: night service has positive variable contribution before fixed store costs (about ₹48.68 per order), but the fixed cost load is large enough to make the fully loaded result negative. Hyderabad is the weakest city; Bengaluru is closest to break-even. The night on-time rate is higher than day in this dataset, so delivery speed alone does not explain the loss.", "SmallCustom"), PageBreak()]

# Experiment page
story += [P("4. Free-delivery experiment", "H1Custom"),
          P("The randomisation unit is the assigned customer. The denominator includes all assigned users, even if they placed zero night orders. The primary metric is night delivered orders per assigned user.", "BodyCustom")]
free = exp["free_delivery"]; ctrl = exp["control"]; diff=exp["differences_free_minus_control"]; ci=exp["confidence_intervals_95"]; tests=exp["tests"]
exp_table = [["Metric", "Free delivery", "Control", "Difference / test"]]
exp_table += [
    ["Assigned users", f"{free['assigned_users']:,}", f"{ctrl['assigned_users']:,}", "50/50 allocation check p=0.339"],
    ["Night orders", f"{free['night_orders']:,}", f"{ctrl['night_orders']:,}", ""],
    ["Night orders / assigned user", f"{free['night_orders_per_assigned_user']:.4f}", f"{ctrl['night_orders_per_assigned_user']:.4f}", f"+{diff['orders_per_assigned_user']:.4f} (+{diff['orders_per_assigned_user_lift_pct']:.2f}%); CI +{ci['orders_per_user_lift_pct'][0]:.2f}% to +{ci['orders_per_user_lift_pct'][1]:.2f}%; p={fmt_p(tests['frequency_user_level_welch_p'])}"],
    ["Night conversion", f"{free['night_conversion_pct']:.2f}%", f"{ctrl['night_conversion_pct']:.2f}%", f"+{diff['night_conversion_percentage_points']:.2f} pp; CI -0.44 to +1.11 pp; p={tests['conversion_two_proportion_z_p']:.3f}"],
    ["Night AOV", money(free['night_aov']), money(ctrl['night_aov']), f"+{diff['night_aov']:.2f}; CI {money(ci['aov_diff'][0])} to {money(ci['aov_diff'][1])}; p={tests['aov_buyer_user_average_welch_p']:.3f}"],
    ["Variable CM / assigned user", money(free['variable_cm_per_assigned_user']), money(ctrl['variable_cm_per_assigned_user']), f"{money(diff['variable_cm_per_assigned_user'])}; CI {money(ci['variable_cm_per_user_diff'][0])} to {money(ci['variable_cm_per_user_diff'][1])}; p={fmt_p(tests['variable_margin_user_level_welch_p'])}"],
    ["Variable CM / night order", money(free['variable_cm_per_order']), money(ctrl['variable_cm_per_order']), f"{money(diff['variable_cm_per_order'])}; CI {money(ci['variable_cm_per_order_diff'][0])} to {money(ci['variable_cm_per_order_diff'][1])}"],
]
story += [make_table(exp_table, [39*mm,28*mm,28*mm,99*mm], 6.2), Spacer(1, 5),
          P("Randomisation and compliance", "H2Custom"),
          P("Group sizes are 21,098 free-delivery users and 20,902 control users (50/50 allocation χ² p=0.339). City composition is balanced (χ² p=0.492). Pre-launch delivered orders per user (p=0.826) and pre-launch GMV per user (p=0.534) show no detectable imbalance. Control night orders have a ₹25 average delivery fee and none are zero-fee; free-delivery orders have a ₹0 average fee and none have positive fee, consistent with the assignment.", "BodyCustom"),
          Image(str(FIG / "weekly_novelty.png"), width=176*mm, height=68*mm),
          P("The week-by-week frequency lift is +36.57%, +27.19%, +12.05%, +14.42%, +10.19%, +12.51%, +7.47%, then -0.03% in week 8. This suggests the effect is a fading incentive/novelty response rather than a durable step-change. Weekly p-values are exploratory and are not multiplicity-adjusted.", "SmallCustom"),
          P("Causal interpretation: offering free night delivery increased frequency among assigned customers, but did not significantly increase the share who ordered. Because the fixed night-store cost is common and not controlled by customer assignment, the clean causal margin measure is variable contribution per assigned user (not the allocated fixed-cost margin). That metric fell by ₹12.48.", "BodyCustom"), PageBreak()]

# Bonus and AI judgment page
story += [P("5. Bonus analysis, forecast and AI judgment", "H1Custom"),
          P("Do night users also order more during the day?", "H2Custom")]
day_data = [["Cohort", "Customers", "Day orders", "Mean day orders / customer", "Mean total orders / customer"]]
for r in daytime.itertuples(index=False):
    day_data.append([r.cohort, f"{int(r.customers):,}", f"{int(r.day_orders):,}", f"{r.mean_day_orders_per_user:.2f}", f"{r.mean_total_orders_per_user:.2f}"])
story += [make_table(day_data, [34*mm,27*mm,29*mm,43*mm,43*mm], 7),
          P("Night users averaged 3.44 daytime orders per customer, compared with 3.97 for customers with no night order. This descriptive comparison does not show that night ordering increases daytime frequency. Night users are heavier overall users (6.71 total orders per customer versus 3.97), but they do not average more daytime orders. This is not a causal comparison.", "BodyCustom"),
          P("4-week night-demand forecast", "H2Custom"),
          Image(str(FIG / "night_demand_forecast.png"), width=176*mm, height=67*mm)]
forecast_data = [["Week", "Dates", "Forecast night orders", "Average / day"]]
for r in forecast_weekly.itertuples(index=False):
    forecast_data.append([str(int(r.week)), f"{r.start_date} to {r.end_date}", f"{r.forecast_orders:,.0f}", f"{r.average_orders_per_day:,.1f}"])
story += [make_table(forecast_data, [17*mm,69*mm,44*mm,42*mm], 7),
          P(f"Model: Holt–Winters additive trend + additive 7-day seasonality. A 14-day holdout produced MAPE {forecast_validation['holdout_mape_pct']:.2f}% and RMSE {forecast_validation['holdout_rmse_orders_per_day']:.1f} orders/day. Total forecast is {forecast_validation['forecast_28_day_total']:,.0f} night orders for 23 Nov–20 Dec 2026, anchored to the 22 Nov dataset cutoff. These forecast dates are historical relative to 26 Dec 2026; treat this as a cutoff-anchored case-study forecast, not a current forward forecast. Intervals shown are approximate (±1.96 × holdout RMSE), and the forecast is directional due to only eight launch weeks.", "SmallCustom"),
          P("AI judgment", "H2Custom"),
          P("AI assisted with analysis scaffolding, SQL drafting and narrative review. Every result was checked using row-count reconciliations, unique-order checks, timestamp conversion, refund-to-parent joins, foreign-key validation, order/city/hour-band totals and assignment balance. One AI draft incorrectly suggested that the 23 Nov 05:03:47 IST maximum timestamp required a 57th night of store costs. The raw record is a REFUNDED event, not a delivered order; the final delivered order is 22 Nov 23:59:33, so the correct cost calendar is 56 nights. The late refund still reduces the parent order's net GMV.", "BodyCustom"),
          P("Limitations and risks", "H2Custom"),
          P("The launch observation window is eight weeks, so the novelty readout is short. Night store fixed costs are allocated evenly by store-night over its observed orders; the all-store-night schedule is complete here, but future zero-order nights would increase losses. AOV and refund rates are observational summaries, not causal experiment effects. The demand forecast is univariate and should be refreshed weekly, with weather, promotions, paydays, holidays and rider supply added if available.", "BodyCustom")]

report_path = REPORTS / "zippto_night_owl_analysis_report.pdf"
doc = SimpleDocTemplate(str(report_path), pagesize=A4, rightMargin=16*mm, leftMargin=16*mm, topMargin=14*mm, bottomMargin=19*mm, title="Zippto Night Owl Analysis Report", author="Data Analyst Case Study")
doc.build(story, onFirstPage=footer, onLaterPages=footer)

# One-page CFO memo
memo_story = [P("ZIPPTO NIGHT OWL | CFO DECISION MEMO", "MemoTitle"),
              P("To: CFO and Growth Leadership | Date: 26 Dec 2026 | Decision: Do not scale blanket free delivery", "SubTitle"),
              P("Recommendation", "H2Custom"), Spacer(1, 3),
              P("Do not continue the blanket ₹25 night-delivery fee waiver or expand night delivery uniformly. Keep the night service only in locations where store-level costs can be reduced or basket economics can be improved. Run targeted pricing and operational experiments before scaling.", "Callout"),
              P("Three evidence points", "H2Custom"),
              P(f"<b>1. Night orders lose money after fixed costs.</b> Across {metrics['night_orders']:,} night orders, total fully loaded contribution is {money(metrics['night_contribution_margin_total'])}, or {money(metrics['night_contribution_margin_per_order'])} per order. Day orders earn {money(metrics['day_contribution_margin_per_order'])} per order. Night store fixed costs total ₹{metrics['night_store_cost_total']:,.0f} across 16 stores and 56 nights.", "MemoBody"),
              P(f"<b>2. Free delivery buys frequency, not conversion.</b> Treatment delivers {free['night_orders_per_assigned_user']:.4f} night orders per assigned customer versus {ctrl['night_orders_per_assigned_user']:.4f} in control (+{diff['orders_per_assigned_user_lift_pct']:.2f}%, 95% CI +10.02% to +19.72%, p={fmt_p(tests['frequency_user_level_welch_p'])}). Conversion is +{diff['night_conversion_percentage_points']:.2f} percentage points and not significant (p={tests['conversion_two_proportion_z_p']:.3f}); AOV difference is only {money(diff['night_aov'])} (p={tests['aov_buyer_user_average_welch_p']:.3f}).", "MemoBody"),
              P(f"<b>3. The offer damages user-level contribution and fades.</b> Variable contribution per assigned user is {money(free['variable_cm_per_assigned_user'])} in treatment versus {money(ctrl['variable_cm_per_assigned_user'])} in control: {money(diff['variable_cm_per_assigned_user'])} (95% CI {money(ci['variable_cm_per_user_diff'][0])} to {money(ci['variable_cm_per_user_diff'][1])}; p={fmt_p(tests['variable_margin_user_level_welch_p'])}). Frequency lift fades from {weekly.iloc[0]['frequency_lift_pct']:.1f}% in week 1 to {weekly.iloc[-1]['frequency_lift_pct']:.2f}% in week 8.", "MemoBody"),
              P("Where to act", "H2Custom"),
              P("Prioritise Hyderabad (-₹52.14/night order) and Gurugram (-₹50.65) for operational redesign. Bengaluru is closest to break-even (-₹1.77), making it the best city for a limited efficiency pilot. Keep Mumbai under review (-₹9.41). Test a minimum-basket threshold, partial or targeted fee subsidy, and rider/dispatch improvements. Gate any expansion on positive fully loaded CM and a sustained lift beyond week 8.", "MemoBody"),
              P("Risks and guardrails", "H2Custom"),
              P("Only eight weeks of post-launch data are available; repeat rate is high (85.72%) but does not prove incrementality. The randomised test shows balanced allocation and pre-period metrics, but customer conversion is not significantly improved. Monitor refunds (2.72% night vs 1.81% day), on-time performance (80.31% night), customer retention, rider supply and zero-order store-nights. Fixed store-night costs are common costs and are excluded from the treatment-vs-control causal margin, but are included in the overall CFO unit economics.", "MemoBody"),
              Spacer(1, 5),
              P("Bottom line: Night delivery may serve a repeat-user need, but free delivery is not a profitable habit-building lever in this test. Preserve selectively; reprice and redesign before scaling.", "Callout")]
memo_path = REPORTS / "zippto_cfo_memo.pdf"
memo_doc = SimpleDocTemplate(str(memo_path), pagesize=A4, rightMargin=15*mm, leftMargin=15*mm, topMargin=12*mm, bottomMargin=15*mm, title="Zippto Night Owl CFO Memo", author="Data Analyst Case Study")
memo_doc.build(memo_story)

# Markdown version to make report contents easy to inspect in GitHub.
md = f'''# Zippto Night Owl — Analytics Report\n\n## CFO decision\n\n**Do not roll out blanket free night delivery.** Night contribution is {money(metrics['night_contribution_margin_per_order'])}/order after fixed store-night costs versus {money(metrics['day_contribution_margin_per_order'])}/day order. Free delivery produces +{diff['orders_per_assigned_user_lift_pct']:.2f}% night order frequency per assigned user but does not significantly increase conversion (+{diff['night_conversion_percentage_points']:.2f} pp, p={tests['conversion_two_proportion_z_p']:.3f}); variable contribution per assigned user falls by {money(diff['variable_cm_per_assigned_user'])}.\n\n## 12 answers\n\n| ID | Answer |\n|---|---|\n'''
for r in answers.itertuples(index=False):
    md += f"| {r.question_id} | {str(r.answer).replace('₹-', '-₹')} |\n"
md += f'''\n## Key experiment results\n\n- Free delivery: {free['night_orders']:,} night orders / {free['assigned_users']:,} users = {free['night_orders_per_assigned_user']:.4f} orders/user.\n- Control: {ctrl['night_orders']:,} night orders / {ctrl['assigned_users']:,} users = {ctrl['night_orders_per_assigned_user']:.4f} orders/user.\n- Frequency lift: +{diff['orders_per_assigned_user_lift_pct']:.2f}% (95% CI +10.02% to +19.72%; p={fmt_p(tests['frequency_user_level_welch_p'])}).\n- Conversion: +{diff['night_conversion_percentage_points']:.2f} percentage points (95% CI -0.44 to +1.11; p={tests['conversion_two_proportion_z_p']:.3f}).\n- AOV difference: {money(diff['night_aov'])} (95% CI {money(ci['aov_diff'][0])} to {money(ci['aov_diff'][1])}; p={tests['aov_buyer_user_average_welch_p']:.3f}).\n- Variable contribution per assigned user: treatment {money(free['variable_cm_per_assigned_user'])}; control {money(ctrl['variable_cm_per_assigned_user'])}; difference {money(diff['variable_cm_per_assigned_user'])} (95% CI {money(ci['variable_cm_per_user_diff'][0])} to {money(ci['variable_cm_per_user_diff'][1])}; p={fmt_p(tests['variable_margin_user_level_welch_p'])}).\n- Weekly frequency lift declines from {weekly.iloc[0]['frequency_lift_pct']:.2f}% in week 1 to {weekly.iloc[-1]['frequency_lift_pct']:.2f}% in week 8.\n\n## Data quality\n\n- Raw rows: 340,249; unique order IDs after deduplication: 336,547.\n- Duplicate extra rows removed: 3,702; 1,133 were exact full-row duplicates.\n- City alias/case/whitespace rows normalized: 102,359 across 9 non-canonical variants.\n- UTC-stamped raw rows: 102,224; converted to Asia/Kolkata.\n- Unique test orders excluded: 900 (917 raw rows including duplicates).\n- Clean delivered orders: 316,981. Linked refund rows: 10,005; cancelled rows excluded: 8,661.\n- Launch delivered orders: {results['dataset']['launch_delivered_orders']:,}; night orders: {metrics['night_orders']:,} ({metrics['night_share_pct']:.2f}%).\n- 56 nights × 16 enabled stores = 896 store-nights; fixed night store cost: ₹{metrics['night_store_cost_total']:,.0f}.\n\n## Bonus: daytime behaviour and forecast\n\n- Night users: {int(daytime.loc[daytime.cohort=='Night user','customers'].iloc[0]):,} customers; {daytime.loc[daytime.cohort=='Night user','mean_day_orders_per_user'].iloc[0]:.2f} day orders/customer.\n- Customers without night orders: {int(daytime.loc[daytime.cohort=='No night order','customers'].iloc[0]):,}; {daytime.loc[daytime.cohort=='No night order','mean_day_orders_per_user'].iloc[0]:.2f} day orders/customer. This descriptive comparison does not establish causal daytime lift.\n- 28-day Holt–Winters forecast anchored to the 22 Nov data cutoff: {forecast_validation['forecast_28_day_total']:,.0f} night orders for 23 Nov–20 Dec 2026; 14-day holdout MAPE {forecast_validation['holdout_mape_pct']:.2f}%. This calendar window is now historical relative to 26 Dec 2026, so it is a cutoff-anchored case-study forecast rather than a current forward forecast.\n\n## AI judgment\n\nAI assisted with code structure, SQL drafting and report wording. Outputs were validated with independent row counts, duplicate checks, timezone checks, foreign-key checks, refund-parent joins and reconciliation across summary tables. One draft incorrectly treated the latest raw timestamp (23 Nov 05:03:47 IST) as a new delivered day. The row is a refund event; the final delivered order is 22 Nov 23:59:33. The analysis correctly uses 56 delivered calendar nights for fixed store costs while keeping the refund linked to the original order.\n'''
(REPORTS / "Zippto_Analysis_Report.md").write_text(md, encoding="utf-8")
print(report_path)
print(memo_path)
