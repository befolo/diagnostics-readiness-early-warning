#!/usr/bin/env python3
"""Build a synthetic LMIS-inspired diagnostics readiness dashboard."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio

SEED = 42
N_FACILITIES = 60
N_MONTHS = 12
FRAGILE_SHARE = 0.12
TARGET_DAYS = 30

PRODUCTS: List[str] = [
    "HIV test",
    "Syphilis test",
    "Hb test",
    "Malaria RDT",
    "HepB test",
    "Pregnancy test",
]

BASE_CONSUMPTION = {
    "HIV test": 115,
    "Syphilis test": 90,
    "Hb test": 140,
    "Malaria RDT": 170,
    "HepB test": 75,
    "Pregnancy test": 130,
}

REGIONS = ["North", "South", "East", "West", "Central"]


def ensure_directories(project_root: Path) -> Dict[str, Path]:
    docs_assets = project_root / "docs" / "assets"
    data_outputs = project_root / "data" / "outputs"
    docs_assets.mkdir(parents=True, exist_ok=True)
    data_outputs.mkdir(parents=True, exist_ok=True)
    return {"docs_assets": docs_assets, "data_outputs": data_outputs}


def build_months(n_months: int = N_MONTHS) -> pd.DatetimeIndex:
    end_month = pd.Timestamp.today().to_period("M").to_timestamp()
    return pd.date_range(end=end_month, periods=n_months, freq="MS")


def build_facilities(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    facility_ids = [f"FAC-{idx:03d}" for idx in range(1, N_FACILITIES + 1)]
    facility_names = [f"Facility {idx:02d}" for idx in range(1, N_FACILITIES + 1)]
    regions = rng.choice(REGIONS, size=N_FACILITIES, replace=True)

    fragile_count = max(1, int(round(FRAGILE_SHARE * N_FACILITIES)))
    fragile_ids = set(rng.choice(facility_ids, size=fragile_count, replace=False).tolist())
    fragile_flags = [1 if facility_id in fragile_ids else 0 for facility_id in facility_ids]

    return pd.DataFrame(
        {
            "facility_id": facility_ids,
            "facility_name": facility_names,
            "region": regions,
            "fragile_facility_flag": fragile_flags,
        }
    )


def simulate_data(
    facilities: pd.DataFrame,
    months: pd.DatetimeIndex,
    seed: int = SEED,
    consumption_scale: float = 1.0,
    deliveries_scale: float = 1.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records: List[Dict[str, object]] = []

    for facility in facilities.itertuples(index=False):
        facility_factor = rng.lognormal(mean=0.0, sigma=0.24)
        fragile = bool(facility.fragile_facility_flag)

        for product in PRODUCTS:
            base_lambda = max(2.0, BASE_CONSUMPTION[product] * facility_factor * consumption_scale)
            stock_prev = int(max(0, rng.normal(loc=base_lambda * 1.6, scale=base_lambda * 0.35)))
            delivery_reliability = rng.normal(loc=1.0, scale=0.07) - (0.20 if fragile else 0.0)

            for month in months:
                seasonal = 1.0 + 0.10 * np.sin((month.month - 1) * 2.0 * np.pi / 12.0)
                demand_lambda = max(1.0, base_lambda * seasonal * rng.normal(1.0, 0.08))
                consumption = int(rng.poisson(lam=demand_lambda))

                functionality_fail_prob = 0.12 if fragile else 0.02
                functionality_flag = int(rng.random() > functionality_fail_prob)

                delivery_mean = consumption * (0.95 if fragile else 1.08)
                delivery_mean *= rng.normal(1.0, 0.20)

                disruption_prob = 0.22 if fragile else 0.05
                if rng.random() < disruption_prob:
                    delivery_mean *= rng.uniform(0.2, 0.7)

                if functionality_flag == 0:
                    delivery_mean *= rng.uniform(0.2, 0.6)

                deliveries = int(
                    max(0, round(delivery_mean * max(0.1, delivery_reliability) * deliveries_scale))
                )

                stock_on_hand = int(max(0, stock_prev + deliveries - consumption))
                stockout_flag = int(stock_on_hand == 0)

                expiry_center = 230.0 - 0.80 * stock_on_hand + rng.normal(0, 26)
                expiry_risk_days = int(np.clip(expiry_center, 15, 365))
                near_expiry_flag = int(expiry_risk_days < 90)

                records.append(
                    {
                        "month": month.strftime("%Y-%m"),
                        "facility_id": facility.facility_id,
                        "facility_name": facility.facility_name,
                        "region": facility.region,
                        "product": product,
                        "stock_on_hand": stock_on_hand,
                        "consumption": int(consumption),
                        "deliveries": deliveries,
                        "stockout_flag": stockout_flag,
                        "expiry_risk_days": expiry_risk_days,
                        "near_expiry_flag": near_expiry_flag,
                        "functionality_flag": functionality_flag,
                        "fragile_facility_flag": int(fragile),
                    }
                )
                stock_prev = stock_on_hand

    raw_df = pd.DataFrame.from_records(records)
    raw_df["days_of_stock"] = (raw_df["stock_on_hand"] / raw_df["consumption"].clip(lower=1)) * 30.0
    raw_df["availability_flag"] = (raw_df["stock_on_hand"] > 0).astype(int)
    return raw_df


def _build_alert_reason(row: pd.Series) -> str:
    reasons: List[str] = []
    if row["stockout_rate_overall"] > 0.25:
        reasons.append("stockout_rate_overall > 25%")
    if row["near_expiry_rate_overall"] > 0.25:
        reasons.append("near_expiry_rate_overall > 25%")
    if row["availability_rate_overall"] < 0.80:
        reasons.append("availability_rate_overall < 80%")
    return " | ".join(reasons) if reasons else "monitoring only"


def compute_kpis(
    raw_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    facility_product_kpis = (
        raw_df.groupby(["facility_id", "facility_name", "region", "product"], as_index=False)
        .agg(
            availability_rate=("availability_flag", "mean"),
            stockout_rate=("stockout_flag", "mean"),
            near_expiry_rate=("near_expiry_flag", "mean"),
            avg_days_of_stock=("days_of_stock", "mean"),
        )
        .sort_values(["facility_id", "product"])
    )

    facility_scores = (
        facility_product_kpis.groupby(["facility_id", "facility_name", "region"], as_index=False)
        .agg(
            availability_rate_overall=("availability_rate", "mean"),
            stockout_rate_overall=("stockout_rate", "mean"),
            near_expiry_rate_overall=("near_expiry_rate", "mean"),
            avg_days_of_stock_overall=("avg_days_of_stock", "mean"),
        )
        .sort_values("facility_id")
    )

    readiness_component = (
        0.50 * facility_scores["availability_rate_overall"]
        + 0.20 * (1.0 - facility_scores["stockout_rate_overall"])
        + 0.15 * (1.0 - facility_scores["near_expiry_rate_overall"])
        + 0.15
        * np.clip(facility_scores["avg_days_of_stock_overall"] / TARGET_DAYS, a_min=0.0, a_max=1.0)
    )
    facility_scores["readiness_score"] = (100.0 * readiness_component).clip(0.0, 100.0)
    facility_scores["risk_score"] = (
        0.50 * facility_scores["stockout_rate_overall"]
        + 0.30 * facility_scores["near_expiry_rate_overall"]
        + 0.20 * (1.0 - facility_scores["availability_rate_overall"])
    )
    facility_scores["high_risk"] = (
        (facility_scores["stockout_rate_overall"] > 0.25)
        | (facility_scores["near_expiry_rate_overall"] > 0.25)
        | (facility_scores["availability_rate_overall"] < 0.80)
    )
    facility_scores["alert_reason"] = facility_scores.apply(_build_alert_reason, axis=1)
    facility_scores = facility_scores.sort_values("risk_score", ascending=False).reset_index(drop=True)
    facility_scores["rank"] = np.arange(1, len(facility_scores) + 1)

    monthly_global = (
        raw_df.groupby("month", as_index=False)
        .agg(
            stockout_rate=("stockout_flag", "mean"),
            near_expiry_rate=("near_expiry_flag", "mean"),
            availability_rate=("availability_flag", "mean"),
        )
        .assign(product="All products", scope="global")
    )
    monthly_by_product = (
        raw_df.groupby(["month", "product"], as_index=False)
        .agg(
            stockout_rate=("stockout_flag", "mean"),
            near_expiry_rate=("near_expiry_flag", "mean"),
            availability_rate=("availability_flag", "mean"),
        )
        .assign(scope="product")
    )
    monthly_kpis = pd.concat([monthly_global, monthly_by_product], ignore_index=True)
    monthly_kpis["month_date"] = pd.to_datetime(monthly_kpis["month"] + "-01")
    monthly_kpis = monthly_kpis.sort_values(["month_date", "scope", "product"]).drop(columns="month_date")

    alerts = facility_scores.copy()
    return facility_product_kpis, facility_scores, alerts, monthly_kpis


def compute_what_if_scenarios(facilities: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    scenarios = [
        ("Baseline", 1.00, 1.00, SEED + 1),
        ("Scenario A: -10% consumption", 0.90, 1.00, SEED + 1),
        ("Scenario B: +10% deliveries", 1.00, 1.10, SEED + 1),
    ]

    rows: List[Dict[str, object]] = []
    for scenario_name, consumption_scale, deliveries_scale, seed in scenarios:
        simulated = simulate_data(
            facilities=facilities,
            months=months,
            seed=seed,
            consumption_scale=consumption_scale,
            deliveries_scale=deliveries_scale,
        )
        _, facility_scores, _, _ = compute_kpis(simulated)
        rows.append(
            {
                "scenario": scenario_name,
                "global_readiness_score": facility_scores["readiness_score"].mean(),
            }
        )
    return pd.DataFrame(rows)


def build_charts(
    raw_df: pd.DataFrame,
    facility_product_kpis: pd.DataFrame,
    facility_scores: pd.DataFrame,
    scenario_df: pd.DataFrame,
) -> Dict[str, object]:
    common_layout = {
        "template": "plotly_white",
        "font": {"family": "Source Sans Pro, Segoe UI, sans-serif", "size": 13, "color": "#17313a"},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#f8fbfc",
        "hoverlabel": {"font_size": 12},
        "autosize": True,
    }

    monthly_global = (
        raw_df.groupby("month", as_index=False)
        .agg(stockout_rate=("stockout_flag", "mean"))
        .assign(month_date=lambda d: pd.to_datetime(d["month"] + "-01"))
        .sort_values("month_date")
    )
    fig_line = px.line(
        monthly_global,
        x="month_date",
        y="stockout_rate",
        title="Global Monthly Stockout Rate",
        markers=True,
        labels={"month_date": "Month", "stockout_rate": "Stockout rate"},
    )
    fig_line.update_layout(
        **common_layout,
        margin={"l": 48, "r": 20, "t": 58, "b": 52},
        xaxis={"title": "Month", "tickformat": "%b\n%Y", "tickangle": 0, "automargin": True},
        yaxis={
            "title": "Stockout rate",
            "tickformat": ".0%",
            "rangemode": "tozero",
            "automargin": True,
        },
    )
    fig_line.update_traces(line={"width": 3})

    monthly_by_product = (
        raw_df.groupby(["month", "product"], as_index=False)
        .agg(stockout_rate=("stockout_flag", "mean"))
        .assign(month_date=lambda d: pd.to_datetime(d["month"] + "-01"))
        .sort_values(["month_date", "product"])
    )
    fig_stacked = px.bar(
        monthly_by_product,
        x="month_date",
        y="stockout_rate",
        color="product",
        barmode="stack",
        title="Monthly Stockout Rate by Product",
        labels={"month_date": "Month", "stockout_rate": "Stockout rate", "product": "Product"},
    )
    fig_stacked.update_layout(
        **common_layout,
        barmode="stack",
        xaxis={"title": "Month", "tickformat": "%b\n%Y", "tickangle": -25, "automargin": True},
        yaxis={"title": "Stockout rate", "tickformat": ".0%", "rangemode": "tozero", "automargin": True},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.28,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
        },
        margin={"l": 48, "r": 20, "t": 58, "b": 118},
    )

    top_facility_ids = facility_scores.sort_values("risk_score", ascending=False).head(30)["facility_id"]
    top_facility_scores = facility_scores.set_index("facility_id").loc[top_facility_ids]
    heatmap_source = facility_product_kpis[
        facility_product_kpis["facility_id"].isin(top_facility_ids)
    ].copy()
    heatmap_source["facility_order"] = heatmap_source["facility_id"].map(
        {facility_id: idx for idx, facility_id in enumerate(top_facility_ids.tolist())}
    )
    heatmap_source = heatmap_source.sort_values(["facility_order", "product"])
    facility_order = top_facility_scores["facility_name"].tolist()

    heatmap_matrix = (
        heatmap_source.pivot_table(
            index="facility_name", columns="product", values="stockout_rate", aggfunc="mean"
        )
        .reindex(index=facility_order, columns=PRODUCTS)
        .fillna(0.0)
    )

    fig_heatmap = px.imshow(
        heatmap_matrix,
        labels={"x": "Product", "y": "Facility", "color": "Stockout rate"},
        color_continuous_scale="Reds",
        aspect="auto",
        title="Facility x Product Stockout Heatmap (Top 30 at-risk facilities)",
    )
    heatmap_height = int(np.clip(280 + 22 * len(heatmap_matrix.index), a_min=500, a_max=980))
    fig_heatmap.update_layout(
        **common_layout,
        height=heatmap_height,
        margin={"l": 92, "r": 24, "t": 60, "b": 70},
        xaxis={"title": "Product", "tickangle": -20, "automargin": True},
        yaxis={"title": "Facility", "automargin": True},
        coloraxis_colorbar={"tickformat": ".0%", "len": 0.85},
    )

    fig_what_if = px.bar(
        scenario_df,
        x="scenario",
        y="global_readiness_score",
        text=scenario_df["global_readiness_score"].round(1),
        color="scenario",
        title="What-if Scenario: Global Readiness Score",
        labels={"scenario": "Scenario", "global_readiness_score": "Average readiness score"},
    )
    fig_what_if.update_layout(
        **common_layout,
        xaxis={"title": "Scenario", "tickangle": -18, "automargin": True},
        yaxis={"title": "Average readiness score", "range": [0, 100], "automargin": True},
        showlegend=False,
        bargap=0.35,
        margin={"l": 48, "r": 20, "t": 58, "b": 86},
    )
    fig_what_if.update_traces(textposition="outside", cliponaxis=False)

    return {
        "line": fig_line,
        "stacked": fig_stacked,
        "heatmap": fig_heatmap,
        "what_if": fig_what_if,
    }


def _format_top_alerts_table(alerts: pd.DataFrame) -> str:
    top_alerts = alerts.head(10).copy()
    for metric in [
        "availability_rate_overall",
        "stockout_rate_overall",
        "near_expiry_rate_overall",
    ]:
        top_alerts[metric] = (top_alerts[metric] * 100).round(1).astype(str) + "%"
    top_alerts["readiness_score"] = top_alerts["readiness_score"].round(1)
    top_alerts["risk_score"] = top_alerts["risk_score"].round(3)

    table_columns = [
        "rank",
        "facility_name",
        "readiness_score",
        "stockout_rate_overall",
        "near_expiry_rate_overall",
        "availability_rate_overall",
        "high_risk",
        "alert_reason",
    ]
    column_labels = {
        "rank": "Rank",
        "facility_name": "Facility",
        "readiness_score": "Readiness score",
        "stockout_rate_overall": "Stockout rate",
        "near_expiry_rate_overall": "Near-expiry rate",
        "availability_rate_overall": "Availability rate",
        "high_risk": "High risk",
        "alert_reason": "Alert reason",
    }
    return top_alerts[table_columns].rename(columns=column_labels).to_html(
        index=False,
        border=0,
        classes="alerts-table",
        justify="left",
    )


def build_dashboard_html(
    charts: Dict[str, object],
    alerts: pd.DataFrame,
    generated_at: str,
) -> str:
    plotly_config = {"responsive": True, "displaylogo": False, "displayModeBar": True}
    line_div = pio.to_html(
        charts["line"],
        include_plotlyjs=False,
        full_html=False,
        config=plotly_config,
    )
    stacked_div = pio.to_html(
        charts["stacked"],
        include_plotlyjs=False,
        full_html=False,
        config=plotly_config,
    )
    heatmap_div = pio.to_html(
        charts["heatmap"],
        include_plotlyjs=False,
        full_html=False,
        config=plotly_config,
    )
    what_if_div = pio.to_html(
        charts["what_if"],
        include_plotlyjs=False,
        full_html=False,
        config=plotly_config,
    )
    alerts_table = _format_top_alerts_table(alerts)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Diagnostics Readiness & Early Warning (LMIS-inspired)</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --text-main: #17313a;
      --text-muted: #4a616b;
      --card-bg: #ffffff;
      --card-border: #d9e7ec;
      --surface: #f8fbfc;
      --accent: #005a7a;
      --warn-bg: #fff4df;
      --warn-border: #c07700;
      --radius: 12px;
      --shadow: 0 2px 6px rgba(9, 35, 51, 0.08);
      --container-max: 1200px;
    }}
    * {{
      box-sizing: border-box;
    }}
    html {{
      -webkit-text-size-adjust: 100%;
      text-size-adjust: 100%;
      scroll-behavior: smooth;
    }}
    body {{
      font-family: "Source Sans Pro", "Segoe UI", sans-serif;
      margin: 0;
      background: linear-gradient(180deg, #f3f6f7 0%, #ffffff 35%);
      color: var(--text-main);
      line-height: 1.45;
      overflow-x: hidden;
    }}
    .container {{
      width: min(var(--container-max), calc(100% - 2rem));
      margin: 0 auto;
      padding: clamp(1rem, 1.8vw, 1.5rem) 0 clamp(1.4rem, 2.8vw, 2.3rem) 0;
    }}
    h1 {{
      margin: 0 0 0.45rem 0;
      color: #0e2b3a;
      line-height: 1.2;
      font-size: clamp(1.25rem, 2.35vw, 2rem);
    }}
    h2 {{
      margin: 0 0 0.75rem 0;
      color: #0e2b3a;
      line-height: 1.3;
      font-size: clamp(1rem, 1.65vw, 1.35rem);
    }}
    .disclaimer {{
      background: var(--warn-bg);
      border-left: 4px solid var(--warn-border);
      padding: clamp(0.65rem, 1.7vw, 0.9rem) clamp(0.75rem, 1.9vw, 1rem);
      margin: 0.9rem 0 1rem 0;
      border-radius: 8px;
      overflow-wrap: anywhere;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: clamp(0.75rem, 1.7vw, 1.1rem);
    }}
    .card {{
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: var(--radius);
      padding: clamp(0.8rem, 1.7vw, 1rem);
      box-shadow: var(--shadow);
      min-width: 0;
    }}
    .plot-wrap {{
      width: 100%;
      min-width: 0;
      overflow: hidden;
    }}
    .plot-wrap .plotly-graph-div {{
      width: 100% !important;
    }}
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      border: 1px solid #e3edf2;
      border-radius: 10px;
      background: #fff;
    }}
    .alerts-table {{
      width: 100%;
      min-width: 860px;
      border-collapse: separate;
      border-spacing: 0;
      font-size: clamp(0.8rem, 1.2vw, 0.92rem);
    }}
    .alerts-table th, .alerts-table td {{
      padding: 0.55rem 0.62rem;
      border-bottom: 1px solid #e5edf1;
      vertical-align: top;
      text-align: left;
    }}
    .alerts-table th {{
      background: #f4f8fa;
      position: sticky;
      top: 0;
      z-index: 1;
    }}
    .alerts-table td:nth-child(8) {{
      overflow-wrap: anywhere;
      word-break: break-word;
    }}
    .meta {{
      font-size: clamp(0.82rem, 1.15vw, 0.95rem);
      color: var(--text-muted);
      margin-top: 4px;
      margin-bottom: 12px;
    }}
    ul {{
      margin-top: 8px;
      padding-left: 20px;
      overflow-wrap: anywhere;
    }}
    code {{
      background: #f1f5f7;
      padding: 2px 5px;
      border-radius: 3px;
      white-space: normal;
      overflow-wrap: anywhere;
    }}
    .links a {{
      display: inline-block;
      margin-right: 12px;
      color: var(--accent);
      margin-bottom: 0.35rem;
    }}
    @media (max-width: 1024px) {{
      .container {{
        width: min(var(--container-max), calc(100% - 1.4rem));
      }}
      .card {{
        border-radius: 11px;
      }}
      .alerts-table {{
        min-width: 800px;
      }}
    }}
    @media (max-width: 768px) {{
      .container {{
        width: calc(100% - 1rem);
      }}
      .card {{
        padding: 0.75rem;
      }}
      .alerts-table {{
        min-width: 760px;
      }}
      .alerts-table th, .alerts-table td {{
        padding: 0.5rem 0.55rem;
      }}
    }}
    @media (max-width: 560px) {{
      .container {{
        width: calc(100% - 0.75rem);
      }}
      .disclaimer {{
        border-left-width: 3px;
      }}
      .alerts-table {{
        min-width: 700px;
      }}
      .links a {{
        display: block;
        margin-right: 0;
      }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Diagnostics Readiness & Early Warning (LMIS-inspired)</h1>
    <div class="meta">Generated at: {generated_at} UTC</div>

    <div class="disclaimer">
      <strong>Transparency note:</strong>
      This dashboard uses <strong>synthetic data</strong> generated for a portfolio demonstrator.
      It is inspired by LMIS and diagnostics-readiness concepts and does not represent any real facility.
    </div>

    <div class="grid">
      <div class="card"><div class="plot-wrap plot-line">{line_div}</div></div>
      <div class="card"><div class="plot-wrap plot-stacked">{stacked_div}</div></div>
      <div class="card"><div class="plot-wrap plot-heatmap">{heatmap_div}</div></div>
      <div class="card">
        <h2>Top Alerts (Top 10)</h2>
        <div class="table-wrap">{alerts_table}</div>
      </div>
      <div class="card"><div class="plot-wrap plot-what-if">{what_if_div}</div></div>
      <div class="card">
        <h2>KPI Definitions & Assumptions</h2>
        <ul>
          <li><code>availability_rate</code>: percentage of months with stock available (<code>stock_on_hand &gt; 0</code>).</li>
          <li><code>stockout_rate</code>: percentage of months with stockout (<code>stock_on_hand == 0</code>).</li>
          <li><code>near_expiry_rate</code>: percentage of months with <code>expiry_risk_days &lt; 90</code>.</li>
          <li><code>avg_days_of_stock</code>: average <code>(stock_on_hand / max(consumption,1)) * 30</code>.</li>
          <li>
            <code>readiness_score</code> (0-100):
            <code>100 * [0.50*availability + 0.20*(1-stockout) + 0.15*(1-near_expiry) + 0.15*clip(avg_days_of_stock/30,0,1)]</code>.
          </li>
          <li>
            <code>high_risk</code> if any of:
            <code>stockout_rate_overall &gt; 0.25</code>,
            <code>near_expiry_rate_overall &gt; 0.25</code>,
            <code>availability_rate_overall &lt; 0.80</code>.
          </li>
        </ul>
      </div>
      <div class="card">
        <h2>Limitations</h2>
        <ul>
          <li>Data are fully synthetic and generated from simplified assumptions.</li>
          <li>No patient-level outcomes or real procurement records are used.</li>
          <li>Scoring thresholds are demonstrative and should be calibrated with country/program context.</li>
          <li>The what-if scenarios are directional simulations, not causal forecasts.</li>
        </ul>
        <p class="links">
          <a href="assets/alerts.csv">alerts.csv</a>
          <a href="assets/facility_scores.csv">facility_scores.csv</a>
          <a href="assets/monthly_kpis.csv">monthly_kpis.csv</a>
        </p>
      </div>
    </div>
  </div>
  <script>
    (function () {{
      function resizePlotlyCharts() {{
        if (!window.Plotly) {{
          return;
        }}
        document.querySelectorAll(".plotly-graph-div").forEach(function (node) {{
          try {{
            window.Plotly.Plots.resize(node);
          }} catch (err) {{
            console.debug("Plot resize skipped", err);
          }}
        }});
      }}
      window.addEventListener("resize", resizePlotlyCharts, {{ passive: true }});
      window.addEventListener("orientationchange", function () {{
        setTimeout(resizePlotlyCharts, 140);
      }});
      document.addEventListener("visibilitychange", function () {{
        if (!document.hidden) {{
          setTimeout(resizePlotlyCharts, 80);
        }}
      }});
      setTimeout(resizePlotlyCharts, 100);
    }})();
  </script>
</body>
</html>
"""


def write_outputs(
    project_root: Path,
    raw_df: pd.DataFrame,
    facility_product_kpis: pd.DataFrame,
    facility_scores: pd.DataFrame,
    alerts: pd.DataFrame,
    monthly_kpis: pd.DataFrame,
    dashboard_html: str,
) -> Dict[str, Path]:
    paths = ensure_directories(project_root)
    docs_assets = paths["docs_assets"]
    data_outputs = paths["data_outputs"]

    raw_path = data_outputs / "synthetic_lmis_data.csv"
    facility_product_path = data_outputs / "facility_product_kpis.csv"
    facility_scores_path = data_outputs / "facility_scores.csv"
    monthly_kpis_path = data_outputs / "monthly_kpis.csv"
    alerts_path = data_outputs / "alerts.csv"

    docs_facility_scores_path = docs_assets / "facility_scores.csv"
    docs_monthly_kpis_path = docs_assets / "monthly_kpis.csv"
    docs_alerts_path = docs_assets / "alerts.csv"
    dashboard_path = project_root / "docs" / "index.html"

    raw_df.to_csv(raw_path, index=False)
    facility_product_kpis.to_csv(facility_product_path, index=False)
    facility_scores.to_csv(facility_scores_path, index=False)
    monthly_kpis.to_csv(monthly_kpis_path, index=False)
    alerts.to_csv(alerts_path, index=False)

    facility_scores.to_csv(docs_facility_scores_path, index=False)
    monthly_kpis.to_csv(docs_monthly_kpis_path, index=False)
    alerts.to_csv(docs_alerts_path, index=False)
    dashboard_path.write_text(dashboard_html, encoding="utf-8")

    return {
        "dashboard": dashboard_path,
        "docs_alerts": docs_alerts_path,
        "docs_facility_scores": docs_facility_scores_path,
        "docs_monthly_kpis": docs_monthly_kpis_path,
        "data_raw": raw_path,
        "data_facility_product": facility_product_path,
        "data_facility_scores": facility_scores_path,
        "data_monthly_kpis": monthly_kpis_path,
        "data_alerts": alerts_path,
    }


def run_pipeline(project_root: Path) -> Dict[str, Path]:
    facilities = build_facilities(seed=SEED)
    months = build_months(n_months=N_MONTHS)
    raw_df = simulate_data(
        facilities=facilities,
        months=months,
        seed=SEED + 1,
        consumption_scale=1.0,
        deliveries_scale=1.0,
    )

    facility_product_kpis, facility_scores, alerts, monthly_kpis = compute_kpis(raw_df)
    scenario_df = compute_what_if_scenarios(facilities=facilities, months=months)
    charts = build_charts(
        raw_df=raw_df,
        facility_product_kpis=facility_product_kpis,
        facility_scores=facility_scores,
        scenario_df=scenario_df,
    )
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    dashboard_html = build_dashboard_html(charts=charts, alerts=alerts, generated_at=generated_at)

    return write_outputs(
        project_root=project_root,
        raw_df=raw_df,
        facility_product_kpis=facility_product_kpis,
        facility_scores=facility_scores,
        alerts=alerts,
        monthly_kpis=monthly_kpis,
        dashboard_html=dashboard_html,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic diagnostics readiness outputs and static dashboard."
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root containing docs/, data/, scripts/ directories (default: current directory).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    outputs = run_pipeline(project_root=project_root)
    print("Build completed. Generated artifacts:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
