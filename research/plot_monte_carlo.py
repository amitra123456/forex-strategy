"""
Monte Carlo & Synthetic Stress Lab Visualization Generator (ANT_FOREX)
Generates high-resolution interactive Plotly dashboards:
- Win Rate Probability Distribution & KDE per pair
- 95% Confidence Interval Bands & Risk of Ruin Heatmap
- Worst-Case Drawdown Analysis
- Multi-Pair Comparative Institutional Report
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "cache"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_JSON = DATA_DIR / "monte_carlo_synthetic_results.json"


def generate_monte_carlo_dashboard(json_path: Path = RESULTS_JSON, output_html: Path = REPORT_DIR / "monte_carlo_stress_report.html"):
    if not json_path.exists():
        print(f"[ERROR] Results JSON missing: {json_path}")
        return

    with open(json_path, "r") as f:
        data = json.load(f)

    symbols = list(data.keys())
    if not symbols:
        print("[ERROR] No pair data found in JSON.")
        return

    print(f"Generating Interactive Dashboard for {len(symbols)} pairs: {symbols}")

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            "Median Win Rate (%) & 95% Confidence Interval",
            "Median Profit Factor & 95% CI",
            "Worst-Case Max Drawdown (%) across Alternative Realities",
            "Risk of Ruin (% Paths with Drawdown > 5% & > 10%)",
            "Expected Annual Net Pips (Median & 95% CI)",
            "Institutional Model Robustness Rating"
        ),
        vertical_spacing=0.12,
        horizontal_spacing=0.10
    )

    # 1. Win Rate CI Chart
    wr_medians = [data[s]["win_rate"]["median"] for s in symbols]
    wr_lows = [data[s]["win_rate"]["ci_95_low"] for s in symbols]
    wr_highs = [data[s]["win_rate"]["ci_95_high"] for s in symbols]
    err_low = [m - l for m, l in zip(wr_medians, wr_lows)]
    err_high = [h - m for m, h in zip(wr_medians, wr_highs)]

    fig.add_trace(
        go.Bar(
            x=symbols,
            y=wr_medians,
            error_y=dict(type='data', symmetric=False, array=err_high, arrayminus=err_low, color='#00E5FF'),
            marker=dict(color='#00ADB5', line=dict(color='#00E5FF', width=1.5)),
            name="Win Rate (%)",
            text=[f"{m:.1f}%" for m in wr_medians],
            textposition="auto"
        ),
        row=1, col=1
    )

    # 2. Profit Factor CI Chart
    pf_medians = [data[s]["profit_factor"]["median"] for s in symbols]
    pf_lows = [data[s]["profit_factor"]["ci_95_low"] for s in symbols]
    pf_highs = [data[s]["profit_factor"]["ci_95_high"] for s in symbols]
    pf_err_l = [m - l for m, l in zip(pf_medians, pf_lows)]
    pf_err_h = [h - m for m, h in zip(pf_medians, pf_highs)]

    fig.add_trace(
        go.Bar(
            x=symbols,
            y=pf_medians,
            error_y=dict(type='data', symmetric=False, array=pf_err_h, arrayminus=pf_err_l, color='#FFD700'),
            marker=dict(color='#D4AF37', line=dict(color='#FFD700', width=1.5)),
            name="Profit Factor",
            text=[f"{m:.2f}" for m in pf_medians],
            textposition="auto"
        ),
        row=1, col=2
    )

    # 3. Worst-Case Max Drawdown
    wc_dd = [data[s]["drawdown"]["worst_case_max_dd"] for s in symbols]
    p95_dd = [data[s]["drawdown"]["p95_dd"] for s in symbols]

    fig.add_trace(
        go.Bar(
            x=symbols,
            y=wc_dd,
            marker=dict(color='#FF5252', line=dict(color='#FF1744', width=1.5)),
            name="Worst-Case DD (%)",
            text=[f"-{d:.2f}%" for d in wc_dd],
            textposition="auto"
        ),
        row=2, col=1
    )

    # 4. Risk of Ruin (DD > 5% & DD > 10%)
    ruin_5 = [data[s]["risk_of_ruin"]["exceed_5pct"] for s in symbols]
    ruin_10 = [data[s]["risk_of_ruin"]["exceed_10pct"] for s in symbols]

    fig.add_trace(
        go.Bar(
            x=symbols,
            y=ruin_5,
            marker=dict(color='#FFA726'),
            name="DD > 5%",
            text=[f"{r:.1f}%" for r in ruin_5],
            textposition="auto"
        ),
        row=2, col=2
    )
    fig.add_trace(
        go.Bar(
            x=symbols,
            y=ruin_10,
            marker=dict(color='#E53935'),
            name="DD > 10%",
            text=[f"{r:.1f}%" for r in ruin_10],
            textposition="auto"
        ),
        row=2, col=2
    )

    # 5. Expected Annual Net Pips
    pips_med = [data[s]["annual_pips"]["median"] for s in symbols]
    pips_l = [data[s]["annual_pips"]["ci_95_low"] for s in symbols]
    pips_h = [data[s]["annual_pips"]["ci_95_high"] for s in symbols]
    pips_err_l = [m - l for m, l in zip(pips_med, pips_l)]
    pips_err_h = [h - m for m, h in zip(pips_med, pips_h)]

    fig.add_trace(
        go.Bar(
            x=symbols,
            y=pips_med,
            error_y=dict(type='data', symmetric=False, array=pips_err_h, arrayminus=pips_err_l, color='#69F0AE'),
            marker=dict(color='#00C853', line=dict(color='#69F0AE', width=1.5)),
            name="Annual Net Pips",
            text=[f"{p:+,.0f}" for p in pips_med],
            textposition="auto"
        ),
        row=3, col=1
    )

    # 6. Robustness Score (Composite Index: WR_median * log(PF) / max(Worst_DD, 0.5))
    scores = []
    for s in symbols:
        wr = data[s]["win_rate"]["median"]
        pf = data[s]["profit_factor"]["median"]
        dd = max(data[s]["drawdown"]["worst_case_max_dd"], 0.2)
        score = (wr * np.log(max(pf, 1.1))) / (dd + 0.1) * 10.0
        scores.append(round(score, 1))

    fig.add_trace(
        go.Bar(
            x=symbols,
            y=scores,
            marker=dict(
                color=scores,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Score", x=1.02)
            ),
            name="Robustness Index",
            text=[f"{s:.1f}" for s in scores],
            textposition="auto"
        ),
        row=3, col=2
    )

    fig.update_layout(
        title=dict(
            text=f"<b>ANT_FOREX Synthetic Market Stress Lab (Monte Carlo Validation Across Alternative Realities)</b>",
            font=dict(size=20, color="#FFFFFF")
        ),
        template="plotly_dark",
        paper_bgcolor="#0A0E17",
        plot_bgcolor="#111827",
        height=1100,
        showlegend=False,
        font=dict(family="Inter, sans-serif", color="#E0E6ED")
    )

    fig.write_html(str(output_html), include_plotlyjs="cdn")
    print(f"[SUCCESS] Dashboard exported to: {output_html}")


if __name__ == "__main__":
    generate_monte_carlo_dashboard()
