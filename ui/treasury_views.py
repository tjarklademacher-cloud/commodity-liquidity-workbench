"""Views for the daily treasury engine: Treasury, Credit and Case study 2022 tabs, the Overview projection
panel and the stochastic hedge frontier panel. All calculations live in `core/`; this module only gathers
widget state (keys prefixed `tr_`, `cr_`, `cs_`), calls cached engines and renders results."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from core.advanced_schemas import MarginSettings
from core.case_study_2022 import CASE_VARIANTS, COMPANY_NOTE, DATA_NOTE, LOT_MWH
from core.credit_risk import counterparty_exposure_table
from core.liquidity_metrics import deterministic_summary
from core.schemas import FacilityTerms, InventoryPosition, MarketQuote, ReceivableItem
from core.treasury_analytics import HAIRCUT_VARIANTS, TimingGapRemedies, TreasurySettings, build_book
from core.treasury_engine import ledger_frame
from ui.cache import (
    cached_book_scenario,
    cached_case_study,
    cached_credit_stress,
    cached_haircut_sensitivity,
    cached_mo_frontier,
    cached_timing_remedies,
    cached_treasury_mc,
    cached_ttf_2022,
    cached_validation,
)
from ui.charts import build_liquidity_fan_chart
from ui.components import Col, provenance_note, render_kpi_row, section_head, show_table, step_head
from ui.motion import case_frames, case_player
from ui.theme import (
    money_unit,
    fmt_millions,
    fmt_number,
    fmt_pct,
    fmt_signed_millions,
    localize_figure,
    plotly_config,
    plural,
    polish_figure,
)
from ui.treasury_charts import (
    build_case_liquidity_chart,
    build_case_price_chart,
    build_cash_flow_waterfall,
    build_distribution_chart,
    build_exposure_chart,
    build_pareto_frontier_chart,
    build_sensitivity_bars,
    build_survival_chart,
    build_treasury_path_chart,
)

METHOD_LABELS = {"gaussian": "Gaussian (baseline)", "student_t": "Student t (fat tails)",
                 "bootstrap": "Block bootstrap (historical)", "ewma": "EWMA volatility", "garch": "GARCH(1,1)"}
MARGIN_LABELS = {"fixed_per_contract": "Fixed per contract", "pct_notional": "Share of notional",
                 "vol_scaled": "Volatility-scaled proxy"}
CORR_LABELS = {"unconditional": "Unconditional", "rolling": "Rolling 60 days", "ewma": "EWMA"}
WINDOWS = {"60 days": 60, "125 days": 125, "250 days": 250, "Maximum": None}

TREASURY_DEFAULTS: dict[str, Any] = {
    "tr_horizon": 30, "tr_paths": 500, "tr_method": "gaussian", "tr_nu": 5.0, "tr_block": 5, "tr_lambda": 0.94,
    "tr_corr": "unconditional", "tr_window": "250 days", "tr_seed": 31, "tr_conf": 0.95, "tr_credit": "scheduled",
    "tr_wrongway": 0.0, "tr_dynamic": True, "tr_lender_pts": 0.0, "tr_margin_mode": "fixed_per_contract",
    "tr_vol_mult": 1.0, "tr_min_cash_m": 0.0, "tr_rev_rate": 0.0, "tr_delay": 1, "tr_redet": 1,
    "tr_turnover": 0.0, "tr_basis_vol": 0.0, "tr_extra_line_m": 0.0, "tr_emergency_m": 0.0,
    "tr_validate": False, "cr_lgd": 0.6, "cr_insurance": 0.0, "hf_max_breach": 1.0,
    "cs_alt_line_m": 150.0, "cs_cash_m": 25.0, "cs_hedge": 1.0, "cs_loaded": False,
}


def init_treasury_state() -> None:
    for k, v in TREASURY_DEFAULTS.items():
        st.session_state.setdefault(k, v)


def reset_treasury_state() -> None:
    for k, v in TREASURY_DEFAULTS.items():
        st.session_state[k] = v


def _ss() -> Mapping[str, Any]:
    return st.session_state


def treasury_settings() -> TreasurySettings:
    ss = _ss()
    return TreasurySettings.model_validate({
        "horizon_days": int(ss["tr_horizon"]), "ramp_days": min(5, int(ss["tr_horizon"])),
        "min_operating_cash": float(ss["tr_min_cash_m"]) * 1e6, "revolver_rate": float(ss["tr_rev_rate"]) / 100,
        "drawdown_delay_days": int(ss["tr_delay"]), "redetermination_days": int(ss["tr_redet"]),
        "dynamic_haircuts": bool(ss["tr_dynamic"]), "lender_stress_pts": float(ss["tr_lender_pts"]) / 100,
        "margin_mode": ss["tr_margin_mode"], "vol_multiplier": float(ss["tr_vol_mult"]),
        "turnover_pct": float(ss["tr_turnover"]) / 100, "basis_vol": float(ss["tr_basis_vol"]) / 100,
        "extra_line_limit": float(ss["tr_extra_line_m"]) * 1e6, "emergency_limit": float(ss["tr_emergency_m"]) * 1e6,
        "lgd": float(ss["cr_lgd"]), "insurance_coverage": float(ss["cr_insurance"]),
        "ewma_lambda": float(ss["tr_lambda"]), "start_date": ss.get("_engine_start", "2026-11-20"),
    })


def model_key() -> tuple:
    ss = _ss()
    return (ss["tr_method"], WINDOWS[ss["tr_window"]], float(ss["tr_nu"]), int(ss["tr_block"]), float(ss["tr_lambda"]),
            ss["tr_corr"])


def render_treasury_settings() -> None:
    """Simulation settings, grouped by model layer. Widgets carry state by key only."""
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.caption("Horizon and paths")
        st.segmented_control("Horizon (business days)", [1, 5, 10, 30, 60, 90], key="tr_horizon")
        st.selectbox("Monte Carlo paths", [250, 500, 1000, 2000], key="tr_paths")
        st.number_input("Random seed", min_value=0, max_value=10_000, step=1, key="tr_seed")
        st.selectbox("Confidence level", [0.95, 0.99], key="tr_conf", format_func=lambda v: f"{v:.0%}")
    with c2:
        st.caption("Return model")
        st.selectbox("Distribution and volatility", list(METHOD_LABELS), key="tr_method",
                     format_func=METHOD_LABELS.get)
        st.selectbox("Calibration window", list(WINDOWS), key="tr_window")
        st.selectbox("Correlation", list(CORR_LABELS), key="tr_corr", format_func=CORR_LABELS.get)
        st.number_input("Student t degrees of freedom (> 2)", min_value=2.1, max_value=50.0, step=0.5, key="tr_nu")
        st.number_input("Bootstrap block length (days)", min_value=1, max_value=20, step=1, key="tr_block")
        st.selectbox("EWMA decay (lambda)", [0.90, 0.94, 0.97, 0.99], key="tr_lambda")
    with c3:
        st.caption("Collateral and margin")
        st.toggle("Dynamic haircuts (path volatility)", key="tr_dynamic")
        st.slider("Lender tightening (haircut points)", 0.0, 20.0, step=1.0, key="tr_lender_pts")
        st.selectbox("Initial margin model", list(MARGIN_LABELS), key="tr_margin_mode", format_func=MARGIN_LABELS.get)
        st.slider("Volatility shock multiplier", 1.0, 3.0, step=0.1, key="tr_vol_mult")
        st.selectbox("Borrowing base redetermination (days)", [1, 5, 20], key="tr_redet")
        st.slider("Synthetic basis volatility (% a year)", 0.0, 30.0, step=1.0, key="tr_basis_vol")
    with c4:
        st.caption("Treasury and funding")
        st.number_input("Minimum operating cash (USD M)", min_value=0.0, max_value=100.0, step=0.5, key="tr_min_cash_m")
        st.number_input("Revolver interest rate (% a year)", min_value=0.0, max_value=25.0, step=0.25, key="tr_rev_rate")
        st.number_input("Revolver drawdown delay (business days)", min_value=0, max_value=5, step=1, key="tr_delay")
        st.number_input("Additional committed line (USD M)", min_value=0.0, max_value=500.0, step=5.0,
                        key="tr_extra_line_m")
        st.number_input("Emergency funding available (USD M)", min_value=0.0, max_value=500.0, step=5.0,
                        key="tr_emergency_m")
        st.slider("Physical turnover per cycle (% of stock, every 5 days)", 0.0, 20.0, step=1.0, key="tr_turnover")
        st.radio("Credit outcomes", ["scheduled", "simulated"], key="tr_credit", horizontal=True,
                 format_func={"scheduled": "Scheduled", "simulated": "Simulated defaults"}.get)
        st.slider("Wrong-way loading (simulated credit)", 0.0, 0.9, step=0.1, key="tr_wrongway")


def _ledger_table(f: pd.DataFrame) -> None:
    cols = ["date", "cash", "available_liquidity", "shortfall", "vm_net", "im_call", "im_released", "im_posted",
            "collections", "supplier_payments", "interest", "reported_borrowing_base", "permitted",
            "revolver_drawn", "revolver_received", "revolver_repaid", "mandatory_repayment", "deficiency",
            "avg_haircut", "economic_pnl", "networth"]
    table = [Col("date", "Date"), *(Col(c, c.replace("_", " ").capitalize(), "money") for c in cols[1:]
                                    if c != "avg_haircut"), Col("avg_haircut", "Average haircut", "share")]
    show_table(f, table[:7], details=table[7:], key="tr_ledger", height=320)


def _breach_text(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(first_breach=[("Never" if d == "none" else d) for d in df["first_breach"]])


_STAT_HEADERS = {"mse": "MSE", "qlike": "QLIKE", "hist_vol": "Historical volatility", "sim_vol": "Simulated volatility",
                 "hist_skew": "Historical skew", "sim_skew": "Simulated skew",
                 "hist_exkurt": "Historical excess kurtosis", "sim_exkurt": "Simulated excess kurtosis"}


def _plain_table(df: pd.DataFrame) -> None:
    """A statistics table: readable headers, three decimals."""
    show_table(df, [Col(c, _STAT_HEADERS.get(c, str(c).replace("_", " ").capitalize()),
                        "n3" if pd.api.types.is_numeric_dtype(df[c]) else "") for c in df.columns])


def _scenario_run(inputs, margin: MarginSettings, ts: TreasurySettings, shocks: Mapping[str, float]):
    return cached_book_scenario(inputs, margin.model_dump_json(), ts.model_dump_json(), json.dumps(dict(shocks)))


def render_treasury_tab(inputs: tuple[str, str, str, str], positions: Sequence[InventoryPosition],
                        receivables: Sequence[ReceivableItem], snapshot: Mapping[str, MarketQuote],
                        terms: FacilityTerms, margin: MarginSettings, prices_df: pd.DataFrame,
                        shocks: Mapping[str, float], scenario_label: str, synthetic_feed: bool) -> None:
    ss = _ss()
    with st.container(key="quiet_treasury").expander("Simulation settings"):
        render_treasury_settings()
        provenance_note("Defaults are illustrative and leave every existing figure unchanged: zero rates, no "
                        "minimum cash, no physical turnover, scheduled collections. Every parameter above is an "
                        "assumption; none is taken from a real facility agreement or exchange notice.")
    ts = treasury_settings()
    run = _scenario_run(inputs, margin, ts, shocks)
    f = ledger_frame(run)
    d = deterministic_summary(run)

    section_head("Daily projection of the active scenario",
                 f"{scenario_label}: futures move linearly over {ts.ramp_days} business days, then hold. Each day "
                 f"starts from the previous day's closing state. Horizon {ts.horizon_days} business days.")
    render_kpi_row([
        {"label": "Minimum available liquidity", "value": fmt_signed_millions(d["min_liquidity"]),
         "context": f"On business day {d['min_liquidity_day']}", "status": "breach" if d["min_liquidity"] < 0 else None,
         "status_text": "Below zero"},
        {"label": "Peak unfunded requirement", "value": fmt_millions(d["peak_funding"]),
         "context": (f"First on business day {d['first_breach_day']}; unfunded on {plural(d['breach_days'], 'day')}"
                     if d["first_breach_day"] else "Every day is funded"),
         "status": "breach" if d["peak_funding"] > 0 else None, "status_text": "Unfunded"},
        {"label": "Available liquidity today", "value": fmt_millions(run.ledger["available_liquidity"][0, 0]),
         "context": f"Undrawn revolver {fmt_millions(run.ledger['revolver_undrawn'][0, 0])}; drawn "
                    f"{fmt_millions(run.ledger['revolver_drawn'][0, 0])}"},
        {"label": "Economic P&L over horizon", "value": fmt_signed_millions(d["economic_pnl"]),
         "context": "Inventory + futures + trade margin − costs − credit losses"},
        {"label": "Peak cumulative VM paid", "value": fmt_millions(d["peak_cum_vm_paid"]),
         "context": f"Peak initial margin posted {fmt_millions(d['peak_im'])}"},
        {"label": "Peak revolver utilization", "value": fmt_pct(d["peak_utilization"], 1),
         "context": "Drawn / permitted"},
        {"label": "Restricted margin collateral", "value": fmt_millions(run.ledger["restricted_cash"][0, 0]),
         "context": "Posted initial margin; it cannot pay obligations"},
    ])
    with st.container(key="panel_tr_path", height="stretch"):
        section_head("Liquidity trajectory and borrowing base", "Red bars are unfunded days. Top: cash and available "
                     "liquidity (cash + funding in transit + undrawn committed availability). Bottom: reported base, "
                     "permitted utilization and drawn balance.")
        st.plotly_chart(localize_figure(build_treasury_path_chart(f, ts.min_operating_cash)), width="stretch",
                        theme=None, config=plotly_config(), key="chart_tr_path")
    col_w, col_s = st.columns([1, 1], gap="medium")
    with col_w:
        with st.container(key="panel_tr_waterfall", height="stretch"):
            section_head("Cash flow decomposition over the horizon",
                         "Operating, margin and financing flows from opening to closing unrestricted cash.")
            st.plotly_chart(localize_figure(build_cash_flow_waterfall(f)), width="stretch", height="stretch", theme=None,
                            config=plotly_config(), key="chart_tr_waterfall")
    with col_s:
        with st.container(key="panel_tr_haircut", height="stretch"):
            section_head("Haircut sensitivity", "Minimum available liquidity; grey bars equal the static case. "
                         "Alternative collateral assumptions (illustrative lender behaviour) on the same market path.")
            hs = cached_haircut_sensitivity(inputs, margin.model_dump_json(), ts.model_dump_json(), json.dumps(dict(shocks)))
            st.plotly_chart(localize_figure(build_sensitivity_bars(hs)), width="stretch", height="stretch", theme=None,
                            config=plotly_config(), key="chart_tr_haircut")
    with st.expander("Haircut sensitivity table and assumptions"):
        show_table(_breach_text(hs), [
            Col("assumption", "Collateral assumption"), Col("min_liquidity", "Minimum liquidity", "money"),
            Col("change_vs_static", "Change vs. static", "signed"), Col("peak_funding", "Peak funding need", "money"),
            Col("first_breach", "First day short"), Col("breach_days", "Days short", "int")],
            details=[Col("peak_avg_haircut", "Peak average haircut", "share")], key="tr_haircuts")
        provenance_note("Static: haircut frozen at today's volatility. Dynamic: haircut = base + slope × (path EWMA "
                        "volatility − reference), clipped to each commodity's floor and cap. Tightening adds haircut "
                        "points over the ramp. Contractual limit caps the increase per redetermination. When the "
                        "borrowing base already exceeds the commitment, haircut changes do not move availability. "
                        + "; ".join(HAIRCUT_VARIANTS))
    with st.expander("Daily ledger (auditable, exportable)"):
        _ledger_table(f)
        st.download_button("Download full ledger (CSV, USD)", f.to_csv(index=False).encode(), "treasury_ledger.csv",
                           "text/csv", key="dl_tr_ledger")
        provenance_note(f"Cash reconciliation residual {run.reconciliation_residual:.2e} USD; net-worth identity "
                        f"residual {run.networth_residual:.2e} USD (tolerance 1e-4). " + " ".join(run.notes))

    # ---------------------------------------------------------------- Monte Carlo
    mc = cached_treasury_mc(inputs, margin.model_dump_json(), ts.model_dump_json(), prices_df, model_key(),
                            int(ss["tr_paths"]), int(ss["tr_seed"]), float(ss["tr_conf"]), ss["tr_credit"],
                            float(ss["tr_wrongway"]))
    m = mc.metrics
    section_head("Path-dependent Monte Carlo through the daily engine",
                 f"{mc.n_paths:,} simulated paths, {METHOD_LABELS[mc.method]}, {ss['tr_window']} calibration, "
                 f"seed {mc.seed}, horizon {mc.horizon_days} business days, credit outcomes {mc.credit_mode}.")
    lo, hi = m.prob_out_of_liquidity_interval
    render_kpi_row([
        {"label": f"Out of liquidity within {mc.horizon_days} business days, from today's prices",
         "value": fmt_pct(m.prob_out_of_liquidity, 1),
         "context": f"Paths where cash plus undrawn credit falls below zero; 95% sampling interval {fmt_pct(lo, 1)} "
                    f"to {fmt_pct(hi, 1)}"},
        {"label": f"Liquidity-at-Risk {m.confidence:.0%}", "value": fmt_millions(m.lar),
         "context": f"Deterioration from {fmt_millions(m.baseline_liquidity)}; interval "
                    f"{fmt_millions(m.lar_interval[0])} to {fmt_millions(m.lar_interval[1])}"},
        {"label": "Expected liquidity shortfall", "value": fmt_millions(m.els),
         "context": "Mean fall in liquidity on the paths beyond that level"},
        {"label": "Funding need p95 / p99", "value": f"{fmt_millions(m.funding_p95)} / {fmt_millions(m.funding_p99)}",
         "context": f"Expected unfunded {fmt_millions(m.expected_unfunded)}"},
        {"label": "Median minimum liquidity", "value": fmt_signed_millions(m.min_liquidity_median),
         "context": f"5th percentile {fmt_signed_millions(m.min_liquidity_p05)}"},
    ])
    render_timing_gap(cached_timing_remedies(
        inputs, margin.model_dump_json(), ts.model_dump_json(), prices_df, model_key(), int(ss["tr_paths"]),
        int(ss["tr_seed"]), float(ss["tr_conf"]), ss["tr_credit"], float(ss["tr_wrongway"])), mc)
    days = list(range(mc.horizon_days + 1))
    col_f, col_s2 = st.columns([2.1, 1], gap="medium")
    with col_f:
        with st.container(key="panel_tr_fan", height="stretch"):
            section_head("Available liquidity by day", "Percentiles across paths; each path carries its own state.")
            st.plotly_chart(localize_figure(build_liquidity_fan_chart(days, mc.liquidity_fan,
                                                                      "Available liquidity (USD M)")),
                            width="stretch", height="stretch", theme=None, config=plotly_config(), key="chart_tr_fan")
    with col_s2:
        with st.container(key="panel_tr_surv", height="stretch"):
            section_head("Liquidity survival", "Share of paths that still have liquidity by each day. Dotted: paths "
                         "whose cash never fell below the minimum.")
            st.plotly_chart(polish_figure(build_survival_chart(
                m.liquidity_survival_curve, m.survival_curve)), width="stretch", height="stretch", theme=None, config=plotly_config(),
                            key="chart_tr_surv")
    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        with st.container(key="panel_tr_fund", height="stretch"):
            section_head("Peak funding requirement distribution", "Largest unfunded shortfall on each path.")
            st.plotly_chart(localize_figure(build_distribution_chart(mc.funding_samples, m.funding_p95,
                                                                     "Peak unfunded requirement (USD M)", "p95")),
                            width="stretch", height="stretch", theme=None, config=plotly_config(), key="chart_tr_fund")
    with col_b:
        with st.container(key="panel_tr_det", height="stretch"):
            section_head("Liquidity deterioration distribution",
                         "Baseline available liquidity minus the path minimum; LaR is the marked quantile.")
            st.plotly_chart(localize_figure(build_distribution_chart(mc.deterioration_samples, m.lar,
                                                                     "Deterioration (USD M)", "LaR")),
                            width="stretch", height="stretch", theme=None, config=plotly_config(), key="chart_tr_det")
    if m.tail_decomposition:
        show_table(pd.DataFrame([(k.capitalize(), v) for k, v in m.tail_decomposition.items()],
                                columns=["driver", "change"]), [
            Col("driver", "Driver (worst paths, at their lowest point)"), Col("change", "Change", "signed")])
    notes = ("Probabilities come from the calibrated stochastic model and carry sampling error; they are model "
             "estimates, not frequencies of real events. " + " ".join(mc.notes))
    if synthetic_feed:
        notes += " The bundled feed is synthetic with near-zero correlations."
    provenance_note(notes)
    export = {"method": mc.method, "seed": mc.seed, "n_paths": mc.n_paths, "horizon_days": mc.horizon_days,
              "credit_mode": mc.credit_mode, "model_key": list(model_key()), "settings": json.loads(ts.model_dump_json()),
              "metrics": json.loads(m.model_dump_json()), "currency": "USD"}
    st.download_button("Download Monte Carlo summary (JSON)", json.dumps(export, indent=2).encode(),
                       "treasury_monte_carlo.json", "application/json", key="dl_tr_mc")

    with st.expander("Model validation (out-of-sample backtest, volatility forecasts, moments)"):
        st.checkbox("Run validation (takes a few seconds; GARCH longer)", key="tr_validate")
        if ss["tr_validate"]:
            render_validation(prices_df, inputs, synthetic_feed)


def render_validation(prices_df: pd.DataFrame, inputs: tuple[str, str, str, str], synthetic_feed: bool) -> None:
    ss = _ss()
    window = WINDOWS[ss["tr_window"]] or 250
    window = min(window, max(60, len(prices_df) - 40))
    with st.spinner("Running rolling out-of-sample validation"):
        v = cached_validation(prices_df, inputs[0], inputs[3], ss["tr_method"], int(window), float(ss["tr_conf"]))
    bt = v["backtest"]
    render_kpi_row([
        {"label": "Forecasts", "value": f"{bt.n_forecasts:,}", "context": f"Rolling {bt.window}-day calibration"},
        {"label": "Exceptions", "value": f"{bt.exceptions} (expected {bt.expected:.1f})",
         "context": f"One-day hedge P&L loss beyond the {bt.level:.0%} quantile"},
        {"label": "Kupiec p-value", "value": f"{bt.kupiec_p:.3f}", "context": "H0: correct exception rate"},
        {"label": "Independence p-value", "value": f"{bt.independence_p:.3f}", "context": "H0: no clustering"},
    ])
    provenance_note(bt.note + (" The feed is synthetic, so this checks internal consistency only."
                               if synthetic_feed else ""))
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        section_head("Volatility forecast accuracy", "One-day-ahead variance vs squared return; lower is better.")
        _plain_table(v["vol_eval"])
    with c2:
        section_head("Simulated vs historical one-day moments",
                     f"Largest correlation gap {v['corr_gap']:.3f}. Excess kurtosis above zero means fat tails.")
        _plain_table(v["moments"])
    provenance_note("A more complex model is not automatically better: compare exception counts, QLIKE and tail "
                    "moments, and treat small samples (under five expected exceptions) as inconclusive.")


def render_timing_gap(rem: TimingGapRemedies, mc) -> None:
    """The operational finding: cash arrives late although credit is available, with tested remedies."""
    if rem.base <= 0:
        return
    m, n = mc.metrics, mc.n_paths
    with st.container(key="panel_tr_timing"):
        section_head("Cash timing gap", f"Cash is below {fmt_millions(m.breach_threshold)} on at least one day while "
                     "credit is still available. This is an operational finding, not a lack of liquidity.")
        cards = [{"label": f"Cash timing gap within {mc.horizon_days} business days, from today's prices",
                  "value": fmt_pct(rem.base, 1), "context": f"Share of {n:,} paths; 95% of paths have a gap of at most "
                                                            f"{fmt_millions(m.timing_gap_p95)}"}]
        if rem.day_earlier is not None:
            cards.append({"label": "If revolver draws arrive a day earlier", "value": fmt_pct(rem.day_earlier, 1),
                          "context": f"Notice of {rem.delay_days - 1} instead of {rem.delay_days} business "
                                     f"{'day' if rem.delay_days == 1 else 'days'}"})
        if rem.cushion_usd is not None:
            cards.append({"label": f"If {fmt_millions(rem.cushion_usd)} more is held as cash",
                          "value": fmt_pct(rem.cushion_result, 1),
                          "context": f"Smallest whole million drawn in advance that brings the share to "
                                     f"{rem.target:.0%} or less; total liquidity is unchanged"})
        render_kpi_row(cards)
        if mc.metrics.prob_timing_gap > 0 and treasury_settings().sweep_surplus:
            provenance_note("Why it happens: surplus cash is swept to the revolver each day, and a later margin call "
                            "has to draw it back. The draw settles after the notice period, so cash is short in between.")


def day_by_day_reason(ts: TreasurySettings) -> str:
    """One sentence on why the daily figures differ from the static headline."""
    delay = ts.drawdown_delay_days
    draw = ("lets revolver draws arrive the same day" if delay == 0 else
            f"lets revolver draws arrive {delay} business {'day' if delay == 1 else 'days'} after the request")
    return (f"The headline settles everything at once; this engine spreads the move over {ts.ramp_days} business days, "
            f"{draw} and posts initial margin on whole contracts, so its figures differ.")


def render_overview_projection(positions, receivables, snapshot, terms, margin, prices_df, inputs, shocks) -> None:
    ss = _ss()
    ts = treasury_settings()
    run = _scenario_run(inputs, margin, ts, shocks)
    d = deterministic_summary(run)
    mc = cached_treasury_mc(inputs, margin.model_dump_json(), ts.model_dump_json(), prices_df, model_key(),
                            int(ss["tr_paths"]), int(ss["tr_seed"]), float(ss["tr_conf"]), ss["tr_credit"],
                            float(ss["tr_wrongway"]))
    with st.container(key="overview_treasury"):
        step_head(None, "And day by day?", day_by_day_reason(ts))
        render_kpi_row([
            {"label": "Lowest liquidity in this scenario", "value": fmt_signed_millions(d["min_liquidity"]),
             "context": f"On business day {d['min_liquidity_day']}: cash, funds in transit and undrawn revolver",
             "status": "breach" if d["min_liquidity"] < 0 else None, "status_text": "Below zero"},
            {"label": "Largest unfunded day in this scenario", "value": fmt_millions(d["peak_funding"]),
             "context": f"First unfunded day: business day {d['first_breach_day']}" if d["first_breach_day"]
                        else f"Every day is funded over {ts.horizon_days} business days"},
            {"label": f"Out of liquidity within {mc.horizon_days} business days, from today's prices",
             "value": fmt_pct(mc.metrics.prob_out_of_liquidity, 1),
             "context": f"Share of {mc.n_paths:,} simulated paths where cash plus undrawn credit falls below zero"},
        ])


def render_credit_tab(inputs, positions, receivables, snapshot, terms, margin, prices_df, shocks) -> None:
    ss = _ss()
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.slider("Loss given default (uninsured part)", 0.0, 1.0, step=0.05, key="cr_lgd")
    with c2:
        st.slider("Credit insurance coverage (all buyers)", 0.0, 0.95, step=0.05, key="cr_insurance")
    ts = treasury_settings()
    book = build_book(positions, receivables, terms, margin, ts, snapshot)
    exp = {c.id: inv.amount for c, inv in zip(book.counterparties, book.invoices)}
    overdue = {c.id: inv.amount if inv.days_past_due > 0 else 0.0 for c, inv in zip(book.counterparties, book.invoices)}
    table = counterparty_exposure_table(book.counterparties[:len(book.invoices)], exp, overdue, 365.0)
    total = table["exposure"].sum()
    top = table.iloc[0] if len(table) else None
    render_kpi_row([
        {"label": "Receivable exposure", "value": fmt_millions(total),
         "context": f"Overdue {fmt_millions(table['overdue'].sum())}"},
        {"label": "Largest counterparty", "value": fmt_pct(top["share"], 1) if top is not None else "n/a",
         "context": top["counterparty"] if top is not None else ""},
        {"label": "Expected credit loss, one year", "value": fmt_millions(table["ecl"].sum()),
         "context": "PD × LGD × uninsured exposure (illustrative PDs)"},
        *([{"label": "Insured exposure", "value": fmt_millions(table["insured"].sum()),
            "context": "Claims paid after the claim delay, not at default"}] if table["insured"].sum() > 0 else []),
    ])
    col_t, col_c = st.columns([1.4, 1], gap="medium")
    with col_t:
        with st.container(key="panel_cr_table", height="stretch"):
            section_head("Counterparty exposure and expected credit loss",
                         "Rating bucket is an illustrative mapping from the ledger's investment-grade flag "
                         f"(BBB / BB); it is not an assessment of any company. {money_unit()}.")
            show_table(table, [
                Col("counterparty", "Buyer"), Col("rating", "Rating"), Col("exposure", "Exposure", "money"),
                Col("overdue", "Overdue", "money"), Col("ecl", "Expected loss", "money")],
                details=[Col("share", "Share", "share"), Col("insured", "Insured", "money"),
                Col("pd_annual", "Default probability (1 year)", "pct"), Col("lgd", "Loss given default", "share")],
                key="cr_buyers", units=False)
    with col_c:
        with st.container(key="panel_cr_chart", height="stretch"):
            section_head("Exposure concentration", "Insured and uninsured receivables by counterparty.")
            st.plotly_chart(localize_figure(build_exposure_chart(table)), width="stretch", theme=None,
                            config=plotly_config(), key="chart_cr_exposure")
    with st.container(key="panel_cr_stress", height="stretch"):
        section_head("Deterministic credit stress under the active market scenario",
                     "Hypothetical delays, downgrades and defaults applied to the daily engine. Delays move cash "
                     "later without a loss; defaults create claims and losses; downgrades remove eligibility.")
        stress = cached_credit_stress(inputs, margin.model_dump_json(), ts.model_dump_json(), json.dumps(dict(shocks)))
        show_table(_breach_text(stress), [
            Col("scenario", "Scenario (hypothetical)"), Col("min_liquidity", "Minimum liquidity", "money"),
            Col("change_vs_no_stress", "Change", "signed"), Col("peak_funding", "Peak funding need", "money"),
            Col("credit_loss", "Credit loss", "money"), Col("first_breach", "First day short"),
            Col("breach_days", "Days short", "int")], details=[
            Col("min_receivable_contribution", "Lowest receivable collateral", "money")], key="cr_stress")
        provenance_note("A delay that ends after the day of minimum liquidity does not change the minimum; it can "
                        "still change the peak funding need and the borrowing base.")
    with st.container(key="panel_cr_mc", height="stretch"):
        section_head("Deterministic versus probabilistic credit",
                     "Same simulated market paths with scheduled collections and with simulated defaults, delays "
                     "and downgrades (one-factor model, asset correlation 0.2, wrong-way loading from the Treasury "
                     "settings).")
        args = (inputs, margin.model_dump_json(), ts.model_dump_json(), prices_df, model_key(), int(ss["tr_paths"]),
                int(ss["tr_seed"]), float(ss["tr_conf"]))
        sched = cached_treasury_mc(*args, "scheduled", 0.0)
        sim = cached_treasury_mc(*args, "simulated", float(ss["tr_wrongway"]))
        render_kpi_row([
            *({"label": f"Out of liquidity within {r.horizon_days} business days, {what}",
               "value": fmt_pct(r.metrics.prob_out_of_liquidity, 1),
               "context": f"From today's prices; cash timing gap on {fmt_pct(r.metrics.prob_timing_gap, 1)} of paths, "
                          f"funding p95 {fmt_millions(r.metrics.funding_p95)}"}
              for r, what in ((sched, "scheduled collections"), (sim, "simulated credit"))),
            {"label": "Mean realized credit loss", "value": fmt_millions(sim.metrics.credit_loss_mean),
             "context": f"Over {sim.horizon_days} business days, simulated"},
        ])
        provenance_note("Default probabilities are illustrative (an assumed table by rating), "
                        "converted to the horizon under constant hazard. This is not an IFRS 9 model.")


def render_mo_frontier(inputs, margin: MarginSettings, prices_df: pd.DataFrame, scope: str) -> None:
    ss = _ss()
    ts = treasury_settings()
    with st.container(key="panel_mo_frontier"):
        section_head("Economic risk against funding need (stochastic frontier)",
                     "Each hedge ratio runs the same simulated paths (common random numbers) through the daily "
                     "engine. Lower-left is better on both axes; no ratio is optimal in general.")
        st.slider("Maximum acceptable share of paths short of cash", 0.0, 1.0, step=0.05, key="hf_max_breach")
        df = cached_mo_frontier(inputs, margin.model_dump_json(), ts.model_dump_json(), prices_df, model_key(), scope,
                                min(500, int(ss["tr_paths"])), int(ss["tr_seed"]), float(ss["hf_max_breach"]), None)
        st.plotly_chart(localize_figure(build_pareto_frontier_chart(df)), width="stretch", theme=None,
                        config=plotly_config(), key="chart_mo_frontier")
        show_table(df.assign(label=df["label"].str.capitalize(), pareto=["Yes" if p else "No" for p in df["pareto"]],
                             feasible=["Yes" if p else "No" for p in df["feasible"]]), [
            Col("hedge_ratio", "Hedge ratio", "ratio"), Col("label", "Choice", width="medium"),
            Col("economic_downside", "5% quantile loss", "money"), Col("funding_p95", "Funding need p95", "money"),
            Col("prob_breach", "Paths short of cash", "share"), Col("pareto", "Efficient"),
            Col("feasible", "Within limit")], details=[
            Col("pnl_mean", "Mean P&L", "signed"), Col("pnl_sd", "P&L deviation", "money"),
            Col("economic_tail_mean", "Mean loss beyond 5%", "money"), Col("els", "Expected shortfall", "money"),
            Col("lar", "Liquidity-at-Risk", "money"),
            Col("peak_utilization_mean", "Mean peak utilization", "share"),
            Col("opening_im", "Opening initial margin", "money"),
            Col("transaction_cost", "Transaction cost", "money")], key="hf_frontier", height="content")
        provenance_note("Economically conservative: smallest 5% quantile loss among feasible ratios. Liquidity "
                        "conservative: smallest 95th percentile funding need. Balanced: smallest larger-of-two "
                        "scaled objectives (a minimax rule). These labels depend on the horizon, return model, "
                        "margin and haircut assumptions and the constraint above.")


def _eur(v: float | None) -> str:
    return "n/a" if v is None else fmt_number(v / 1e6, prefix="EUR ", suffix="M")


def _load_case() -> None:
    st.session_state["cs_loaded"] = True


def render_case_study_tab() -> None:
    ss = _ss()
    section_head("Case study: a hedged gas merchant in the 2022 European energy crisis",
                 "Why an economically hedged commodity merchant can still run out of cash.")
    provenance_note(DATA_NOTE + " " + COMPANY_NOTE + " Figures in this tab are in EUR (the hypothetical "
                    "merchant's functional currency) and are not converted to the reporting currency.")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.number_input("Alternative committed line (EUR M)", min_value=0.0, max_value=1000.0, step=25.0,
                        key="cs_alt_line_m")
    with c2:
        st.number_input("Opening cash (EUR M)", min_value=0.0, max_value=500.0, step=5.0, key="cs_cash_m")
    with c3:
        st.slider("Hedge ratio of stored gas", 0.0, 1.0, step=0.1, key="cs_hedge")
    if not ss.get("cs_loaded"):
        st.button("Load observed 2022 TTF prices and run the case study", key="cs_load_btn", on_click=_load_case,
                  type="primary")
        provenance_note("Prices are fetched from Yahoo Finance on request and cached for a day.")
        return
    try:
        with st.spinner("Fetching observed TTF prices"):
            observed = cached_ttf_2022()
    except Exception as exc:  # noqa: BLE001 - any vendor failure means no case study, never synthetic data
        logging.getLogger("workbench.data").warning("TTF history failed: %s", exc)
        st.info("Observed TTF data could not be loaded. The case study needs the observed "
                "series and does not substitute synthetic prices. Try again later or use a connection with internet "
                "access.")
        return
    res = cached_case_study(observed, float(ss["cs_alt_line_m"]) * 1e6, float(ss["cs_cash_m"]) * 1e6,
                            float(ss["cs_hedge"]))
    tab: pd.DataFrame = res["table"]
    a = res["assumptions"]
    static = tab.iloc[0]
    comb = tab[tab["variant"] == "Combined adverse"].iloc[0]
    render_kpi_row([
        {"label": "Peak TTF price", "value": f"EUR {float(np.max(res['prices'])):,.0f}/MWh",
         "context": f"Opening {float(res['prices'][0]):,.0f}; observed"},
        {"label": "Economic P&L, static case", "value": _eur(static["economic_pnl"]),
         "context": "Hedged: inventory gain offsets futures loss"},
        {"label": "Peak cumulative VM paid", "value": _eur(static["peak_cum_vm_paid"]),
         "context": "Cash paid to the clearing house"},
        {"label": "Peak funding need, combined adverse", "value": _eur(comb["peak_funding"]),
         "context": f"Static financing {_eur(static['peak_funding'])}",
         "status": "breach" if comb["peak_funding"] > 0 else None, "status_text": "Unfunded"},
    ])
    with st.container(key="panel_cs_table"):
        section_head("Variants: each adds one mechanism",
                     f"Stored gas {a.storage_mwh / 1e6:,.1f} TWh, short futures in lots of {LOT_MWH:,.0f} MWh "
                     f"(illustrative lot), revolver EUR {a.commitment / 1e6:,.0f}M with EUR {a.opening_drawn / 1e6:,.0f}M "
                     f"drawn, weekly borrowing base, IM reviewed every {a.im_review_days} days.")
        show_table(tab, [
            Col("variant", "Variant"), Col("min_liquidity", "Minimum liquidity", "eur"),
            Col("peak_funding", "Peak funding need", "eur"), Col("first_breach_date", "First day short"),
            Col("breach_days", "Days short", "int"), Col("economic_pnl", "Economic P&L", "eur")], details=[
            Col("min_liquidity_date", "Date of minimum"), Col("peak_cum_vm_paid", "Peak variation margin paid", "eur"),
            Col("peak_im", "Peak initial margin", "eur"), Col("credit_loss", "Credit loss", "eur"),
            Col("peak_vol", "Peak volatility", "ratio")], key="cs_variants")
        st.download_button("Download variant table (CSV, EUR)", tab.to_csv(index=False).encode(),
                           "case_study_2022.csv", "text/csv", key="dl_cs_table")
    sel = st.selectbox("Variant for the charts below", list(CASE_VARIANTS), index=5, key="cs_variant")
    with st.container(key="panel_cs_player"):
        section_head("Play the year", "Price, cumulative margin and cash move together, day by day. The dashed line "
                     "marks the first day the merchant cannot pay.")
        led = res["ledgers"][sel]
        case_player(case_frames(res["dates"], res["prices"], led["cum_vm"], led["cash"], _eur),
                    stamp=f"{sel}|{ss['cs_alt_line_m']}|{ss['cs_cash_m']}|{ss['cs_hedge']}", key="cs_player")
    with st.container(key="panel_cs_price"):
        section_head("Observed price, synthetic physical price and margin", "TTF=F is observed; the physical price "
                     "at the storage site uses a synthetic mean-reverting basis and is shown only for variants with "
                     "basis risk.")
        basis = res["basis_path"] if "basis" in sel.lower() or "Combined" in sel else None
        st.plotly_chart(polish_figure(build_case_price_chart(res["dates"], res["prices"], basis, res["ledgers"][sel])),
                        width="stretch", theme=None, config=plotly_config(), key="chart_cs_price")
    with st.container(key="panel_cs_liq"):
        section_head("Unrestricted cash after same-day funding", "Below zero is an unfunded obligation.")
        st.plotly_chart(polish_figure(build_case_liquidity_chart(res["dates"], res["ledgers"],
                                                   [CASE_VARIANTS[0], CASE_VARIANTS[2], CASE_VARIANTS[5],
                                                    CASE_VARIANTS[6]])),
                        width="stretch", theme=None, config=plotly_config(), key="chart_cs_liq")
    ledger = pd.DataFrame({"date": res["dates"].strftime("%Y-%m-%d"), "ttf_close": res["prices"],
                           **{k: v for k, v in res["ledgers"][sel].items()}})
    st.download_button("Download ledger for the selected variant (CSV, EUR)", ledger.to_csv(index=False).encode(),
                       "case_study_2022_ledger.csv", "text/csv", key="dl_cs_ledger")
    provenance_note(f"{res['forward_filled_days']} engine business days had no vendor quote and were forward "
                    "filled. The continuous front-month series rolls between contract months; part of the measured "
                    "volatility and variation margin reflects those rolls, which a held contract would not "
                    "experience. Margin and haircut paths are model proxies, not ICE Endex or lender data.")
