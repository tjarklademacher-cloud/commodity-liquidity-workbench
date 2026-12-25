"""Every input outside the tabs: facility terms (sidebar), the scenario bar, and the settings drawer."""

from __future__ import annotations

import logging
import os
import time

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from core.data_feed import DEFAULT_SAMPLE_CSV_PATH, file_stamp
from core.hedge_optimizer import ALL_COMMODITIES
from core.scenario_comparison import encode_share_token
from core.schemas import (
    CAP_TIER_OPTIONS,
    COMMODITY_SPECS,
    DEFAULT_FACILITY_TERMS,
    REQUIRED_TICKERS,
    STRESS_SCENARIO_PRESETS,
    FacilityTerms,
    MarketLoadResult,
)
from ui.advanced_views import (
    ADVANCED_WIDGET_DEFAULTS,
    MODEL_LABELS,
    apply_config_bytes,
    build_config,
    init_advanced_state,
    reset_advanced_state,
)
from ui.cache import (
    LIVE_TTL_SECONDS,
    cached_custom_market,
    cached_factor_market,
    cached_live_market,
    cached_sample_market,
    retry_live_market,
)
from ui.components import default_inventory_df, default_receivables_df, render_author_panel
from ui.state import commit_closed_editors, commit_pending_edits, keep_widget_values
from ui.treasury_views import TREASURY_DEFAULTS, init_treasury_state, reset_treasury_state

FEED_SAMPLE = "Calibrated Sample (Offline)"
FEED_LIVE = "Live Yahoo Finance (yfinance)"
FEED_UPLOAD = "Upload Custom CSV"
FEED_FACTOR = "Factor Sample (Synthetic)"
PRESET_NAMES = list(STRESS_SCENARIO_PRESETS)

WIDGET_DEFAULTS: dict[str, object] = {
    # A hosted copy sets WORKBENCH_DEFAULT_FEED=live so visitors land on live prices;
    # tests and local runs keep the sample.
    "feed_mode": FEED_LIVE if os.environ.get("WORKBENCH_DEFAULT_FEED", "").strip().lower() == "live" else FEED_SAMPLE,
    "winsorize": True,
    "facility_limit_m": DEFAULT_FACILITY_TERMS.facility_limit / 1e6,
    "drawn_revolver_m": DEFAULT_FACILITY_TERMS.drawn_revolver / 1e6,
    "unrestricted_cash_m": DEFAULT_FACILITY_TERMS.unrestricted_cash / 1e6,
    "baseline_im_m": DEFAULT_FACILITY_TERMS.baseline_initial_margin / 1e6,
    "cap_tier": round(DEFAULT_FACILITY_TERMS.concentration_cap_pct * 100, 1),
    "im_trigger_pct": int(round(DEFAULT_FACILITY_TERMS.im_stepup_trigger * 100)),
    "im_addon_pct": int(round(DEFAULT_FACILITY_TERMS.im_stepup_fraction * 100)),
    "parallel_shock": int(round(DEFAULT_FACILITY_TERMS.default_active_shock_pct * 100)),
    "preset_name": None,
    "override_enabled": False,
    **{f"shock_{t}": int(round(DEFAULT_FACILITY_TERMS.default_active_shock_pct * 100)) for t in REQUIRED_TICKERS},
    "mc_horizon": 5,
    "mc_sims": 5000,
    "hedge_scope": ALL_COMMODITIES,
    "replay_source": "loaded",
    "margin_line_m": DEFAULT_FACILITY_TERMS.margin_line_limit / 1e6,
    "dilution_pct": DEFAULT_FACILITY_TERMS.ar_dilution_reserve_pct * 100,
    "revolver_rate_pct": DEFAULT_FACILITY_TERMS.revolver_interest_rate * 100,
    "carry_rate_pct": DEFAULT_FACILITY_TERMS.inventory_carry_rate * 100,
    "carry_days": DEFAULT_FACILITY_TERMS.carry_horizon_days,
    "report_ccy": "USD",
    "cfp_target": "active",
}
MC_HORIZONS = [1, 5, 10, 20]
MC_SIM_OPTIONS = [1000, 2500, 5000, 10000]
FEED_LABELS = {FEED_SAMPLE: "Synthetic sample prices", FEED_FACTOR: "Factor sample (synthetic, correlated)",
               FEED_LIVE: "Live (Yahoo Finance)", FEED_UPLOAD: "Upload CSV"}
# Every widget whose value must survive while it is not on screen.
KEPT_DEFAULTS: dict[str, object] = {**WIDGET_DEFAULTS, **ADVANCED_WIDGET_DEFAULTS, **TREASURY_DEFAULTS}
# Sidebar and scenario bar: on screen in every run.
ALWAYS_DRAWN = frozenset({
    "facility_limit_m", "drawn_revolver_m", "unrestricted_cash_m", "baseline_im_m", "cap_tier", "im_trigger_pct",
    "im_addon_pct", "margin_line_m", "dilution_pct", "revolver_rate_pct", "carry_rate_pct", "carry_days",
    "parallel_shock", "preset_name"})
# These live in a popover, which the browser builds only when it is opened. Unless the value is assigned again in the run
# before, the new sliders start at their minimum and report it back as the user's choice.
SHOCK_POPOVER = "per_commodity_open"
SHOCK_KEYS = frozenset({"override_enabled", *(f"shock_{t}" for t in REQUIRED_TICKERS)})


def init_session_state() -> None:
    ss = st.session_state
    ss.setdefault("editor_nonce", 0)
    if "inventory_df" not in ss:
        ss["inventory_df"] = default_inventory_df()
    if "receivables_df" not in ss:
        ss["receivables_df"] = default_receivables_df()
    # While the popover is open its sliders are on screen and left alone like the others.
    keep_widget_values(KEPT_DEFAULTS, ALWAYS_DRAWN | (SHOCK_KEYS if ss.get(SHOCK_POPOVER) else frozenset()))
    init_advanced_state(ss)
    init_treasury_state()


def reset_to_defaults() -> None:
    ss = st.session_state
    for key, value in WIDGET_DEFAULTS.items():
        ss[key] = value
    ss["inventory_df"] = default_inventory_df()
    ss["receivables_df"] = default_receivables_df()
    ss.pop("custom_csv", None)
    reset_advanced_state(ss)
    reset_treasury_state()
    ss.editor_nonce += 1


def run_pending_request() -> None:
    """Carry out what the settings drawer asked for, before any widget of this run is drawn."""
    request = st.session_state.pop("_request", None)
    if request is None:
        return
    kind, payload = request
    if kind == "reset":
        reset_to_defaults()
        st.toast("All inputs are back to their defaults.")
    elif kind == "config":
        apply_config_bytes(payload)


def commit_edits_of_closed_tabs() -> None:
    """A table is on screen only in its own tab: fold its edits into the book before the tab disappears."""
    ss = st.session_state
    open_leaf = {"Collateral": ("tabs_collateral", {"Inventory": "inv_editor", "Receivables": "ar_editor"}),
                 "Stress": ("tabs_stress", {"Stress sweep": "margin_editor", None: "margin_editor"}),
                 "Plan": ("tabs_plan", {"Hedging": "basis_editor"})}.get(ss.get("tabs_main"))
    editor = open_leaf[1].get(ss.get(open_leaf[0])) if open_leaf else None
    commit_closed_editors({editor} if editor else set())


# ---- Sidebar: the facility ------------------------------------------------------------------------------------

def sidebar_facility_terms() -> FacilityTerms:
    st.sidebar.markdown('<div class="side-section first">Facility</div>', unsafe_allow_html=True)
    st.sidebar.number_input("Facility limit (USD M)", min_value=1.0, step=1.0, format="%.1f", key="facility_limit_m")
    st.sidebar.number_input("Drawn balance (USD M)", min_value=0.0, step=1.0, format="%.1f", key="drawn_revolver_m")
    st.sidebar.radio(
        "Single-buyer cap (% of borrowing base)", [round(c * 100, 1) for c in CAP_TIER_OPTIONS], key="cap_tier",
        format_func=lambda v: f"{v:.1f}%", horizontal=True,
    )
    st.sidebar.markdown('<div class="side-section">Cash</div>', unsafe_allow_html=True)
    st.sidebar.number_input("Unrestricted cash (USD M)", min_value=0.0, step=0.5, format="%.1f",
                            key="unrestricted_cash_m")
    st.sidebar.number_input("Margin financing line (USD M)", min_value=0.0, step=1.0, format="%.1f",
                            key="margin_line_m",
                            help="Dedicated bank line that funds exchange margin calls (variation and initial "
                                 "margin). It cannot be used for a borrowing base deficiency cure. 0 = none.")
    st.sidebar.markdown('<div class="side-section">Initial margin (IM)</div>', unsafe_allow_html=True)
    st.sidebar.number_input("Baseline initial margin (USD M)", min_value=0.0, step=0.1, format="%.1f",
                            key="baseline_im_m")
    st.sidebar.slider("Step-up trigger (largest move, %)", 5, 20, step=1, key="im_trigger_pct")
    st.sidebar.slider("Step-up size (% of baseline IM)", 0, 50, step=1, key="im_addon_pct")
    with st.sidebar.expander("Funding cost, carry and dilution"):
        st.number_input("Revolver interest rate (% a year)", min_value=0.0, max_value=50.0, step=0.25,
                        format="%.2f", key="revolver_rate_pct",
                        help="Interest on the drawn balance due within the horizon below. The daily ledger in "
                             "The Detailed model has its own rate setting.")
        st.number_input("Inventory carry cost (% a year)", min_value=0.0, max_value=50.0, step=0.25,
                        format="%.2f", key="carry_rate_pct",
                        help="Storage, insurance and other carry on the physical inventory value.")
        st.number_input("Horizon for interest and carry (days)", min_value=1, max_value=365, step=1,
                        key="carry_days",
                        help="Interest and carry falling due within this many days are a cash outflow in the "
                             "net liquidity buffer (simple interest, actual/360).")
        st.number_input("Receivable dilution reserve (% of eligible)", min_value=0.0, max_value=50.0, step=0.5,
                        format="%.1f", key="dilution_pct",
                        help="Reserve for credit notes, returns and disputes, deducted from eligible receivables "
                             "before the advance rate.")
        st.caption("All zero by default. Enter your own rates; none are assumed.")
    ss = st.session_state
    payload = {
        **ss.get("terms_base", {}),
        "facility_limit": float(ss["facility_limit_m"]) * 1e6,
        "drawn_revolver": float(ss["drawn_revolver_m"]) * 1e6,
        "unrestricted_cash": float(ss["unrestricted_cash_m"]) * 1e6,
        "baseline_initial_margin": float(ss["baseline_im_m"]) * 1e6,
        "concentration_cap_pct": float(ss["cap_tier"]) / 100.0,
        "im_stepup_trigger": float(ss["im_trigger_pct"]) / 100.0,
        "im_stepup_fraction": float(ss["im_addon_pct"]) / 100.0,
        "margin_line_limit": float(ss["margin_line_m"]) * 1e6,
        "ar_dilution_reserve_pct": float(ss["dilution_pct"]) / 100.0,
        "revolver_interest_rate": float(ss["revolver_rate_pct"]) / 100.0,
        "inventory_carry_rate": float(ss["carry_rate_pct"]) / 100.0,
        "carry_horizon_days": int(ss["carry_days"]),
    }
    try:
        return FacilityTerms.model_validate(payload)
    except ValidationError as exc:
        st.sidebar.warning(f"Invalid facility terms ({exc.errors()[0]['msg']}); using calibrated defaults.")
        return DEFAULT_FACILITY_TERMS


# ---- Scenario bar ---------------------------------------------------------------------------------------------

def _on_parallel_move() -> None:
    """The slider moves every commodity together, so it takes over from a preset or per-commodity shocks."""
    ss = st.session_state
    ss["override_enabled"] = False
    ss["preset_name"] = None
    for t in REQUIRED_TICKERS:
        ss[f"shock_{t}"] = ss["parallel_shock"]


def _on_commodity_move() -> None:
    st.session_state["preset_name"] = None


def apply_preset() -> None:
    """Applies as soon as a preset is picked. Pending table edits are committed first so none are lost."""
    ss = st.session_state
    if ss.get("preset_name") is None:
        return
    commit_pending_edits(ss)
    shocks = STRESS_SCENARIO_PRESETS[ss["preset_name"]]
    values = [int(round(shocks[t] * 100)) for t in REQUIRED_TICKERS]
    if len(set(values)) == 1:
        ss["override_enabled"] = False
        ss["parallel_shock"] = values[0]
    else:
        ss["override_enabled"] = True
    for t, v in zip(REQUIRED_TICKERS, values):
        ss[f"shock_{t}"] = v
    ss.editor_nonce += 1


def scenario_bar() -> tuple[float, dict[str, float] | None, "st.delta_generator.DeltaGenerator"]:
    """Slim bar under the title: shock slider, preset picker, per-commodity shocks and the state of the scenario.

    Returns the parallel shock, the per-commodity shocks (if set) and the slot the state is drawn into once the
    static result is known.
    """
    ss = st.session_state
    with st.container(key="scenario_bar"):
        c_slider, c_preset, c_each, c_state = st.columns([3.6, 1.7, 1.2, 1.7], gap="medium",
                                                         vertical_alignment="center")
        with c_slider:
            st.slider("Price shock, all (%)", -20, 20, step=1, key="parallel_shock", format="%+d%%",
                      on_change=_on_parallel_move)
        with c_preset:
            st.selectbox("Scenario preset", PRESET_NAMES, index=None, key="preset_name", on_change=apply_preset,
                         placeholder="Preset", label_visibility="collapsed")
        with c_each:
            with st.popover("Per commodity", width="stretch", key=SHOCK_POPOVER, on_change="rerun"):
                override = st.checkbox("Set shocks per commodity", key="override_enabled",
                                       on_change=_on_commodity_move)
                for t in REQUIRED_TICKERS:
                    st.slider(f"{COMMODITY_SPECS[t].name} shock (%)", -30, 30, step=1, key=f"shock_{t}",
                              disabled=not override, on_change=_on_commodity_move)
        with c_state:
            state = st.empty()
    per = {t: ss[f"shock_{t}"] / 100.0 for t in REQUIRED_TICKERS} if override else None
    return ss["parallel_shock"] / 100.0, per, state


# ---- Market data ----------------------------------------------------------------------------------------------

@st.fragment(run_every=60)
def _live_refresh_timer() -> None:
    """Reruns the whole app once the live price cache has expired, so an open page picks up fresh prices.

    The check runs every minute but only triggers a full rerun when the last full run is older than the cache TTL;
    the shared cache means Yahoo is queried at most once per TTL however many visitors are connected.
    """
    last = st.session_state.get("_live_full_run_at")
    if last is not None and time.monotonic() - last >= LIVE_TTL_SECONDS:
        st.rerun(scope="app")


def render_feed_notice(market: MarketLoadResult) -> None:
    """One plain sentence and a retry button; the technical reason is in the log."""
    with st.container(key="feed_notice", horizontal=True, vertical_alignment="center"):
        st.markdown(f"<div>{market.status_message}</div>", unsafe_allow_html=True, width="stretch")
        st.button("Try again", key="live_retry_btn", on_click=retry_live_market)


def load_market() -> MarketLoadResult:
    """Prices for the source chosen in the settings drawer."""
    ss = st.session_state
    mode, winsorize = ss["feed_mode"], bool(ss["winsorize"])
    if mode == FEED_LIVE:
        with st.spinner("Loading front-month futures from Yahoo Finance"):
            market = cached_live_market("1y", winsorize)
        ss["_live_full_run_at"] = time.monotonic()
        _live_refresh_timer()
        return market
    if mode == FEED_FACTOR:
        return cached_factor_market(winsorize)
    sample = cached_sample_market(winsorize)
    if mode != FEED_UPLOAD:
        return sample
    if ss.get("custom_csv") is None:
        return sample.model_copy(update={"status_message": "No file uploaded yet; showing synthetic sample prices."})
    try:
        return cached_custom_market(ss["custom_csv"], winsorize)
    except (ValueError, KeyError, pd.errors.ParserError) as exc:
        logging.getLogger("workbench.data").warning("Uploaded prices rejected: %s", exc)
        return sample.model_copy(update={
            "used_fallback": True, "source_label": "Synthetic sample prices (upload rejected)",
            "status_message": f"Uploaded CSV rejected ({exc}). Using synthetic sample prices."})


# ---- Settings drawer ------------------------------------------------------------------------------------------

def _drawer_section(title: str) -> None:
    st.markdown(f'<div class="side-section">{title}</div>', unsafe_allow_html=True)


def _request(kind: str) -> None:
    ss = st.session_state
    ss["_request"] = (kind, ss["config_upload"].getvalue() if kind == "config" else None)


@st.dialog("Settings", position="right", on_dismiss="rerun")
def settings_drawer(view, status_message: str) -> None:
    """Everything that is not part of the scenario or the facility. Changes apply when the drawer closes."""
    ss = st.session_state
    if "_request" in ss:
        st.rerun()  # a button in the drawer asked for something the whole page must do
    st.caption("Changes apply when you close this panel.")
    st.markdown('<div class="side-section first">Model</div>', unsafe_allow_html=True)
    st.radio("Model mode", list(MODEL_LABELS), key="model_mode", horizontal=True,
             format_func=lambda k: MODEL_LABELS[k],
             help="Standard: one instantaneous move. Detailed: whole contracts, per-contract initial margin, "
                  "physical basis, a daily cash-flow ledger and calibrated simulation. With neutral detailed "
                  "settings both give the same buffer.")

    _drawer_section("Market data")
    mode = st.radio("Price source", [FEED_SAMPLE, FEED_FACTOR, FEED_LIVE, FEED_UPLOAD], key="feed_mode",
                    format_func=lambda v: FEED_LABELS[v])
    if mode == FEED_LIVE:
        st.caption(f"Live prices refresh every {LIVE_TTL_SECONDS // 60} minutes while this page is open. "
                   "Yahoo quotes are delayed.")
    elif mode == FEED_UPLOAD:
        uploaded = st.file_uploader("Price CSV (Date, GC=F, HG=F, LBR=F, CC=F, KC=F, SB=F)", type=["csv"],
                                    key="csv_upload")
        if uploaded is not None:
            ss["custom_csv"] = uploaded.getvalue()
        st.download_button("Download CSV template",
                           data=lambda: pd.read_csv(DEFAULT_SAMPLE_CSV_PATH).tail(60).to_csv(index=False),
                           file_name="price_template.csv", mime="text/csv", width="stretch", key="dl_template")
    st.caption(status_message)
    st.checkbox("Winsorize daily returns at 5 sigma", key="winsorize",
                help="Caps futures roll gaps before computing 30-day volatility.")
    st.selectbox("Reporting currency", ["USD", "EUR", "CHF", "GBP"], key="report_ccy",
                 help="Converts displayed outputs only. Inputs, the model and certificate exports stay in USD.")

    _drawer_section("Simulation")
    st.segmented_control("Monte Carlo horizon (trading days)", MC_HORIZONS, key="mc_horizon",
                         format_func=lambda d: f"{d}d")
    st.select_slider("Monte Carlo paths", MC_SIM_OPTIONS, key="mc_sims", format_func=lambda n: f"{n:,}")

    _drawer_section("Save, restore and share")
    config_json = build_config(view.positions, view.receivables, view.terms, view.settings.margin, view.basis_map,
                               view.saved_extras(), view.cf_settings)
    st.download_button("Download configuration (JSON)", data=config_json,
                       file_name=f"workbench_config_{file_stamp(view.market)}.json", mime="application/json",
                       width="stretch", key="dl_config")
    upload = st.file_uploader("Restore a saved configuration", type=["json"], key="config_upload",
                              help="Data only: every field is validated and nothing in the file is executed. "
                                   "Market data is not part of a configuration.")
    st.button("Apply configuration", width="stretch", key="apply_config_btn", disabled=upload is None,
              on_click=_request, args=("config",))
    st.caption("Link to this scenario")
    base = (st.context.url or "").split("?", 1)[0]
    st.code(f"{base}?s={encode_share_token(config_json)}", language=None, wrap_lines=False)
    st.caption("Copy with the icon at the top right of the box. The link carries every input on this page, not the "
               "price data: whoever opens it sees the scenario on their own market data.")

    _drawer_section("Reset")
    st.button("Reset all inputs to defaults", width="stretch", key="reset_btn", on_click=_request, args=("reset",))
    render_author_panel()


def render_config_feedback() -> None:
    """Outcome of a restored configuration or a shared link, shown once at the top of the page."""
    ss = st.session_state
    if ss.get("config_error"):
        msg = ss["config_error"]
        st.error(msg if msg.startswith("Shared link") else f"Configuration not applied. {msg}")
    elif ss.get("config_message") and ss.get("_config_seen") != ss["config_message"]:
        ss["_config_seen"] = ss["config_message"]
        st.toast(ss["config_message"])
