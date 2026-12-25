"""Commodity Liquidity Workbench: Streamlit entry point (presentation only; models live in core/)."""

from __future__ import annotations

import streamlit as st

from core.cashflow_engine import REFERENCE_START
from core.data_feed import file_stamp, is_synthetic
from ui import views
from ui.advanced_views import MODEL_LABELS, apply_shared_token
from ui.cache import cached_fx_rate, market_data_status
from ui.components import methodology_drawer, render_header, render_scenario_state, track_change
from ui.controls import (
    commit_edits_of_closed_tabs,
    init_session_state,
    load_market,
    render_config_feedback,
    render_feed_notice,
    run_pending_request,
    scenario_bar,
    settings_drawer,
    sidebar_facility_terms,
)
from ui.report import build_report_html
from ui.theme import CURRENCY_SYMBOLS, DisplayCurrency, inject_custom_css, set_display_currency
from ui.view_model import View


def build_report(view: View) -> str:
    args, kwargs = view.report_args()
    return build_report_html(*args, **kwargs)


def main() -> None:
    st.set_page_config(page_title="Commodity Liquidity Workbench", page_icon=":material/water_drop:",
                       layout="wide", initial_sidebar_state="collapsed")
    inject_custom_css()
    init_session_state()
    ss = st.session_state
    run_pending_request()
    shared = st.query_params.get("s")
    if shared and ss.get("_applied_share_token") != shared:
        ss["_applied_share_token"] = shared
        apply_shared_token(ss, shared)

    commit_edits_of_closed_tabs()

    terms = sidebar_facility_terms()
    header = st.container(key="page_header")
    parallel_shock, per_commodity, state_slot = scenario_bar()
    messages = st.container()
    market = load_market()
    # The daily engine counts business days from the price date; synthetic prices keep the fixed reference day.
    ss["_engine_start"] = REFERENCE_START if is_synthetic(market) else market.as_of_date
    code = ss["report_ccy"]
    fx_rate, fx_source, fx_date = cached_fx_rate(code)
    currency = DisplayCurrency(code=code, symbol=CURRENCY_SYMBOLS[code], usd_per_unit=fx_rate, source=fx_source,
                               as_of=fx_date)
    set_display_currency(currency)

    view = View(terms, market, parallel_shock, per_commodity, currency)
    ss["active_regime"] = str(view.active_regime)
    ss["active_spec_json"] = view.active_spec.model_dump_json()
    change = track_change(view.active_nlb)

    with header:
        col_title, col_guide, col_report, col_settings = st.columns([6, 1, 1, 1], gap="small",
                                                                     vertical_alignment="center")
        with col_title:
            render_header(market_data_status(market))
        with col_guide:
            if st.button("Guide", icon=":material/menu_book:", key="open_guide", type="tertiary",
                         help="Methodology and use case."):
                methodology_drawer()
        with col_report:
            st.download_button("Report", data=lambda: build_report(view), icon=":material/download:",
                               file_name=f"liquidity_report_{file_stamp(market)}_{code}.html", mime="text/html",
                               type="tertiary", key="dl_report",
                               help="Self-contained HTML report of this scenario for a credit or risk committee.")
        with col_settings:
            if st.button("Settings", icon=":material/tune:", key="open_settings", type="tertiary",
                         help="Model, market data, simulation, saved configurations and share link."):
                settings_drawer(view, market.status_message)
    with messages:
        render_config_feedback()
        if market.failed_tickers:
            render_feed_notice(market)
        for message in (*view.inventory_errors, *view.receivable_errors, *view.margin_errors, *view.basis_errors,
                        *view.cashflow_errors):
            st.warning(message)

    # Only the open tab is drawn and computed. Its widgets and table edits survive (see ui/state.py).
    # Five sections right under the scenario bar; each one with several views has its own row of sub-tabs. The full
    # headline belongs to Overview; in the others the scenario bar carries it, so their content starts near the top.
    tab_overview, sec_collateral, sec_stress, sec_treasury, sec_plan = st.tabs(
        ["Overview", "Collateral", "Stress", "Treasury", "Plan"], key="tabs_main", on_change="rerun")
    render_scenario_state(state_slot, view.active_regime, view.scenario, view.scenario_short,
                          None if tab_overview.open else view.active_nlb)
    if tab_overview.open:
        with tab_overview:
            views.view_overview(view, change)
    sections = (
        (sec_collateral, "tabs_collateral", (("Borrowing base", views.view_borrowing_base),
                                             ("Inventory", views.view_inventory),
                                             ("Receivables", views.view_receivables))),
        (sec_stress, "tabs_stress", (("Stress sweep", views.view_stress_sweep),
                                     ("Scenario heatmap", views.view_heatmap),
                                     ("Comparison", views.view_comparison), ("Monte Carlo", views.view_monte_carlo),
                                     ("Replays", views.view_replays), ("Case study 2022", views.view_case_study))),
        (sec_treasury, "tabs_treasury", (("Daily cash", views.view_daily_cash), ("Credit", views.view_credit))),
        (sec_plan, "tabs_plan", (("Funding plan", views.view_funding_plan), ("Hedging", views.view_hedging))),
    )
    for section, key, leaves in sections:
        with section:
            tabs = st.tabs([label for label, _ in leaves], key=key, on_change="rerun")
        for tab, (_, draw) in zip(tabs, leaves):
            if section.open and tab.open:
                with tab:
                    draw(view)
    views.page_footer(view, MODEL_LABELS[view.model_mode])


main()
