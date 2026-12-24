"""The tab bodies. Each view takes the view model `v` and draws one tab; nothing here decides what is computed."""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from core.market_calibration import percentile_interval
from core.data_feed import file_stamp, is_synthetic
from core.schemas import COMMODITY_SPECS, REQUIRED_TICKERS, ContingencyPlan
from core.crisis_replay import CRISIS_EPISODES
from core.hedge_optimizer import ALL_COMMODITIES
from ui.advanced_views import (
    MODEL_LABELS,
    RISK_MEASURE_NOTES,
    SIM_METHOD_LABELS,
    cashflow_mc_kpis,
    clear_alternative,
    ledger_kpis,
    margin_kpis,
    render_basis_settings,
    render_calibration_table,
    render_cashflow_settings,
    render_comparison,
    render_ledger_table,
    render_margin_audit,
    render_margin_settings,
    render_provenance,
    render_simulation_settings,
    render_steps_table,
    save_active_as_alternative,
)
from ui.treasury_views import (
    render_case_study_tab,
    render_credit_tab,
    render_mo_frontier,
    render_overview_projection,
    render_treasury_tab,
)
from ui.cache import cached_advanced_frontier, cached_backtest, cached_crisis_replay, cached_hedge_frontier
from ui.charts import (
    build_active_shock_sources_uses_chart,
    build_backtest_chart,
    build_borrowing_base_waterfall,
    build_buffer_profile_chart,
    build_correlation_heatmap,
    build_crisis_replay_chart,
    build_economic_pnl_chart,
    build_haircut_decomposition_chart,
    build_hedge_frontier_chart,
    build_ledger_chart,
    build_liquidity_fan_chart,
    build_margin_contribution_chart,
    build_mc_distribution_chart,
    build_pareto_chart,
    build_probability_chart,
    build_receivables_concentration_chart,
    build_replay_chart,
    build_runway_breach_chart,
    build_runway_fan_chart,
    build_shock_heatmap,
    build_stress_sweep_chart,
    build_volatility_history_chart,
)
from ui.components import (
    certificate_download_buttons,
    covenant_audit_rows,
    haircut_methodology_expander,
    inventory_editor,
    provenance_note,
    receivables_editor,
    render_action_list,
    render_audit_rows,
    render_briefing,
    render_footer,
    render_intro,
    render_kpi_row,
    render_trigger_list,
    render_verdict,
    section_head,
    solver_audit_rows,
    step_head,
    stress_methodology_expander,
)
from ui.theme import (
    PLOTLY_CONFIG,
    bridge_label,
    fmt_millions,
    fmt_pct,
    fmt_signed_millions,
    localize_figure,
    money_divisor,
    money_unit,
    polish_figure,
    regime_label,
    regime_status,
    set_display_currency,
)
from ui.view_model import View


def panel(key: str):
    """White analytical surface (styled via the stable st-key-panel_* class)."""
    return st.container(key=f"panel_{key}", height="stretch")


def chart(fig, key: str, title: str = "", subtitle: str = "") -> None:
    with panel(key):
        if title:
            section_head(title, subtitle)
        st.plotly_chart(localize_figure(fig), width="stretch", height="stretch", theme=None, config=PLOTLY_CONFIG,
                        key=key)


def _money_column(label: str) -> st.column_config.NumberColumn:
    """USD millions with two decimals; the unit sits in the header so negatives read as -1.22."""
    return st.column_config.NumberColumn(f"{label} ({money_unit()})", format="%.2f")


def daily_peak_text(plan: ContingencyPlan) -> str:
    """Why the daily peak differs from the static gap, in one line."""
    peak, same_day = plan.daily_peak_usd or 0.0, plan.daily_peak_same_day_draw_usd or 0.0
    if peak <= 0:
        return f"No unfunded day within {plan.daily_horizon_days} business days"
    if peak - same_day > 1.0:
        return f"Largest unfunded day. {fmt_millions(same_day)} if the revolver could be drawn the same day"
    return f"Largest unfunded day within {plan.daily_horizon_days} business days"


def smallest_covering_both(plan: ContingencyPlan) -> tuple[str, str]:
    """Smallest cash-like action that leaves no static gap and no unfunded day."""
    if plan.shortfall <= 0 and (plan.daily_peak_usd or 0.0) <= 0:
        return "None needed", "No static gap and no unfunded day"
    sized = [a for a in plan.actions if a.feasible and a.size_covering_both_usd is not None]
    if not sized:
        return "None", "Combine several actions"
    best = min(sized, key=lambda a: a.size_covering_both_usd)
    return fmt_millions(best.size_covering_both_usd), best.label


def _in_use(v: View) -> str:
    return "" if v.advanced else " Used when the model mode is Advanced."


def render_headline(v: View, change: float | None) -> None:
    """The verdict: the one headline of the app, with the bars that produce it."""
    sources, uses = v.runway_bars
    render_verdict(
        {
            "label": f"Net liquidity buffer · {v.scenario}",
            "amount": v.active_nlb,
            "status": v.status, "status_text": regime_label(v.active_regime),
            "context": f"{v.explanation} No-shock baseline {fmt_signed_millions(v.baseline_buffer)}.",
        },
        sources, uses, change,
    )


def headline_cards(v: View) -> None:
    vm_part, im_part = v.margin_parts
    line_draw, line_cap = v.margin_line
    usage_base = min(v.terms.facility_limit, v.bb.final_borrowing_base)
    usage = v.terms.drawn_revolver / usage_base if usage_base > 0 else float("inf")
    if v.advanced:
        first_day = int(v.run.first_shortfall_day[0])
        last_card = {
            "label": "First unfunded day",
            "value": f"Day {first_day}" if first_day > 0 else "None",
            "context": f"Daily ledger, {v.cf_settings.horizon_days} business days. "
                       f"From today's prices, {fmt_pct(v.cfmc.prob_any_shortfall, 1)} of {v.cfmc.n_paths:,} paths "
                       "have at least one",
            "status": "breach" if first_day > 0 else None, "status_text": "Shortfall",
        }
    else:
        last_card = {
            "label": f"5th percentile buffer · {v.mc.horizon_days}-day",
            "value": fmt_signed_millions(v.mc.p05_net_buffer),
            "context": f"From today's prices, 95% of {v.mc.n_sims:,} paths end above this. "
                       f"{fmt_pct(v.mc.prob_critical, 1)} end in a critical squeeze",
            "status": "breach" if v.mc.p05_net_buffer < 0 else None, "status_text": "Below zero",
        }
    render_kpi_row([
        {
            "label": "Headroom before shock",
            "value": fmt_millions(v.bb.available_headroom),
            "context": f"Base {fmt_millions(v.bb.final_borrowing_base)}, limit {fmt_millions(v.terms.facility_limit)}, "
                       f"drawn {fmt_millions(v.terms.drawn_revolver)}. Availability used {fmt_pct(usage, 1)}",
            "status": "breach" if v.bb.final_borrowing_base < v.terms.drawn_revolver else None,
            "status_text": "Deficiency",
        },
        {
            "label": "Margin cash need",
            "value": fmt_millions(vm_part + im_part if not v.advanced else v.adv.margin_cash_need),
            "context": f"Variation margin {fmt_millions(vm_part)}, additional initial margin "
                       f"{fmt_millions(im_part)} at the active shock",
        },
        *([{
            "label": "Margin financing",
            "value": fmt_millions(line_draw),
            "context": f"Drawn of {fmt_millions(line_cap)} capacity. Funds margin calls only, never a deficiency cure",
        }] if line_cap > 0 else []),
        last_card,
    ])


def briefing_panel(v: View) -> None:
    with panel("briefing"):
        section_head("Treasury briefing", "Derived from the current inputs.")
        findings: list[tuple[str, str]] = []
        findings.append(("neutral", "Parallel squeeze breakeven <b>"
                         + (fmt_pct(v.be_up) if v.be_up is not None else "none to +20%")
                         + "</b>, deficiency breakeven <b>"
                         + (fmt_pct(v.be_down) if v.be_down is not None else "none to -20%") + "</b>."))
        cap_point = next(
            (p for p in v.view_sweep.points if p.shock_pct > 0 and p.shocked_bb >= v.terms.facility_limit), None
        )
        if cap_point is not None:
            findings.append(("neutral", f"Headroom <b>caps out at {cap_point.shock_pct:+.0%}</b>. Above it "
                                        "the base exceeds the facility limit, so rallies add margin calls "
                                        "but no new availability."))
        if v.bb.capped_buyer_names:
            tier_gain = v.tiers[-1].final_borrowing_base - v.bb.final_borrowing_base
            findings.append(("neutral", f"<b>{len(v.bb.capped_buyer_names)} buyer(s) capped</b>, "
                                        f"{fmt_millions(v.bb.concentration_cutback_dollars)} cut back. The "
                                        f"{v.tiers[-1].cap_pct:.1%} tier would add {fmt_millions(tier_gain)}."))
        findings.append(("breach" if v.view_grid.squeeze_share > 0 else "neutral",
                         f"<b>{fmt_pct(v.view_grid.squeeze_share, 0)}</b> of mixed metals/softs grid scenarios "
                         f"end in a critical squeeze. Worst: metals {v.view_grid.worst_metals_shock:+.0%}, "
                         f"softs {v.view_grid.worst_softs_shock:+.0%} "
                         f"({fmt_signed_millions(v.view_grid.worst_net_buffer)})."))
        fix = next((a for a in v.active_plan.actions if a.feasible), None)
        if v.active_plan.shortfall > 0 and fix is not None:
            findings.append(("caution", f"Smallest single fix for {v.active_plan.target_label.lower()}: "
                                        f"<b>{fix.label.lower()}</b>, {fmt_millions(fix.required_usd)}. "
                                        + ("It also covers the daily peak." if fix.covers_daily else
                                           "It does not cover the daily peak.") + " See Funding plan."))
        findings.append(("breach" if v.runway.prob_breach_within_horizon > 0 else "neutral",
                         f"<b>{fmt_pct(v.runway.prob_breach_within_horizon, 1)}</b> of {v.runway.n_paths:,} "
                         f"simulated paths run short within {v.runway.horizon_days} trading days, from today's prices."))
        if v.replay is not None:
            findings.append(("caution" if v.replay.deficiency_days else "neutral",
                             f"Replay: base below drawn on <b>{v.replay.deficiency_days} of {v.replay.n_days} "
                             f"days</b>. Worst 5-day margin call {fmt_millions(v.replay.max_5d_vm_outflow)}."))
        render_briefing(findings)


def comparison_panel(v: View) -> None:
    with panel("comparison"):
        section_head("Scenario comparison",
                     "Baseline, active scenario and a saved alternative, computed with the same engine and "
                     f"conventions ({MODEL_LABELS[v.model_mode].lower()} model).")
        render_comparison(v.comparison)
        b1, b2, _ = st.columns([1, 1, 1.6])
        with b1:
            st.button("Save active as alternative", on_click=save_active_as_alternative, width="stretch",
                      key="save_alt_btn")
        with b2:
            st.button("Reset alternative", on_click=clear_alternative, width="stretch",
                      key="clear_alt_btn", disabled=v.compare_alt is None,
                      help="Set the alternative back to the worst parallel shock in the sweep.")


def collateral_mix_panel(v: View) -> None:
    with panel("mix"):
        section_head("Eligible collateral",
                     f"Total {fmt_millions(v.bb.final_borrowing_base)}. Receivables after the single-buyer cap.")
        mix = pd.DataFrame(
            [{"Component": i.name, "Eligible": i.eligible_collateral / money_divisor(),
              "Share": i.eligible_collateral / v.bb.final_borrowing_base * 100 if v.bb.final_borrowing_base else 0.0}
             for i in v.bb.inventory_items]
            + [{"Component": "Receivables", "Eligible": v.bb.final_eligible_receivables / money_divisor(),
                "Share": v.bb.final_eligible_receivables / v.bb.final_borrowing_base * 100
                if v.bb.final_borrowing_base else 0.0}]
        )
        st.dataframe(mix, width="stretch", height="content", hide_index=True,
                     column_config={"Eligible": _money_column("Eligible"),
                                    "Share": st.column_config.NumberColumn("Share", format="%.1f%%")})


def risk_drivers_panel(v: View) -> None:
    with panel("drivers"):
        section_head("Risk drivers and responses",
                     "One change at a time against the active scenario's net liquidity buffer"
                     + (" (advanced model)." if v.advanced else " (legacy model)."))
        render_steps_table(v.sensitivities)


def _open_tab(section: str, key: str = "", leaf: str = "") -> None:
    ss = st.session_state
    ss["tabs_main"] = section
    if key:
        ss[key] = leaf


def breakeven_sentence(v: View) -> str:
    """Where the book breaks, in words."""
    up = (f"If every price rises by {fmt_pct(v.be_up)}, cash runs out" if v.be_up is not None
          else "No parallel rise up to +20% exhausts the cash")
    down = (f"if every price falls by {fmt_pct(abs(v.be_down))}, the collateral no longer covers the loan"
            if v.be_down is not None else "no parallel fall down to -20% leaves the loan uncovered")
    return f"{up}; {down}."


def view_overview(v: View, change: float | None = None) -> None:
    """Three steps: can we pay, when does it break, what fixes it. Daily figures follow in their own block."""
    render_intro()
    step_head(1, "Can we pay?")
    render_headline(v, change)

    step_head(2, "When does it break?", breakeven_sentence(v))
    chart(build_buffer_profile_chart(v.view_sweep, None if v.is_custom else v.parallel_shock), "chart_profile",
          "Net liquidity buffer across parallel price shocks",
          "Same percentage shock to every commodity. Shading: green healthy, amber margin trap or BB "
          "deficiency, red critical squeeze." + v.engine_note)

    plan = v.active_plan
    static_gap, daily_gap = plan.shortfall > 0, (plan.daily_peak_usd or 0.0) > 0
    if static_gap or daily_gap:
        step_head(3, "What fixes it?", "The three best single actions for this scenario, each checked against the "
                                       "static gap and against the day-by-day projection.")
        with panel("top_actions"):
            render_action_list(plan.actions[:3], plan.daily_draw_delay_days)
            st.button("Open the funding plan", key="goto_plan", on_click=_open_tab,
                      args=("Plan", "tabs_plan", "Funding plan"), icon=":material/arrow_forward:")
    else:
        step_head(3, "What fixes it?", "Nothing to fix: this scenario leaves no static gap and no unfunded day.")
        st.button("Open the funding plan", key="goto_plan", on_click=_open_tab,
                  args=("Plan", "tabs_plan", "Funding plan"), icon=":material/arrow_forward:")

    _day_by_day(v)
    st.button("Open daily cash", key="goto_treasury", on_click=_open_tab,
              args=("Treasury", "tabs_treasury", "Daily cash"), icon=":material/arrow_forward:")


@st.fragment
def _day_by_day(v: View) -> None:
    set_display_currency(v.currency)
    render_overview_projection(v.positions, v.receivables, v.market.snapshot, v.terms, v.margin_settings,
                               v.market.prices_df, v.inputs, v.stress.shocks_map)


def view_comparison(v: View) -> None:
    comparison_panel(v)
    risk_drivers_panel(v)


# Settings inside these views belong to them alone, so changing one reruns the view and not the page. A fragment runs
# in its own context, which is why it sets the reporting currency again.

@st.fragment
def view_daily_cash(v: View) -> None:
    set_display_currency(v.currency)
    render_treasury_tab(v.inputs, v.positions, v.receivables, v.market.snapshot, v.terms, v.margin_settings,
                        v.market.prices_df, v.stress.shocks_map, v.scenario, is_synthetic(v.market))


@st.fragment
def view_credit(v: View) -> None:
    set_display_currency(v.currency)
    render_credit_tab(v.inputs, v.positions, v.receivables, v.market.snapshot, v.terms, v.margin_settings,
                      v.market.prices_df, v.stress.shocks_map)


@st.fragment
def view_case_study(v: View) -> None:
    render_case_study_tab()


def view_inventory(v: View) -> None:
    section_head("Physical inventory and hedge book",
                 "Edit physical and hedged quantities. Calculated columns and every other view update on edit.")
    inventory_editor(st.session_state["inventory_df"], v.market.snapshot, st.session_state.editor_nonce,
                     price_sources=v.market.ticker_sources)
    col_hc, col_vol = st.columns([1.15, 1], gap="medium")
    with col_hc:
        chart(build_haircut_decomposition_chart(v.bb.inventory_items), "chart_haircuts",
              "Advance rate and haircut components", "Share of gross market value per commodity.")
    with col_vol:
        chart(build_volatility_history_chart(v.market.vol_df, COMMODITY_SPECS), "chart_vol",
              "30-day realized volatility",
              "Annualized. Dotted: haircut reference volatility ("
              + ", ".join(f"{s.name} {s.ref_vol:.0%}" for s in COMMODITY_SPECS.values()) + ").")
    haircut_methodology_expander()


def view_receivables(v: View) -> None:
    section_head("Trade receivables ledger",
                 "Edit, add or delete buyer exposures. Rows that fail validation are excluded and listed below.")
    receivables_editor(st.session_state["receivables_df"], st.session_state.editor_nonce)
    col_chart, col_side = st.columns([1.75, 1], gap="medium")
    with col_chart:
        chart(build_receivables_concentration_chart(v.bb), "chart_ar", "Concentration by buyer",
              "Eligible receivables before and after the single-buyer cap. Amber bars are capped; "
              "the dashed line is the cap.")
    with col_side:
        with panel("tiers"):
            section_head("Cap tier sensitivity",
                         f"Borrowing base re-solved at each cap tier, {money_unit()}.")
            tier_df = pd.DataFrame(
                [{"Tier": f"{t.cap_pct:.1%}", "Base": t.final_borrowing_base / money_divisor(),
                  "Cutback": t.total_cutback_dollars / money_divisor(), "Capped": t.capped_buyer_count} for t in v.tiers]
            )
            st.dataframe(tier_df, width="stretch", hide_index=True,
                         column_config={"Base": st.column_config.NumberColumn("Base", format="%.2f"),
                                        "Cutback": st.column_config.NumberColumn("Cutback", format="%.2f"),
                                        "Capped": st.column_config.NumberColumn("Buyers capped", format="%d")})
        with panel("solver"):
            section_head("Fixed-point solver check")
            solver_audit_rows(v.bb)


def view_stress_sweep(v: View) -> None:
    headline_cards(v)
    with st.expander("Exchange margin assumptions" + ("" if v.advanced else " (advanced model)")):
        st.caption("Per-commodity initial margin, contract rounding, margin stress and the margin line." + _in_use(v))
        render_margin_settings(st.session_state.editor_nonce)
    chart(build_stress_sweep_chart(v.view_sweep, v.parallel_shock, v.is_custom), "chart_sweep",
          "Margin-trap stress sweep",
          f"41 parallel shocks from -20% to +20%. Squeeze breakeven "
          f"{fmt_pct(v.be_up) if v.be_up is not None else 'none in range'}, deficiency breakeven "
          f"{fmt_pct(v.be_down) if v.be_down is not None else 'none in range'}. Regime counts: "
          + ", ".join(f"{regime_label(k)} {v}" for k, v in v.view_sweep.regime_counts.items()) + "."
          + v.engine_note)
    if v.advanced:
        with panel("margin_dashboard"):
            section_head("Margin dashboard, active scenario (advanced model)",
                         f"{v.scenario}. Whole contracts, per-contract initial margin, basis and margin line "
                         "applied, as in the 41-point sweep above.")
            render_kpi_row(margin_kpis(v.adv))
        col_main, col_side = st.columns([2.1, 1], gap="medium")
        with col_main:
            chart(build_margin_contribution_chart(v.adv), "chart_margin_contrib", "Margin cash by commodity",
                  "Variation margin paid and additional initial margin (right), variation margin received (left).")
        with col_side:
            with panel("adv_ledger"):
                section_head("Active shock ledger", "Advanced model")
                render_audit_rows([
                    ("Shocked borrowing base", fmt_millions(v.adv.shocked_bb), False),
                    ("Shocked headroom", fmt_millions(v.adv.shocked_headroom), False),
                    ("Variation margin received", fmt_millions(v.adv.vm_receivable), False),
                    ("Initial margin released", fmt_millions(v.adv.im_released), False),
                    ("Margin line draw", fmt_millions(v.adv.margin_line_draw), False),
                    ("Variation margin paid", fmt_millions(v.adv.vm_payable), False),
                    ("Additional initial margin", fmt_millions(v.adv.im_additional), False),
                    ("BB deficiency cure", fmt_millions(v.adv.bb_deficiency_cure), False),
                    *([("Interest and carry", fmt_millions(v.adv.funding_carry_outflow), False)]
                      if v.adv.funding_carry_outflow > 0 else []),
                    ("Liquid resources", fmt_millions(v.adv.total_liquid_resources), False),
                    ("Cash outflows", fmt_millions(v.adv.total_cash_outflows), False),
                    ("Net liquidity buffer", f"<b>{fmt_signed_millions(v.adv.net_liquidity_buffer)}</b>", False),
                ])
        col_rec, col_sens = st.columns(2, gap="medium")
        with col_rec:
            with panel("reconciliation"):
                section_head("Reconciliation from the legacy model",
                             "Each assumption added in turn; the changes sum exactly to the difference.")
                render_steps_table(v.adv_recon, "Advanced model")
        with col_sens:
            with panel("sensitivity"):
                section_head("Sensitivity of the buffer", "One change at a time against the active scenario.")
                render_steps_table(v.sensitivities)
        with st.expander("Margin calculation audit by commodity"):
            render_margin_audit(v.adv, v.settings.margin)
    else:
        col_main, col_side = st.columns([2.1, 1], gap="medium")
        with col_main:
            chart(build_active_shock_sources_uses_chart(v.stress, v.terms), "chart_sources_uses",
                  "Cash sources and uses at the active shock", v.scenario)
        with col_side:
            with panel("active_ledger"):
                section_head("Active shock ledger", v.scenario)
                render_audit_rows(
                    [
                        ("Shocked borrowing base", fmt_millions(v.stress.shocked_bb), False),
                        ("Change vs. baseline", fmt_signed_millions(v.stress.bb_change), False),
                        ("Shocked headroom", fmt_millions(v.stress.shocked_headroom), False),
                        ("Futures MtM", fmt_signed_millions(v.stress.futures_mtm_pnl), False),
                        ("Variation margin call", fmt_millions(v.stress.vm_outflow), False),
                        ("Variation margin inflow", fmt_millions(v.stress.vm_inflow), False),
                        ("Initial margin step-up", fmt_millions(v.stress.im_addon_outflow), False),
                        ("BB deficiency cure", fmt_millions(v.stress.bb_deficiency_cure), False),
                        ("Liquid resources", fmt_millions(v.stress.total_liquid_resources), False),
                        ("Cash outflows", fmt_millions(v.stress.total_cash_outflows), False),
                        ("Net liquidity buffer", f"<b>{fmt_signed_millions(v.stress.net_liquidity_buffer)}</b>", False),
                    ]
                )
    briefing_panel(v)
    with st.expander("Full 41-point sweep table"):
        sweep_df = v.view_sweep.to_dataframe()
        view = pd.DataFrame({
            "Shock": sweep_df["shock_pct"] * 100,
            "Borrowing base": sweep_df["shocked_bb"] / money_divisor(),
            "Headroom": sweep_df["shocked_headroom"] / money_divisor(),
            "VM call": sweep_df["vm_outflow"] / money_divisor(),
            "VM inflow": sweep_df["vm_inflow"] / money_divisor(),
            "IM step-up": sweep_df["im_addon_outflow"] / money_divisor(),
            "BB cure": sweep_df["bb_deficiency_cure"] / money_divisor(),
            "Net buffer": sweep_df["net_liquidity_buffer"] / money_divisor(),
            "Regime": [regime_label(r) for r in sweep_df["regime"]],
        })
        money_cols = ["Borrowing base", "Headroom", "VM call", "VM inflow", "IM step-up", "BB cure", "Net buffer"]
        if sweep_df["funding_carry_outflow"].abs().max() > 0:
            view.insert(view.columns.get_loc("Net buffer"), "Interest and carry",
                        sweep_df["funding_carry_outflow"] / money_divisor())
            money_cols.insert(-1, "Interest and carry")
        st.dataframe(
            view, width="stretch", hide_index=True,
            column_config={"Shock": st.column_config.NumberColumn("Shock", format="%+.0f%%"),
                           **{c: _money_column(c) for c in money_cols}},
        )
        st.download_button(
            "Download sweep (CSV, full precision)", data=sweep_df.to_csv(index=False),
            file_name=f"stress_sweep_{'advanced_' if v.advanced else ''}{file_stamp(v.market)}.csv",
            mime="text/csv", key="dl_sweep",
        )
    stress_methodology_expander()


def view_hedging(v: View) -> None:
    with st.expander("Physical basis assumptions" + ("" if v.advanced else " (advanced model)")):
        render_basis_settings(st.session_state.editor_nonce)
        if not v.advanced:
            st.caption(_in_use(v).strip())
    scope_names = {ALL_COMMODITIES: "All commodities together",
                   **{t: COMMODITY_SPECS[t].name for t in REQUIRED_TICKERS}}
    col_sel, col_note = st.columns([1, 2.4], gap="medium")
    with col_sel:
        scope = st.selectbox("Commodity to re-hedge", list(scope_names), key="hedge_scope",
                             format_func=lambda k: scope_names[k])
    with col_note:
        provenance_note("Sweeps the futures hedge from 0% to 100% of physical quantity"
                        + (" for every commodity at once." if scope == ALL_COMMODITIES
                           else f" for {scope_names[scope].lower()}; other commodities keep today's hedges.")
                        + " Each ratio is run through the same 41 parallel shocks as the stress sweep."
                        + (" Advanced engine: whole contracts, so each ratio rounds to a contract count."
                           if v.advanced else ""))
    frontier = (cached_advanced_frontier(*v.inputs, *v.adv_args, scope) if v.advanced
                else cached_hedge_frontier(*v.inputs, scope))
    nlbs = [p.net_liquidity_buffer for p in v.view_sweep.points]
    cur_share = sum(v >= 0 for v in nlbs) / len(nlbs)
    best = frontier.recommended_index
    render_kpi_row(
        [
            {"label": "Current hedge ratio", "value": fmt_pct(frontier.current_ratio, 0),
             "context": "Hedged value / physical value" if scope == ALL_COMMODITIES else "Hedged / physical qty"},
            {"label": "Liquidity-optimal ratio", "value": fmt_pct(frontier.recommended_ratio, 0),
             "context": "Most shocks with a buffer at or above zero"},
            {"label": "Shocks with buffer >= 0", "value": f"{cur_share:.0%} to {frontier.positive_share[best]:.0%}",
             "context": "Current vs. liquidity-optimal, of 41 shocks"},
            {"label": "Worst-case buffer", "value": fmt_signed_millions(frontier.min_buffer[best]),
             "context": f"At the optimal ratio; current {fmt_signed_millions(min(nlbs))}"},
            {"label": "Unprotected in a 20% fall", "value": fmt_millions(frontier.crash_value_loss[best]),
             "context": "Inventory value lost at the optimal ratio"},
        ]
    )
    chart(build_hedge_frontier_chart(frontier), "chart_hedge", "Hedge ratio trade-off",
          "More hedging protects inventory value and the borrowing base in a fall, but adds variation margin "
          "calls in a rally. The liquidity-optimal ratio ignores price risk; read it against the lower panel.")
    col_par, col_tab = st.columns([1, 1], gap="medium")
    with col_par:
        chart(build_pareto_chart(frontier), "chart_pareto", "Liquidity protection against price protection",
              "Each point is a hedge ratio. Pareto-efficient ratios: no other ratio has both a better worst-case "
              "buffer and a smaller unhedged loss. No weights are applied; the choice between them is a policy "
              "decision.")
    with col_tab:
        with panel("hedge_objectives"):
            section_head("Objectives by hedge ratio",
                         f"Margin need at +20%; basis exposure = hedged notional x {frontier.basis_shock_pct:.0%} "
                         "(illustrative basis move).")
            obj = pd.DataFrame({
                "Hedge ratio": [r * 100 for r in frontier.ratios],
                "Worst buffer": [v / money_divisor() for v in frontier.min_buffer],
                "Crash loss": [v / money_divisor() for v in frontier.crash_value_loss],
                "Margin need": [v / money_divisor() for v in frontier.max_margin_need],
                "Basis exposure": [v / money_divisor() for v in frontier.basis_exposure],
                "Efficient": frontier.pareto_efficient,
            })
            obj = obj.rename(columns={"Hedge ratio": "Ratio", "Basis exposure": "Basis"})
            st.dataframe(obj.iloc[::2], width="stretch", height="content", hide_index=True, column_config={
                "Ratio": st.column_config.NumberColumn(format="%.0f%%", width="small"),
                "Efficient": st.column_config.CheckboxColumn(width="small"),
                **{c: st.column_config.NumberColumn(c, format="%+.2f" if c == "Worst buffer" else "%.2f",
                                                    width="small")
                   for c in ["Worst buffer", "Crash loss", "Margin need", "Basis"]}})
            st.caption(f"Amounts in {money_unit()}. Every second ratio shown.")
    if v.advanced:
        col_pnl, col_cash = st.columns([1.4, 1], gap="medium")
        with col_pnl:
            chart(build_economic_pnl_chart(v.adv), "chart_econ_pnl", "Economic P&L by commodity, active scenario",
                  "Physical inventory, futures hedge and combined. Economic value, not cash: the hedge P&L is "
                  "settled daily as variation margin, the physical P&L only when the inventory is sold.")
        with col_cash:
            with panel("econ_vs_cash"):
                section_head("Economic result against cash", "Active scenario, advanced model.")
                render_audit_rows([
                    ("Physical inventory P&L", fmt_signed_millions(v.adv.physical_pnl), False),
                    ("Futures hedge P&L", fmt_signed_millions(v.adv.futures_pnl), False),
                    ("Combined economic P&L", f"<b>{fmt_signed_millions(v.adv.combined_pnl)}</b>", False),
                    ("of which basis", fmt_signed_millions(v.adv.basis_pnl), False),
                    ("of which unhedged price exposure", fmt_signed_millions(v.adv.residual_price_pnl), False),
                    ("Liquidation discount (collateral only)", fmt_signed_millions(-v.adv.liquidation_discount_cost),
                     False),
                    ("Cash today: variation margin, net", fmt_signed_millions(v.adv.vm_net), False),
                    ("Cash today: initial margin change", fmt_signed_millions(v.adv.im_released - v.adv.im_additional),
                     False),
                ])
                st.caption("A fully hedged book can be flat economically and still need cash today: the hedge "
                           "loss is paid at once while the offsetting physical gain waits for the sale.")

    render_mo_frontier(v.inputs, v.margin_settings, v.market.prices_df, scope)


def view_funding_plan(v: View) -> None:
    with st.expander("Daily cash-flow ledger settings" + ("" if v.advanced else " (advanced model)")):
        render_cashflow_settings(v.receivables)
        if not v.advanced:
            st.caption(_in_use(v).strip())
    st.radio("Plan against", ["active", "worst"], key="cfp_target", horizontal=True,
             format_func=lambda k: {"active": "Active scenario",
                                    "worst": "Worst parallel shock in the sweep"}[k])
    provenance_note("Two checks per action. The static gap: does this size bring the net liquidity buffer of the "
                    "scenario back to zero? The daily peak: replayed day by day, is any day still unfunded?")
    both_size, both_context = smallest_covering_both(v.plan)
    render_kpi_row(
        [
            {"label": "Net buffer in this scenario", "value": fmt_signed_millions(v.plan.target_net_buffer),
             "context": v.plan.target_label,
             "status": "breach" if v.plan.target_net_buffer < 0 else None, "status_text": "Shortfall"},
            {"label": "Static gap to close", "value": fmt_millions(v.plan.shortfall),
             "context": "Everything settles at once"},
            {"label": "Daily peak to cover", "value": fmt_millions(v.plan.daily_peak_usd),
             "context": daily_peak_text(v.plan)},
            {"label": "Smallest action that covers both",
             "value": both_size, "context": both_context},
            *([{"label": "Margin financing line", "value": fmt_millions(v.terms.margin_line_limit),
                "context": "Set in the sidebar; funds margin calls only"}] if v.terms.margin_line_limit > 0 else []),
        ]
    )
    with panel("cfp_actions"):
        section_head("Remedial actions, ranked",
                     "Actions that pass both checks first. The amount on the right closes the static gap.")
        render_action_list(v.plan.actions, v.plan.daily_draw_delay_days)
    col_trig, col_rev = st.columns(2, gap="medium")
    with col_trig:
        with panel("cfp_triggers"):
            section_head("Early-warning triggers", "Parallel moves at which the regime changes, from the sweep.")
            render_trigger_list(v.plan.triggers, regime_label, regime_status)
    with col_rev:
        with panel("cfp_reverse"):
            section_head("Reverse stress: one commodity at a time",
                         "Smallest move of a single commodity, others unchanged, searched to +/-100%.")
            st.dataframe(
                pd.DataFrame([{"Commodity": b.name,
                               "Rally that exhausts liquidity": b.squeeze_rally_pct * 100
                               if b.squeeze_rally_pct is not None else None,
                               "Fall that opens a deficiency": b.deficiency_fall_pct * 100
                               if b.deficiency_fall_pct is not None else None} for b in v.plan.breaking_moves]),
                width="stretch", hide_index=True,
                column_config={"Rally that exhausts liquidity": st.column_config.NumberColumn(format="%+.1f%%"),
                               "Fall that opens a deficiency": st.column_config.NumberColumn(format="%+.1f%%")},
            )
            st.caption("Blank: no breaking move within +/-100% for that commodity alone.")
    if v.advanced:
        with panel("ledger"):
            section_head("Daily cash-flow ledger, active scenario (advanced model)",
                         f"The scenario move is reached over {v.cf_settings.ramp_days} business days and then held. "
                         f"Revolver funds arrive after {v.cf_settings.revolver_delay_days} day(s), margin line after "
                         f"{v.cf_settings.margin_line_delay_days}; deficiency cure due after "
                         f"{v.cf_settings.cure_grace_days} day(s) of grace.")
            render_kpi_row(ledger_kpis(v.run, v.cf_settings.horizon_days))
            st.plotly_chart(localize_figure(build_ledger_chart(v.ledger_df, v.terms)), width="stretch", theme=None,
                            config=PLOTLY_CONFIG, key="chart_ledger")
            with st.expander("Daily ledger table"):
                render_ledger_table(v.ledger_df, file_stamp(v.market))
                st.caption("Daily order: price move and margin settlement, collections, interest, borrowing base "
                           "and cure, funding arrivals, repayments, new requests, shortfall. Collections follow "
                           "an illustrative rule: current invoices on their due date, overdue ones after the "
                           "overdue delay, ineligible or listed buyers not at all.")
    else:
        provenance_note("Switch Model mode to Advanced in the sidebar for the daily cash-flow ledger: funding "
                        "delays, interest, collections and the first unfunded day.")


def view_monte_carlo(v: View) -> None:
    with st.expander("Calibration and simulation settings" + ("" if v.advanced else " (advanced model)")):
        render_simulation_settings()
        st.caption("Calibration window and method drive the cash-flow simulation and the provenance panel. The "
                   "percentile buffers below always use the full loaded history." + _in_use(v))
    _monte_carlo_results(v)


@st.fragment
def _monte_carlo_results(v: View) -> None:
    set_display_currency(v.currency)
    ss = st.session_state
    render_kpi_row(
        [
            {"label": "5th percentile buffer", "value": fmt_signed_millions(v.mc.p05_net_buffer),
             "context": f"After {v.mc.horizon_days} days, from today's prices",
             "status": "breach" if v.mc.p05_net_buffer < 0 else None, "status_text": "Below zero"},
            {"label": "1st percentile buffer", "value": fmt_signed_millions(v.mc.p01_net_buffer),
             "context": f"After {v.mc.horizon_days} days, from today's prices",
             "status": "breach" if v.mc.p01_net_buffer < 0 else None, "status_text": "Below zero"},
            {"label": "Expected shortfall 95%", "value": fmt_signed_millions(v.mc.es95_net_buffer),
             "context": "Mean buffer of the worst 5% of paths"},
            {"label": f"In a critical squeeze after {v.mc.horizon_days} days, from today's prices",
             "value": fmt_pct(v.mc.prob_critical, 2),
             "context": f"{v.mc.regime_counts['CRITICAL_SQUEEZE']:,} of {v.mc.n_sims:,} paths end with a buffer below "
                        "zero"},
            {"label": f"In a margin trap after {v.mc.horizon_days} days, from today's prices",
             "value": fmt_pct(v.mc.prob_margin_trap, 1),
             "context": f"A further {fmt_pct(v.mc.prob_deficiency, 1)} of paths end in a borrowing base deficiency"},
        ]
    )
    chart(build_mc_distribution_chart(v.mc), "chart_mc", "Simulated net liquidity buffer",
          f"{v.mc.n_sims:,} correlated lognormal paths over {v.mc.horizon_days} trading days, seed {v.mc.seed}. "
          "Red: paths at or below the 5th percentile.")
    lar_lo, lar_hi = percentile_interval(v.mc.net_buffer_samples, 0.05)
    provenance_note(f"Sampling interval for the 5th percentile buffer (95% confidence, order statistics over {v.mc.n_sims:,} paths): "
                    f"{fmt_signed_millions(lar_lo)} to {fmt_signed_millions(lar_hi)}. More paths narrow the "
                    "interval; they do not make the model more accurate. " + RISK_MEASURE_NOTES)
    col_corr, col_vols = st.columns([1.25, 1], gap="medium")
    with col_corr:
        chart(build_correlation_heatmap(v.mc, COMMODITY_SPECS), "chart_corr", "Return correlation",
              f"Daily log returns, last {v.mc.lookback_days} observations.")
    with col_vols:
        with panel("mc_vols"):
            section_head("Horizon volatility and worst path",
                         "Standard deviation of the simulated move, and the move on the worst path.")
            vol_df = pd.DataFrame(
                [{"Commodity": COMMODITY_SPECS[t].name, "Horizon vol": v.mc.horizon_vols[t] * 100,
                  "Worst-path move": v.mc.worst_scenario_shocks[t] * 100} for t in REQUIRED_TICKERS]
            )
            st.dataframe(vol_df, width="stretch", hide_index=True,
                         column_config={"Horizon vol": st.column_config.NumberColumn(
                                            f"{v.mc.horizon_days}d vol", format="%.2f%%"),
                                        "Worst-path move": st.column_config.NumberColumn(format="%+.2f%%")})
    if is_synthetic(v.market) and not v.market.source_label.startswith("Factor"):
        provenance_note("The synthetic sample draws each commodity independently, so correlations are near "
                        "zero. Switch to the live feed for observed co-movement.")

    with panel("runway"):
        section_head("Liquidity runway, next 20 trading days",
                     f"{v.runway.n_paths:,} daily correlated paths (same covariance as above, seed {v.runway.seed}). "
                     "Each day applies the cumulative price move since today; a path runs out of liquidity "
                     "on the first day its net buffer is below zero.")
        day20 = {k: v[-1] for k, v in v.runway.percentiles.items()}
        render_kpi_row(
            [
                {"label": "Runs short within 20 days, from today's prices", "value": fmt_pct(v.runway.prob_breach_within_horizon, 2),
                 "context": f"{sum(v.runway.first_breach_counts):,} of {v.runway.n_paths:,} paths have a static buffer below "
                            "zero on at least one day"},
                {"label": "Median day of first shortfall",
                 "value": f"Day {v.runway.median_first_breach_day:.0f}"
                 if v.runway.median_first_breach_day is not None else "None",
                 "context": "Among paths that run short"},
                {"label": "Day-20 buffer, 5th percentile", "value": fmt_signed_millions(day20["p5"]),
                 "context": "Adverse tail after four weeks"},
                {"label": "Day-20 buffer, median", "value": fmt_signed_millions(day20["p50"]),
                 "context": f"Today without shock {fmt_signed_millions(v.baseline_point.net_liquidity_buffer)}"
                 if v.baseline_point is not None else ""},
            ]
        )
        col_fan, col_prob = st.columns([2.1, 1], gap="medium")
        with col_fan:
            section_head("Net liquidity buffer by day", "Median with 25th to 75th and 5th to 95th percentile bands.")
            st.plotly_chart(localize_figure(build_runway_fan_chart(v.runway)), width="stretch", theme=None, config=PLOTLY_CONFIG,
                            key="chart_runway_fan")
        with col_prob:
            section_head("Share of paths already short", "Cumulative, by trading day.")
            st.plotly_chart(polish_figure(build_runway_breach_chart(v.runway)), width="stretch", theme=None,
                            config=PLOTLY_CONFIG, key="chart_runway_prob")

    if v.advanced:
        with panel("cf_mc"):
            section_head("Daily cash-flow simulation (advanced model)",
                         f"{v.cfmc.n_paths:,} paths of {v.cfmc.horizon_days} business days through the daily ledger: "
                         f"method: {SIM_METHOD_LABELS[v.cfmc.method]}, {v.calibration.window_label} calibration, "
                         f"seed {v.cfmc.seed}. Funding delays, interest, collections and cure grace included.")
            render_kpi_row(cashflow_mc_kpis(v.cfmc))
            days = list(range(v.cfmc.horizon_days + 1))
            col_fan, col_prob = st.columns([2.1, 1], gap="medium")
            with col_fan:
                section_head("Available liquidity by day", "Median with 25th to 75th and 5th to 95th percentiles.")
                st.plotly_chart(localize_figure(build_liquidity_fan_chart(
                    days, v.cfmc.liquidity_percentiles_by_day, "Available liquidity (USD M)")), width="stretch",
                    theme=None, config=PLOTLY_CONFIG, key="chart_cf_fan")
            with col_prob:
                section_head("Share of paths with an unfunded day", "Cumulative, by business day.")
                st.plotly_chart(polish_figure(build_probability_chart(days, [0.0, *v.cfmc.prob_shortfall_by_day], "Paths short (%)")),
                                width="stretch", theme=None, config=PLOTLY_CONFIG, key="chart_cf_prob")
    col_prov, col_cal = st.columns([1.6, 1], gap="medium")
    with col_prov:
        with panel("provenance"):
            section_head("Data provenance", "What the simulation is calibrated on.")
            render_provenance(v.market, v.calibration, synthetic=is_synthetic(v.market))
    with col_cal:
        with panel("calibrated_vols"):
            section_head("Calibrated volatility", f"{v.calibration.window_label} window, annualized.")
            render_calibration_table(v.calibration)
    with st.expander("Counterfactual backtest of the 5-day margin forecast"):
        st.select_slider("Rolling estimation window (days)", [60, 125, 250], key="bt_window")
        bt = cached_backtest(v.inputs[0], v.inputs[3], v.market.prices_df, int(ss["bt_window"]), bool(ss["winsorize"]))
        if bt.n_forecasts == 0:
            st.info("Not enough price history in the active feed for this window.")
        else:
            render_kpi_row([
                {"label": "Forecasts", "value": f"{bt.n_forecasts:,}",
                 "context": f"{bt.horizon_days}-day windows, {bt.window_days}-day estimation"},
                {"label": "Breaches", "value": f"{bt.n_breaches:,}",
                 "context": f"Realized outflow above the {bt.level:.0%} forecast"},
                {"label": "Breach rate", "value": fmt_pct(bt.breach_rate, 1),
                 "context": f"Expected {fmt_pct(bt.expected_rate, 1)}"},
            ])
            st.plotly_chart(localize_figure(build_backtest_chart(bt.frame)), width="stretch", theme=None,
                            config=PLOTLY_CONFIG, key="chart_backtest")
        provenance_note("Counterfactual: today's hedge book applied to past price moves of the active feed. "
                        + bt.note + (" The bundled feeds are synthetic, so this checks internal consistency "
                                     "only, not real-world performance." if is_synthetic(v.market) else ""))


def view_borrowing_base(v: View) -> None:
    col_main, col_side = st.columns([1.8, 1], gap="medium")
    with col_main:
        chart(build_borrowing_base_waterfall(v.bb), "chart_waterfall", "Borrowing base bridge",
              "From gross collateral to the certified base. Dashed: facility limit. Dotted: drawn balance.")
    with col_side:
        with panel("covenant"):
            section_head("Covenant position")
            covenant_audit_rows(v.bb)
            st.write("")
            certificate_download_buttons(v.bb, v.stress, v.market)
    col_mix, col_recon = st.columns([1, 1.35], gap="medium")
    with col_mix:
        collateral_mix_panel(v)
    with col_recon:
        with panel("recon"):
            section_head("Reconciliation ledger", "Each step reconciles to the final base within $0.000001.")
            kinds = {"absolute": "Gross", "relative": "Adjustment", "total": "Subtotal"}
            recon = pd.DataFrame(
                [{"Line": bridge_label(w.label), "Type": "Total" if i == len(v.bb.waterfall) - 1 else kinds[w.measure],
                  "Amount": w.amount / money_divisor(), "Running total": w.running_total / money_divisor()}
                 for i, w in enumerate(v.bb.waterfall)]
            )
            styled = recon.style.apply(
                lambda r: ["font-weight: 600" if r["Type"] in ("Subtotal", "Total") else "" for _ in r], axis=1
            ).format({"Amount": "{:,.2f}", "Running total": "{:,.2f}"})
            st.dataframe(styled, width="stretch", hide_index=True,
                         column_config={"Amount": f"Amount ({money_unit()})",
                                        "Running total": f"Running total ({money_unit()})"})


def view_heatmap(v: View) -> None:
    cell_nlb = None
    if (v.active_point is not None and v.active_point[0] in v.view_grid.metals_axis
            and v.active_point[1] in v.view_grid.softs_axis):
        i, j = v.view_grid.metals_axis.index(v.active_point[0]), v.view_grid.softs_axis.index(v.active_point[1])
        cell_nlb = v.view_grid.net_buffer[i][j]
    squeeze_count = sum(1 for row in v.view_grid.regime for r in row if r == "CRITICAL_SQUEEZE")
    render_kpi_row(
        [
            {"label": "Grid scenarios in critical squeeze", "value": fmt_pct(v.view_grid.squeeze_share, 1),
             "context": f"{squeeze_count} of {len(v.view_grid.metals_axis) ** 2} combinations"},
            {"label": "Worst grid scenario", "value": fmt_signed_millions(v.view_grid.worst_net_buffer),
             "context": f"Metals {v.view_grid.worst_metals_shock:+.1%}, softs {v.view_grid.worst_softs_shock:+.1%}"},
            {"label": "Active scenario", "value": fmt_signed_millions(v.active_nlb),
             "status": v.status, "status_text": regime_label(v.active_regime),
             "context": "On the grid (circled)" if cell_nlb is not None
                        else "Between grid points; exact engine value"},
        ]
    )
    chart(build_shock_heatmap(v.view_grid, v.active_point), "chart_heatmap",
          "Net liquidity buffer by mixed shock",
          "Gold and copper move together (vertical); lumber, cocoa, coffee and sugar together (horizontal), "
          "2.5% steps. Black line: buffer of $0. Darker cells are worse." + v.engine_note)


def view_replays(v: View) -> None:
    ss = st.session_state
    replay_names = {"loaded": "Loaded price history (past year)",
                    **{k: e.name for k, e in CRISIS_EPISODES.items()}}
    replay_choice = st.selectbox("Replay", list(replay_names), key="replay_source",
                                 format_func=lambda k: replay_names[k])
    if replay_choice != "loaded":
        episode = CRISIS_EPISODES[replay_choice]
        try:
            with st.spinner("Loading observed futures prices for this episode"):
                crisis = cached_crisis_replay(*v.inputs, replay_choice, bool(ss["winsorize"]))
        except Exception as exc:  # noqa: BLE001 - network or data failure must not break the page
            crisis = None
            logging.getLogger("workbench.data").warning("Episode prices failed: %s", exc)
            st.info(f"Historical prices for this episode could not be loaded. "
                    "This replay needs internet access to Yahoo Finance; the other views are unaffected.")
        if crisis is not None:
            missing = [COMMODITY_SPECS[t].name for t in crisis.missing_tickers]
            provenance_note(
                f"{episode.note} Prices: Yahoo Finance front-month futures, observed {crisis.first_date} to "
                f"{crisis.last_date}. Each day's cumulative move is applied to today's spot prices and haircuts "
                "use the 30-day volatility observed that day."
                + (f" Not covered (no Yahoo history in this window, held at today's price): {', '.join(missing)}."
                   if missing else "")
            )
            biggest = max(crisis.max_moves, key=lambda t: abs(crisis.max_moves[t]))
            render_kpi_row(
                [
                    {"label": "Worst net buffer", "value": fmt_signed_millions(crisis.worst_net_buffer),
                     "context": f"on {crisis.worst_date}",
                     "status": regime_status(crisis.worst_regime), "status_text": regime_label(crisis.worst_regime)},
                    {"label": "Days in critical squeeze", "value": f"{crisis.critical_days} / {len(crisis.frame)}",
                     "context": "Trading days with a buffer below zero"},
                    {"label": "Peak variation margin call", "value": fmt_millions(crisis.peak_vm_outflow),
                     "context": f"cumulative, on {crisis.peak_vm_date}"},
                    {"label": "Largest move", "value": f"{crisis.max_moves[biggest]:+.1%}",
                     "context": f"{COMMODITY_SPECS[biggest].name}, from episode start"},
                ]
            )
            chart(build_crisis_replay_chart(crisis, COMMODITY_SPECS, v.terms), "chart_crisis",
                  f"Today's book through the {episode.name.split(' (')[0].lower()}",
                  "Top: observed prices. Below: modelled with today's quantities, receivables, drawn balance "
                  "and facility terms. Dashed: facility limit. Dotted: drawn balance.")
    if replay_choice == "loaded":
        if v.market.source_label.startswith("Live"):
            source_note = "Prices: Yahoo Finance front-month futures (observed)."
        elif v.market.source_label.startswith("Custom"):
            source_note = "Prices: uploaded CSV."
        else:
            source_note = "Prices: synthetic sample series, not observed market history."
        provenance_note(f"{source_note} Borrowing base, margin and buffer are modelled from those prices with "
                        "today's quantities, receivables and drawn balance held fixed.")
        if v.replay is None:
            st.info("Not enough price and volatility history in the active feed to run a replay.")
        else:
            render_kpi_row(
                [
                    {"label": "BB deficiency days", "value": f"{v.replay.deficiency_days} / {v.replay.n_days}",
                     "context": "Base below drawn balance, over the synthetic series" if is_synthetic(v.market) else
                            f"Base below drawn balance, {v.replay.start_date} to {v.replay.end_date}"},
                    {"label": "Minimum headroom", "value": fmt_millions(v.replay.min_headroom),
                     "context": f"on {v.replay.min_headroom_date}"},
                    {"label": "Worst 5-day margin call", "value": fmt_millions(v.replay.max_5d_vm_outflow),
                     "context": f"window ending {v.replay.max_5d_vm_outflow_date}"},
                    {"label": "Lowest stressed buffer", "value": fmt_signed_millions(v.replay.min_stressed_buffer),
                     "context": f"on {v.replay.min_stressed_buffer_date}",
                     "status": "breach" if v.replay.min_stressed_buffer < 0 else None, "status_text": "Below zero"},
                ]
            )
            chart(build_replay_chart(v.replay, v.terms), "chart_replay", "Replay of today's book",
                  "Stressed buffer = cash + headroom + 5-day net variation margin - deficiency cure.")
            with st.expander("Daily replay table"):
                rf = v.replay.frame.reset_index()
                view = pd.DataFrame({
                    "Date": rf["date"].dt.date,
                    "Borrowing base": rf["borrowing_base"] / money_divisor(),
                    "Headroom": rf["headroom"] / money_divisor(),
                    "BB cure": rf["bb_deficiency_cure"] / money_divisor(),
                    "Daily VM": rf["daily_vm"] / money_divisor(),
                    "5-day VM": rf["rolling_vm"] / money_divisor(),
                    "Stressed buffer": rf["stressed_buffer"] / money_divisor(),
                })
                st.dataframe(view, width="stretch", hide_index=True,
                             column_config={c: _money_column(c) for c in view.columns if c != "Date"})
                st.download_button(
                    "Download replay (CSV, full precision)", data=rf.to_csv(index=False),
                    file_name=f"historical_replay_{file_stamp(v.market)}.csv",
                    mime="text/csv", key="dl_replay",
                )


def page_footer(v: View, model_label: str) -> None:
    """The settings behind the numbers, in one quiet line at the end of the page."""
    items = [
        ("Model", model_label), ("Scenario", v.scenario), ("Cap tier", f"{v.terms.concentration_cap_pct:.1%}"),
        ("Monte Carlo", f"{v.n_sims:,} paths, {v.horizon}-day"), ("Commodities", str(len(v.positions))),
        *([] if is_synthetic(v.market) else [("Prices as of", v.market.as_of_date)]),
        ("Currency", v.currency.code if v.currency.code == "USD"
         else f"{v.currency.code} at {v.currency.usd_per_unit:.4f} USD ({v.currency.source}, {v.currency.as_of})"),
    ]
    render_footer(items)
