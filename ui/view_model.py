"""The view model: every number a tab may need, computed the first time it is asked for.

The headline needs only the static stress result, which takes milliseconds. Sweeps, simulations and the daily engine
run when the open tab reads them, so a slider move never waits for a section that is not on screen.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cached_property
from typing import Any

import streamlit as st

from core.advanced_scenario import (
    auto_im_multipliers,
    buffer_sensitivities,
    neutral_settings,
    reconcile_to_legacy,
    run_advanced_scenario,
)
from core.advanced_schemas import AdvancedSettings, ScenarioSpec
from core.borrowing_base import calculate_borrowing_base, compare_concentration_cap_tiers
from core.cashflow_engine import deterministic_paths, ledger_frame, run_cashflow_ledger
from core.contingency import build_contingency_plan
from core.haircuts import compute_portfolio_inventory
from core.scenario_comparison import compare_scenarios
from core.schemas import COMMODITY_SPECS, REQUIRED_TICKERS, FacilityTerms, MarketLoadResult
from core.stress_engine import run_stress_scenario
from ui.advanced_views import MODEL_ADVANCED, basis_from_state, cashflow_from_state, margin_from_state
from ui.cache import (
    cached_advanced_suite,
    cached_calibration,
    cached_cashflow_monte_carlo,
    cached_monte_carlo,
    cached_plan_check,
    cached_runway,
    cached_scenario_suite,
    model_inputs_json,
)
from ui.components import parse_inventory, parse_receivables, regime_explanation_text
from ui.state import current_frame
from ui.theme import DisplayCurrency, fmt_shock, regime_status
from ui.treasury_views import treasury_settings


class View:
    """Inputs of this run plus lazily computed results. Results are read-only."""

    def __init__(self, terms: FacilityTerms, market: MarketLoadResult, parallel_shock: float,
                 per_commodity: Mapping[str, float] | None, currency: DisplayCurrency) -> None:
        ss = st.session_state
        self.terms, self.market, self.currency = terms, market, currency
        self.parallel_shock, self.per_commodity = parallel_shock, per_commodity
        self.is_custom = per_commodity is not None
        self.model_mode: str = ss["model_mode"]
        self.advanced = self.model_mode == MODEL_ADVANCED
        self.positions, self.inventory_errors = parse_inventory(current_frame("inventory_df", "inv_editor"),
                                                                ss["inventory_df"])
        self.receivables, self.receivable_errors = parse_receivables(current_frame("receivables_df", "ar_editor"))
        self.margin_settings, self.user_mults, self.margin_errors = margin_from_state()
        self.basis_map, self.basis_shocks, self.liq_discounts, self.basis_errors = basis_from_state()
        self.cf_settings, self.cashflow_errors = cashflow_from_state(self.receivables)
        self.settings = AdvancedSettings(margin=self.margin_settings, basis=self.basis_map)
        self.horizon, self.n_sims = int(ss["mc_horizon"] or 5), int(ss["mc_sims"] or 5000)
        self.winsorize = bool(ss["winsorize"])
        self.trigger_rule = bool(ss["apply_trigger_rule"])
        self.ml_cut = float(ss["ml_cut_pct"]) / 100.0
        self.calib_window, self.sim_method = ss["calib_window"], ss["sim_method"]
        self.cf_paths, self.basis_vol = int(ss["cf_mc_paths"]), float(ss["basis_vol"]) / 100
        self.plan_target: str = ss["cfp_target"]
        self.compare_alt: str | None = ss.get("compare_alt")
        self.treasury = treasury_settings()

    # ---- Static model -------------------------------------------------------------------------------------

    @cached_property
    def items(self):
        return compute_portfolio_inventory(self.positions, self.market.snapshot)

    @cached_property
    def bb(self):
        return calculate_borrowing_base(self.items, self.receivables, self.terms)

    @cached_property
    def stress(self):
        return run_stress_scenario(self.positions, self.receivables, self.market.snapshot, self.terms,
                                   shock_pct=self.parallel_shock, per_commodity_shocks=self.per_commodity,
                                   baseline_bb_result=self.bb)

    @cached_property
    def tiers(self):
        return compare_concentration_cap_tiers(self.items, self.receivables, self.terms)

    @cached_property
    def inputs(self) -> tuple[str, str, str, str]:
        return model_inputs_json(self.positions, self.receivables, self.terms, self.market.snapshot)

    @cached_property
    def _suite(self):
        return cached_scenario_suite(*self.inputs, self.market.prices_df, self.market.vol_df)

    @property
    def sweep(self):
        return self._suite[0]

    @property
    def replay(self):
        return self._suite[2]

    @cached_property
    def mc(self):
        return cached_monte_carlo(*self.inputs, self.market.prices_df, self.horizon, self.n_sims, self.winsorize)

    @cached_property
    def runway(self):
        return cached_runway(*self.inputs, self.market.prices_df, self.n_sims, self.winsorize)

    # ---- Detailed model -----------------------------------------------------------------------------------

    @cached_property
    def active_spec(self) -> ScenarioSpec:
        return ScenarioSpec(name="Active scenario", futures_shocks=dict(self.stress.shocks_map),
                            im_multipliers=self.user_mults, basis_shocks=self.basis_shocks,
                            liquidation_discounts=self.liq_discounts, margin_line_cut_pct=self.ml_cut)

    @cached_property
    def instant_spec(self) -> ScenarioSpec:
        if self.settings.margin.im_mode != "per_contract":
            return self.active_spec
        return self.active_spec.model_copy(update={"im_multipliers": auto_im_multipliers(
            self.active_spec.futures_shocks, self.terms, self.user_mults, self.trigger_rule)})

    @cached_property
    def adv_args(self) -> tuple[str, str, str, bool]:
        base = ScenarioSpec(name="Sweep", basis_shocks=self.basis_shocks, liquidation_discounts=self.liq_discounts,
                            margin_line_cut_pct=self.ml_cut)
        return (self.settings.model_dump_json(), base.model_dump_json(), json.dumps(self.user_mults, sort_keys=True),
                self.trigger_rule)

    @cached_property
    def _view_suite(self):
        """Sweep and grid follow the model mode; the funding plan, runway and Monte Carlo stay on the standard model."""
        return cached_advanced_suite(*self.inputs, *self.adv_args) if self.advanced else self._suite

    @property
    def view_sweep(self):
        return self._view_suite[0]

    @property
    def view_grid(self):
        return self._view_suite[1]

    @cached_property
    def adv(self):
        if not self.advanced:
            return None
        return run_advanced_scenario(self.positions, self.receivables, self.market.snapshot, self.terms, self.settings,
                                     self.instant_spec)

    @cached_property
    def adv_recon(self):
        if not self.advanced:
            return None
        return reconcile_to_legacy(self.positions, self.receivables, self.market.snapshot, self.terms, self.settings,
                                   self.instant_spec)

    @cached_property
    def run(self):
        if not self.advanced:
            return None
        fp, bp = deterministic_paths(self.market.snapshot, self.settings, self.active_spec, self.cf_settings)
        return run_cashflow_ledger(self.positions, self.receivables, self.market.snapshot, self.terms, self.settings,
                                   self.cf_settings, fp, bp, self.user_mults, self.trigger_rule)

    @cached_property
    def ledger_df(self):
        return ledger_frame(self.run) if self.advanced else None

    @cached_property
    def calibration(self):
        return cached_calibration(self.market.prices_df, self.calib_window, self.winsorize)

    @cached_property
    def cfmc(self):
        if not self.advanced:
            return None
        return cached_cashflow_monte_carlo(
            *self.inputs, self.settings.model_dump_json(), self.cf_settings.model_dump_json(), self.market.prices_df,
            self.calib_window, self.sim_method, self.cf_paths, self.basis_vol,
            json.dumps(self.user_mults, sort_keys=True), self.trigger_rule, self.winsorize)

    @cached_property
    def sensitivities(self):
        if self.advanced:
            return buffer_sensitivities(self.positions, self.receivables, self.market.snapshot, self.terms,
                                        self.settings, self.instant_spec)
        rows = buffer_sensitivities(self.positions, self.receivables, self.market.snapshot, self.terms,
                                    neutral_settings(self.settings),
                                    ScenarioSpec(name="Active scenario", futures_shocks=dict(self.stress.shocks_map)))
        return [s for s in rows if not s.label.startswith(("Basis", "Initial margin requirement"))]

    # ---- Headline -----------------------------------------------------------------------------------------

    @property
    def shocked(self):
        return self.adv if self.advanced else self.stress

    @property
    def active_nlb(self) -> float:
        return self.shocked.net_liquidity_buffer

    @property
    def active_regime(self):
        return self.shocked.regime

    @property
    def status(self) -> str:
        return regime_status(self.active_regime)

    @property
    def explanation(self) -> str:
        return self.adv.regime_explanation if self.advanced else regime_explanation_text(self.stress)

    @property
    def engine_note(self) -> str:
        return " (detailed model)" if self.advanced else ""

    @cached_property
    def margin_parts(self) -> tuple[float, float]:
        """Variation margin paid and additional initial margin at the active shock."""
        if self.advanced:
            return self.adv.vm_payable, self.adv.im_additional
        return self.stress.vm_outflow, self.stress.im_addon_outflow

    @property
    def margin_line(self) -> tuple[float, float]:
        """Drawn and available margin financing line."""
        if self.advanced:
            return self.adv.margin_line_draw, self.adv.margin_line_capacity
        return self.stress.margin_line_draw, self.terms.margin_line_limit

    @property
    def runway_bars(self) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        """Sources and uses of cash in a fixed order, so the bars keep their place when the scenario moves."""
        vm, im = self.margin_parts
        sources = [
            ("Cash", self.terms.unrestricted_cash),
            ("Revolver headroom", self.shocked.shocked_headroom),
            ("Margin received", self.adv.vm_receivable if self.advanced else self.stress.vm_inflow),
            ("Initial margin released", self.adv.im_released if self.advanced else 0.0),
            ("Margin line", self.margin_line[0]),
        ]
        uses = [
            ("Variation margin", vm),
            ("Initial margin", im),
            ("Borrowing base cure", self.shocked.bb_deficiency_cure),
            ("Interest and carry", self.shocked.funding_carry_outflow),
        ]
        return sources, uses

    @property
    def scenario(self) -> str:
        if self.is_custom:
            return "Per commodity " + ", ".join(f"{COMMODITY_SPECS[t].name} {fmt_shock(v)}"
                                                for t, v in self.per_commodity.items())
        return f"Parallel {fmt_shock(self.parallel_shock)}"

    @property
    def scenario_short(self) -> str:
        """For the scenario bar, where six shocks do not fit; the full list is its tooltip."""
        return "Per commodity shocks" if self.is_custom else self.scenario

    @property
    def active_point(self) -> tuple[float, float] | None:
        """Position of the scenario on the metals and softs grid, if it lies on it."""
        if not self.is_custom:
            return self.parallel_shock, self.parallel_shock
        per = self.per_commodity
        softs = {per[t] for t in ("LBR=F", "CC=F", "KC=F", "SB=F")}
        return (per["GC=F"], per["LBR=F"]) if per["GC=F"] == per["HG=F"] and len(softs) == 1 else None

    # ---- Decisions ----------------------------------------------------------------------------------------

    @property
    def be_up(self):
        return self.view_sweep.upside_squeeze_breakeven_pct

    @property
    def be_down(self):
        return self.view_sweep.downside_deficiency_breakeven_pct

    @cached_property
    def baseline_point(self):
        return next((p for p in self.sweep.points if p.shock_pct == 0.0), None)

    def plan_for(self, target: str):
        if target == "worst":
            worst = self.sweep.worst_net_buffer_point
            shocks, label = worst.shocks_map, f"Worst parallel shock ({fmt_shock(worst.shock_pct)})"
        else:
            shocks, label = self.stress.shocks_map, f"Active scenario ({self.scenario})"
        plan = build_contingency_plan(self.positions, self.receivables, self.market.snapshot, self.terms, self.sweep,
                                      shocks, label)
        return cached_plan_check(self.inputs, self.margin_settings.model_dump_json(), self.treasury.model_dump_json(),
                                 plan.model_dump_json())

    @cached_property
    def plan(self):
        """Funding plan for the target chosen on the Plan tab."""
        return self.plan_for(self.plan_target)

    @cached_property
    def active_plan(self):
        """Funding plan for the active scenario, whatever the Plan tab shows."""
        return self.plan if self.plan_target != "worst" else self.plan_for("active")

    @cached_property
    def comparison(self):
        worst = self.view_sweep.worst_net_buffer_point
        alt = (ScenarioSpec.model_validate_json(self.compare_alt) if self.compare_alt else
               ScenarioSpec(name=f"Worst parallel shock ({fmt_shock(worst.shock_pct)})", futures_shocks=dict(worst.shocks_map)))
        return compare_scenarios(
            self.positions, self.receivables, self.market.snapshot, self.terms, self.settings, self.model_mode,
            [ScenarioSpec(name="Baseline (no shock)", futures_shocks={t: 0.0 for t in REQUIRED_TICKERS}),
             self.active_spec, alt],
            self.cf_settings if self.advanced else None, self.trigger_rule)

    @cached_property
    def baseline_buffer(self) -> float:
        """The buffer with no price move, from the engine of the current model mode."""
        zero = {t: 0.0 for t in REQUIRED_TICKERS}
        if self.advanced:
            return run_advanced_scenario(self.positions, self.receivables, self.market.snapshot, self.terms,
                                         self.settings, self.active_spec.model_copy(update={
                                             "futures_shocks": zero, "im_multipliers": {}, "basis_shocks": {},
                                             "liquidation_discounts": {}, "margin_line_cut_pct": 0.0,
                                         })).net_liquidity_buffer
        return run_stress_scenario(self.positions, self.receivables, self.market.snapshot, self.terms, shock_pct=0.0,
                                   baseline_bb_result=self.bb).net_liquidity_buffer

    def saved_extras(self) -> ScenarioSpec:
        return ScenarioSpec(name="Saved extras", im_multipliers=self.user_mults, basis_shocks=self.basis_shocks,
                            liquidation_discounts=self.liq_discounts, margin_line_cut_pct=self.ml_cut)

    def report_args(self) -> tuple[tuple, dict[str, Any]]:
        """Arguments of the committee report, evaluated when the download is requested."""
        from ui.advanced_views import MODEL_LABELS

        args = (self.currency, self.market, self.terms, self.bb, self.stress, self.view_sweep, self.mc, self.runway,
                self.plan, self.scenario, regime_explanation_text(self.stress))
        kwargs: dict[str, Any] = {"comparison": self.comparison, "model_label": MODEL_LABELS[self.model_mode],
                                  "advanced": None}
        if self.advanced:
            kwargs["advanced"] = {"adv": self.adv, "recon": self.adv_recon, "sens": self.sensitivities,
                                  "run": self.run, "ledger_df": self.ledger_df, "cf": self.cf_settings,
                                  "cfmc": self.cfmc, "calibration": self.calibration, "margin": self.settings.margin}
        return args, kwargs
