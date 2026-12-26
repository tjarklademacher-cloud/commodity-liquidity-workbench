"""Architecture boundary guards, deprecation scans, chart serialization and Streamlit AppTest E2E."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core.schemas import COMMODITY_SPECS, LiquidityRegime
from core.stress_engine import run_stress_scenario
from core.scenario_analytics import run_historical_replay, run_liquidity_monte_carlo, run_shock_grid
from ui.charts import (
    build_active_shock_sources_uses_chart,
    build_borrowing_base_waterfall,
    build_buffer_profile_chart,
    build_correlation_heatmap,
    build_haircut_decomposition_chart,
    build_mc_distribution_chart,
    build_receivables_concentration_chart,
    build_replay_chart,
    build_shock_heatmap,
    build_stress_sweep_chart,
    build_volatility_history_chart,
)

from tests.ui_helpers import open_tab, page_text, text_of_all_tabs

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_CORE_IMPORTS = ("streamlit", "plotly")


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


@pytest.mark.parametrize("path", sorted((ROOT / "core").glob("*.py")), ids=lambda p: p.name)
def test_core_has_no_ui_imports(path):
    assert not (_imported_roots(path) & set(FORBIDDEN_CORE_IMPORTS)), f"{path.name} imports a UI library"


def test_core_import_is_transitively_ui_free():
    code = (
        "import sys, core, core.schemas, core.data_feed, core.haircuts, core.borrowing_base, core.stress_engine; "
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('streamlit', 'plotly')); "
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_no_use_container_width_anywhere():
    files = [ROOT / "app.py", *sorted((ROOT / "ui").glob("*.py"))]
    offenders = [f.name for f in files if "use_container_width" in f.read_text(encoding="utf-8")]
    assert offenders == []


def test_user_facing_copy_has_no_em_dashes():
    files = [ROOT / "app.py", ROOT / "README.md", *sorted((ROOT / "ui").glob("*.py"))]
    offenders = [f.name for f in files if "\u2014" in f.read_text(encoding="utf-8")]
    assert offenders == []


def test_repo_has_no_local_paths_or_secrets():
    files = [p for p in ROOT.rglob("*") if p.is_file() and ".venv" not in p.parts and ".git" not in p.parts
             and "__pycache__" not in p.parts and p.suffix in {".py", ".md", ".toml", ".txt", ".csv"}]
    for f in files:
        text = f.read_text(encoding="utf-8")
        for needle in ("/" + "Users/", "scratch" + "-workspaces", "Application" + " Support"):
            assert needle not in text, f"{needle} found in {f.name}"


def test_no_deprecated_pandas_or_plotly_patterns():
    files = [ROOT / "app.py", *sorted((ROOT / "ui").glob("*.py")), *sorted((ROOT / "core").glob("*.py"))]
    # Soft card shadows and the single hero gradient are part of the design system (ui/theme.py SHADOW,
    # .app-header); glows and keyframe animations stay out.
    banned = ("applymap(", "inplace=True", "titlefont", "titleside", "persist_state=", "@keyframes")
    for f in files:
        text = f.read_text(encoding="utf-8")
        for token in banned:
            assert token not in text, f"{token} found in {f.name}"


def test_all_six_charts_serialize(market, baseline_bb, sweep, positions, receivables, terms):
    stress = run_stress_scenario(positions, receivables, market.snapshot, terms, shock_pct=0.14)
    figures = {
        "waterfall": build_borrowing_base_waterfall(baseline_bb),
        "haircuts": build_haircut_decomposition_chart(baseline_bb.inventory_items),
        "volatility": build_volatility_history_chart(market.vol_df, COMMODITY_SPECS),
        "receivables": build_receivables_concentration_chart(baseline_bb),
        "sweep": build_stress_sweep_chart(sweep, 0.14),
        "sweep_custom": build_stress_sweep_chart(sweep, 0.14, is_custom_per_commodity=True),
        "sources_uses": build_active_shock_sources_uses_chart(stress, terms),
    }
    for name, fig in figures.items():
        payload = json.loads(fig.to_json())
        assert payload["data"], f"{name} has no traces"
    wf = figures["waterfall"].data[0]
    assert list(wf.measure) == ["absolute", "relative", "total", "relative", "relative", "relative", "relative", "total"]
    assert wf.orientation == "h" and wf.x[2] is None and wf.x[7] is None
    assert wf.text[-1] == "$114.12M"
    assert wf.textposition == "none"
    assert "<b>$114.12M</b>" in [a.text for a in figures["waterfall"].layout.annotations]
    assert all(t.orientation == "h" for t in figures["receivables"].data if t.type == "bar")
    for trace in figures["haircuts"].data:
        assert trace.orientation == "h"
    # A tick limit on a category axis silently drops names.
    for name in ("waterfall", "receivables", "haircuts", "sources_uses"):
        assert figures[name].layout.yaxis.nticks is None, name
    stacked = [sum(t.x[i] for t in figures["haircuts"].data) for i in range(4)]
    assert stacked == pytest.approx([100.0] * 4, abs=1e-9)
    sweep_fig = figures["sweep"]
    assert "yaxis2" in sweep_fig.layout and sweep_fig.layout.yaxis2.overlaying is None
    regime_bands = [sh for sh in sweep_fig.layout.shapes if sh.type == "rect"]
    assert len(regime_bands) == 4


def test_extended_charts_serialize(market, baseline_bb, sweep, positions, receivables, terms):
    grid = run_shock_grid(positions, receivables, market.snapshot, terms)
    mc = run_liquidity_monte_carlo(positions, receivables, market.snapshot, terms, market.prices_df, n_sims=1000)
    replay = run_historical_replay(positions, receivables, market.prices_df, market.vol_df, terms)
    figures = [
        build_buffer_profile_chart(sweep, 0.14),
        build_buffer_profile_chart(sweep, None),
        build_shock_heatmap(grid, (0.14, 0.14)),
        build_shock_heatmap(grid, None),
        build_mc_distribution_chart(mc),
        build_correlation_heatmap(mc, COMMODITY_SPECS),
        build_replay_chart(replay, terms),
    ]
    for fig in figures:
        assert json.loads(fig.to_json())["data"]
    assert any(sh.type == "rect" for sh in figures[-1].layout.shapes)
    profile = figures[0].data[0]
    assert list(profile.y) == pytest.approx([p.net_liquidity_buffer / 1e6 for p in sweep.points])
    assert len([sh for sh in figures[0].layout.shapes if sh.type == "rect"]) == 4
    heat = figures[2]
    assert heat.layout.yaxis.title.text == "Gold & copper shock (%)"
    assert heat.layout.xaxis.title.text == "Lumber, cocoa, coffee & sugar shock (%)"
    assert "Lumber, cocoa, coffee & sugar %{x:+.1f}%" in heat.data[0].hovertemplate
    for fig in figures:
        assert not fig.layout.title.text


@pytest.fixture()
def app() -> AppTest:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    return at


# Five sections, each followed by its own views (depth first).
TAB_LABELS = ["Overview",
              "Collateral", "Borrowing base", "Inventory", "Receivables",
              "Stress", "Stress sweep", "Scenario heatmap", "Comparison", "Monte Carlo", "Replays", "Case study 2022",
              "Treasury", "Daily cash", "Credit",
              "Plan", "Funding plan", "Hedging"]


def _banner_text(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown if 'class="verdict"' in m.value)


def test_app_initial_load_clean(app):
    assert len(app.exception) == 0
    assert len(app.error) == 0
    assert len(app.warning) == 0
    app.button(key="open_guide").click().run()
    assert "**The problem.**" in " ".join(m.value for m in app.markdown)
    assert [t.label for t in app.tabs] == TAB_LABELS
    text = " ".join(m.value for m in app.markdown)
    assert "Synthetic sample prices" in text and "2026-11-20" not in text
    assert 'class="verdict"' in " ".join(m.value for m in app.markdown)


def test_app_default_is_critical_squeeze(app):
    assert app.session_state["active_regime"] == LiquidityRegime.CRITICAL_SQUEEZE
    assert "Out of cash" in _banner_text(app)
    assert "−$1.79M" in _banner_text(app)


@pytest.mark.parametrize(("mode", "shock"), [("legacy", 14), ("legacy", -20), ("legacy", 0),
                                             ("advanced", 14), ("advanced", -20)])
def test_runway_bars_reconcile_to_the_headline_buffer(app, monkeypatch, mode, shock):
    """The runway draws sources and uses; their difference must be the buffer printed beside them."""
    import ui.components as components

    seen = {}
    original = components.runway_html

    def spy(sources, uses):
        seen["gap"] = sum(v for _, v in sources) - sum(v for _, v in uses)
        return original(sources, uses)

    monkeypatch.setattr(components, "runway_html", spy)
    app.session_state["model_mode"] = mode
    app.session_state["parallel_shock"] = shock
    app.session_state["margin_line_m"] = 1.0
    app.session_state["revolver_rate_pct"] = 6.0
    app.run()
    assert len(app.exception) == 0
    sign = "\u2212" if seen["gap"] < 0 else "+"
    assert f'<div class="value">{sign}${abs(seen["gap"]) / 1e6:,.2f}M</div>' in _banner_text(app)


def test_runway_html_marks_shortfall_and_surplus():
    from ui.components import runway_html

    short = runway_html([("Cash", 6e6)], [("Variation margin", 10e6), ("Initial margin", 0.0)])
    assert "gap short" in short and "Short <b>$4.00M</b>" in short and "Initial margin" not in short
    assert "gap left" in runway_html([("Cash", 6e6)], [])
    assert runway_html([], []) == ""


def test_app_zero_shock_is_healthy(app):
    app.slider(key="parallel_shock").set_value(0).run()
    assert len(app.exception) == 0
    assert app.session_state["active_regime"] == LiquidityRegime.HEALTHY
    assert "Healthy" in _banner_text(app)


def test_app_minus_20_is_bb_deficiency(app):
    app.slider(key="parallel_shock").set_value(-20).run()
    assert len(app.exception) == 0
    assert app.session_state["active_regime"] == LiquidityRegime.BB_DEFICIENCY_WARNING
    assert "Collateral shortfall" in _banner_text(app)


def test_app_cap_tier_and_preset(app):
    app.radio(key="cap_tier").set_value(20.0).run()
    assert len(app.exception) == 0
    assert "Cap tier <b>20.0%</b>" in " ".join(m.value for m in app.markdown)
    app.selectbox(key="preset_name").set_value("West Africa Cocoa Spike (+30% CC, +5% Others)").run()
    assert len(app.exception) == 0
    assert app.session_state["override_enabled"] is True
    assert app.session_state["shock_CC=F"] == 30
    app.button(key="open_settings").click().run()
    app.button(key="reset_btn").click().run()
    assert len(app.exception) == 0
    assert app.session_state["active_regime"] == LiquidityRegime.CRITICAL_SQUEEZE


def test_app_inventory_edit_flows_downstream(app):
    nonce = app.session_state["editor_nonce"]
    app.session_state[f"inv_editor_{nonce}"] = {
        "edited_rows": {3: {"Physical Qty": 0.0, "Hedged Qty": 0.0}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.slider(key="parallel_shock").set_value(0).run()
    assert len(app.exception) == 0
    from ui.state import apply_edits
    edited = apply_edits(app.session_state["inventory_df"], app.session_state[f"inv_editor_{nonce}"])
    assert float(edited.loc[3, "Physical Qty"]) == 0.0


def test_app_monte_carlo_controls(app):
    app.session_state["mc_horizon"] = 10
    app.session_state["mc_sims"] = 1000
    open_tab(app, "Stress sweep")
    assert len(app.exception) == 0
    assert "5th percentile buffer · 10-day" in " ".join(m.value for m in app.markdown)
    assert "1,000 paths, 10-day" in " ".join(m.value for m in app.markdown)


def test_app_per_commodity_override_runs(app):
    app.checkbox(key="override_enabled").check().run()
    app.slider(key="shock_CC=F").set_value(30).run()
    assert len(app.exception) == 0
    assert len(app.error) == 0


def test_app_hedging_scope_change(app):
    open_tab(app, "Hedging")
    app.selectbox(key="hedge_scope").set_value("KC=F").run()
    assert len(app.exception) == 0
    assert "Liquidity-optimal ratio" in " ".join(m.value for m in app.markdown)


def test_app_crisis_replay_offline_is_graceful(app, monkeypatch):
    import ui.cache

    def offline(*args, **kwargs):
        raise ConnectionError("simulated offline")

    monkeypatch.setattr(ui.cache, "fetch_episode_closes", offline)
    ui.cache.cached_episode_closes.clear()
    ui.cache.cached_crisis_replay.clear()
    open_tab(app, "Replays")
    app.selectbox(key="replay_source").set_value("cocoa_2024").run()
    assert len(app.exception) == 0
    assert any("could not be loaded" in i.value for i in app.info)
    ui.cache.cached_episode_closes.clear()
    ui.cache.cached_crisis_replay.clear()


def test_new_charts_serialize(market, default_positions, default_receivables, default_terms):
    from core.crisis_replay import CRISIS_EPISODES, run_crisis_replay
    from core.hedge_optimizer import run_hedge_frontier
    from core.scenario_analytics import run_liquidity_runway
    from ui.charts import (
        build_crisis_replay_chart,
        build_hedge_frontier_chart,
        build_runway_breach_chart,
        build_runway_fan_chart,
    )

    hedge = run_hedge_frontier(default_positions, default_receivables, market.snapshot, default_terms)
    runway = run_liquidity_runway(default_positions, default_receivables, market.snapshot, default_terms,
                                  market.prices_df, n_paths=300)
    ep = CRISIS_EPISODES["cocoa_2024"]
    closes = market.prices_df.copy()
    closes.index = pd.bdate_range(end=ep.end, periods=len(closes))
    crisis = run_crisis_replay(default_positions, default_receivables, market.snapshot, default_terms, closes, ep)
    for fig in (build_hedge_frontier_chart(hedge), build_runway_fan_chart(runway), build_runway_breach_chart(runway),
                build_crisis_replay_chart(crisis, COMMODITY_SPECS, default_terms)):
        payload = json.loads(fig.to_json())
        assert payload["data"]
        assert not fig.layout.title.text


def test_app_margin_line_moves_default_out_of_squeeze(app):
    app.number_input(key="margin_line_m").set_value(2.0).run()
    assert len(app.exception) == 0
    assert app.session_state["active_regime"] == "MARGIN_TRAP_WARNING"


def test_app_reporting_currency_and_funding_plan(app):
    app.button(key="open_settings").click().run()
    app.selectbox(key="report_ccy").set_value("EUR").run()
    app.run()
    assert len(app.exception) == 0
    text = " ".join(m.value for m in app.markdown)
    assert "\u20ac" in text and "Currency" in text
    open_tab(app, "Funding plan")
    app.radio(key="cfp_target").set_value("worst").run()
    assert len(app.exception) == 0
    assert "Lademacher Commodities" in text


def test_sources_uses_total_matches_net_buffer_with_margin_line(market, positions, receivables, terms):
    lined = terms.model_validate({**terms.model_dump(), "margin_line_limit": 2_000_000.0})
    stress = run_stress_scenario(positions, receivables, market.snapshot, lined, shock_pct=0.14)
    assert stress.margin_line_draw > 0
    fig = build_active_shock_sources_uses_chart(stress, lined)
    trace = fig.data[0]
    assert "Margin line draw" in trace.y
    assert trace.textposition == "none"
    bar_total = sum(v for v in trace.x if v is not None)
    assert abs(bar_total - stress.net_liquidity_buffer / 1e6) < 1e-6
    assert fig.layout.annotations[-1].text == f"<b>{trace.text[-1]}</b>"


def test_overview_has_one_headline_and_labelled_probabilities(app):
    """Static stress is the only headline; daily figures sit in their own block; probabilities say what they count."""
    text = page_text(app)
    assert text.count('class="verdict"') == 1
    assert "And day by day?" in text and "so its figures differ" in text
    text += text_of_all_tabs(app)
    assert "Runs short within 20 days, from today&#x27;s prices" in text
    for vague in ("Probability of a breach", "P(critical squeeze)", "P(breach)", "LaR 95%", "Sufficient alone"):
        assert vague not in text, vague
    assert "Static gap: " in text and "Daily peak: " in text and "Short by $4.64M" in text
    assert "Needs $9.61M" in text and "No size is enough" in text
    assert "0.00% end out of cash" in text


def _tab_ids(at):
    """Identity of every tab row: the browser keeps the open tab while this stays the same."""
    out = []

    def walk(node):
        proto = getattr(node, "proto", None)
        if type(node).__name__ == "Block" and proto is not None and proto.WhichOneof("type") == "tab_container":
            out.append(proto.id)
        for child in getattr(node, "children", {}).values():
            walk(child)

    walk(at.main)
    return out


def test_tabs_keep_their_identity_and_live_failure_is_one_sentence(monkeypatch):
    """The reviewer lost the open tab when the live feed failed. Offline here: every request raises."""
    from core import data_feed
    from ui.cache import retry_live_market

    def offline(*args, **kwargs):
        raise ValueError("simulated: too few prices")

    monkeypatch.setattr(data_feed.yf, "download", offline)
    retry_live_market()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    before = _tab_ids(at)
    assert len(before) == 5 and all(before) and len(set(before)) == 5
    at.button(key="open_settings").click().run()
    at.radio(key="feed_mode").set_value("Live (Yahoo Finance)").run()
    at.run()
    assert not at.exception and _tab_ids(at) == before
    text = " ".join(m.value for m in at.markdown)
    assert "Live prices are unavailable. Using sample prices." in text
    assert "ValueError" not in text and "too few prices" not in text
    at.button(key="live_retry_btn").click().run()
    assert not at.exception and _tab_ids(at) == before
    at.slider(key="parallel_shock").set_value(-0.05).run()
    assert _tab_ids(at) == before
    retry_live_market()
