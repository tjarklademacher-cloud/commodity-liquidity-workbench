"""Scenario bar and settings drawer: presets apply at once, table edits and drawer values survive."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from ui.components import default_inventory_df, default_receivables_df
from ui.state import apply_edits
from tests.ui_helpers import LEAVES, open_tab, page_text

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def test_preset_applies_when_picked_and_keeps_table_edits(app):
    nonce = app.session_state["editor_nonce"]
    app.session_state[f"inv_editor_{nonce}"] = {"edited_rows": {0: {"Hedged Qty": 0.0}}, "added_rows": [],
                                                "deleted_rows": []}
    app.selectbox(key="preset_name").set_value("Broad Deflation Crash (-20% All)").run()
    assert not app.exception
    assert app.session_state["parallel_shock"] == -20 and app.session_state["override_enabled"] is False
    assert app.session_state["editor_nonce"] == nonce + 1
    assert float(app.session_state["inventory_df"].loc[0, "Hedged Qty"]) == 0.0
    # Moving the slider afterwards is a scenario of its own: the preset name must not stay on screen.
    app.slider(key="parallel_shock").set_value(5).run()
    assert app.session_state["preset_name"] is None and app.session_state["shock_CC=F"] == 5


def test_sidebar_holds_only_facility_inputs(app):
    keys = {w.key for kind in ("number_input", "slider", "radio", "selectbox", "checkbox", "button")
            for w in getattr(app.sidebar, kind)}
    assert keys == {"facility_limit_m", "drawn_revolver_m", "unrestricted_cash_m", "baseline_im_m", "cap_tier",
                    "margin_line_m", "im_trigger_pct", "im_addon_pct", "revolver_rate_pct", "carry_rate_pct",
                    "carry_days", "dilution_pct"}


def test_drawer_values_survive_after_it_closes(app):
    app.button(key="open_settings").click().run()
    app.selectbox(key="report_ccy").set_value("USD")
    app.checkbox(key="winsorize").uncheck()
    app.select_slider(key="mc_sims").set_value(1000).run()
    for _ in range(3):
        app.run()
        assert app.session_state["mc_sims"] == 1000 and app.session_state["winsorize"] is False
    assert not app.exception


def test_apply_edits_handles_edits_deletions_and_new_rows():
    inv = apply_edits(default_inventory_df(), {"edited_rows": {"2": {"Physical Qty": 7.5}}})
    assert float(inv.loc[2, "Physical Qty"]) == 7.5
    ar = default_receivables_df()
    out = apply_edits(ar, {"edited_rows": {0: {"Investment Grade": False}}, "deleted_rows": [1],
                           "added_rows": [{"Buyer Name": "New buyer", "Commodity": "Cocoa", "Gross Amount ($)": 1e6,
                                           "Days Past Due": 0, "Investment Grade": True}]})
    assert len(out) == len(ar) and out.iloc[-1]["Buyer Name"] == "New buyer"
    assert ar.loc[1, "Buyer Name"] not in set(out["Buyer Name"])
    assert not out.loc[0, "Investment Grade"] and bool(out.iloc[-1]["Investment Grade"])
    assert pd.isna(out.iloc[-1]["Due In Days"])


def test_full_headline_on_overview_and_one_line_elsewhere(app):
    assert page_text(app).count('class="verdict"') == 1
    strip = next(m.value for m in app.markdown if 'class="summary-strip"' in m.value)
    assert "Out of cash" in strip and "$1.79M" not in strip  # the state once, the buffer only as the headline
    for _, leaves in LEAVES.values():
        open_tab(app, leaves[0])
        assert 'class="verdict"' not in page_text(app)
        strip = next(m.value for m in app.markdown if 'class="summary-strip"' in m.value)
        assert "$1.79M" in strip and "Out of cash" in strip and "Parallel +14%" in strip


def test_overview_is_three_steps_and_links_to_the_plan(app):
    text = " ".join(m.value for m in app.markdown)
    order = [text.index(q) for q in ("Can we pay?", "When does it break?", "What fixes it?", "And day by day?")]
    assert order == sorted(order)
    assert "If every price rises by 12.09%" in text and "falls by 12.72%" in text
    app.button(key="goto_plan").click().run()
    assert app.session_state["tabs_main"] == "Plan" and app.session_state["tabs_plan"] == "Funding plan"


def test_unused_margin_line_shows_no_zero_card(app):
    open_tab(app, "Stress sweep")
    assert "Margin financing<" not in page_text(app)
    app.number_input(key="margin_line_m").set_value(2.0).run()
    assert "Margin financing<" in " ".join(m.value for m in app.markdown)


@pytest.mark.parametrize("mode", ["legacy", "advanced"])
def test_every_tab_draws_and_only_the_open_one(app, mode):
    app.session_state["model_mode"] = mode
    for _, leaves in LEAVES.values():
        for leaf in leaves:
            open_tab(app, leaf)
            assert not app.exception and not app.error, leaf
    open_tab(app, "Stress sweep")
    assert "Physical inventory and hedge book" not in page_text(app)


def _edit(app, prefix, row, changes):
    app.session_state[f"{prefix}_{app.session_state['editor_nonce']}"] = {
        "edited_rows": {row: changes}, "added_rows": [], "deleted_rows": []}


def test_table_edits_survive_a_closed_tab(app):
    """Each editor lives in one tab. Leaving the tab folds its edits into the book, and the figures keep them."""
    open_tab(app, "Inventory")
    _edit(app, "inv_editor", 0, {"Hedged Qty": 0.0})
    app.run()
    before = app.session_state["_headline"][0]
    assert before > -1.79e6 + 1e5  # fewer gold hedges, fewer margin calls
    nonce = app.session_state["editor_nonce"]
    open_tab(app, "Overview")
    assert app.session_state["editor_nonce"] == nonce + 1
    assert float(app.session_state["inventory_df"].loc[0, "Hedged Qty"]) == 0.0
    assert app.session_state["_headline"][0] == before
    open_tab(app, "Inventory")
    app.slider(key="parallel_shock").set_value(10).run()
    assert float(app.session_state["inventory_df"].loc[0, "Hedged Qty"]) == 0.0

    open_tab(app, "Stress sweep")
    _edit(app, "margin_editor", 1, {"Stress IM multiplier": 2.0})
    open_tab(app, "Hedging")
    _edit(app, "basis_editor", 2, {"Liquidation discount (%)": 8.0})
    open_tab(app, "Receivables")
    assert float(app.session_state["margin_df"].loc[1, "Stress IM multiplier"]) == 2.0
    assert float(app.session_state["basis_df"].loc[2, "Liquidation discount (%)"]) == 8.0
    assert not app.exception


def test_widget_values_and_sub_tab_survive_a_closed_tab(app):
    open_tab(app, "Hedging")
    app.selectbox(key="hedge_scope").set_value("KC=F").run()
    open_tab(app, "Daily cash")
    app.selectbox(key="tr_paths").set_value(250).run()
    for leaf in ("Overview", "Credit", "Overview"):
        open_tab(app, leaf)
    assert app.session_state["hedge_scope"] == "KC=F" and app.session_state["tr_paths"] == 250
    assert app.session_state["tabs_plan"] == "Hedging"


def test_change_chip_shows_the_difference_to_the_previous_headline(app):
    assert "vs. previous" not in page_text(app)
    app.slider(key="parallel_shock").set_value(12).run()
    first = app.session_state["_headline"]
    assert first[1] == pytest.approx(first[0] - (-1.79e6), abs=1e4)
    assert "vs. previous" in page_text(app)
    app.run()
    assert app.session_state["_headline"] == first  # a rerun without a move keeps the chip


def test_runway_bars_always_have_the_same_segments():
    from ui.components import runway_html

    names = [("Cash", 6e6), ("Revolver headroom", 0.0)], [("Variation margin", 10e6), ("Initial margin", 0.0)]
    moved = [("Cash", 6e6), ("Revolver headroom", 3e6)], [("Variation margin", 0.0), ("Initial margin", 1e6)]
    a, b = runway_html(*names), runway_html(*moved)
    for html in (a, b):
        assert html.count('class="seg"') == 4 and html.count('<span class="gap') == 2
    assert "width:0.000%" in a


def test_case_study_frames_mark_the_first_unfunded_day():
    from ui.motion import case_frames

    days = pd.bdate_range("2022-01-03", periods=4)
    frames = case_frames(days, [80, 90, 200, 150], [0, 1e6, 9e6, 7e6], [5e6, 4e6, -4e6, 1e6],
                         lambda v: f"EUR {v / 1e6:.1f}M")
    assert frames["breach"] == 2 and frames["breach_text"].startswith("2022-01-05")
    assert frames["cash_text"][2] == "EUR -4.0M" and len(frames["dates"]) == 4
    assert case_frames(days, [1] * 4, [0] * 4, [1.0] * 4, str)["breach"] is None


def test_motion_is_token_based_and_stops_under_reduced_motion():
    import re

    css = (ROOT / "ui" / "theme.py").read_text(encoding="utf-8")
    assert "prefers-reduced-motion: reduce" in css
    assert (ROOT / "ui" / "motion.py").read_text(encoding="utf-8").count("prefers-reduced-motion: reduce") >= 3
    assert re.findall(r"(?<![\w}])\d+ms (?!linear)", css) == []


def test_wide_tables_keep_extra_columns_behind_show_details(app):
    open_tab(app, "Credit")
    before = [list(d.value.columns) for d in app.dataframe]
    assert any("Buyer" in c and "Loss given default" not in c for c in before)
    app.toggle(key="details_cr_buyers").set_value(True).run()
    assert any("Loss given default" in list(d.value.columns) for d in app.dataframe)
    headers = [h for cols in before for h in cols]
    assert all("_" not in h for h in headers) and all(h[0].isupper() for h in headers)


def test_closed_popover_never_changes_the_shocks():
    """The browser builds the popover's sliders on opening and takes their value from the last run. A run that does not
    send the value lets them start at -30% and report that as the user's choice."""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    for leaf in ("Stress sweep", "Overview"):
        open_tab(at, leaf)
        for t in ("GC=F", "SB=F"):
            slider = at.slider(key=f"shock_{t}")
            assert slider.value == 14 and slider.proto.set_value and list(slider.proto.value) == [14]
        assert at.checkbox(key="override_enabled").proto.set_value


def test_what_fixes_it_names_the_action_that_covers_every_day(app):
    text = page_text(app)
    assert "Closing the gap takes $1.79M if everything settles at once." in text
    assert "The smallest single action that also covers every day is $9.61M: raise cash" in text
    app.slider(key="parallel_shock").set_value(0).run()
    assert "Nothing to fix" in page_text(app)
