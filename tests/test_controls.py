"""Scenario bar and settings drawer: presets apply at once, table edits and drawer values survive."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from ui.components import default_inventory_df, default_receivables_df
from ui.state import apply_edits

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
    text = [m.value for m in app.markdown]
    assert sum('class="verdict"' in m for m in text) == 1
    strips = [m for m in text if 'class="summary-strip"' in m]
    assert len(strips) == 4
    assert all("$1.79M" in s and "Critical squeeze" in s and "Parallel +14%" in s for s in strips)


def test_overview_is_three_steps_and_links_to_the_plan(app):
    text = " ".join(m.value for m in app.markdown)
    order = [text.index(q) for q in ("Can we pay?", "When does it break?", "What fixes it?", "And day by day?")]
    assert order == sorted(order)
    assert "If every price rises by 12.09%" in text and "falls by 12.72%" in text
    app.button(key="goto_plan").click().run()
    assert app.session_state["tabs_main"] == "Plan" and app.session_state["tabs_plan"] == "Funding plan"


def test_unused_margin_line_shows_no_zero_card(app):
    assert "Margin financing<" not in " ".join(m.value for m in app.markdown)
    app.number_input(key="margin_line_m").set_value(2.0).run()
    assert "Margin financing<" in " ".join(m.value for m in app.markdown)
