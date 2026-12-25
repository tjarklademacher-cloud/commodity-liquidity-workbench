"""Shared AppTest helpers. Only the open tab is drawn, so a test opens the tab it wants to read."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

LEAVES: dict[str, tuple[str, tuple[str, ...]]] = {
    "Collateral": ("tabs_collateral", ("Borrowing base", "Inventory", "Receivables")),
    "Stress": ("tabs_stress", ("Stress sweep", "Scenario heatmap", "Comparison", "Monte Carlo", "Replays",
                               "Case study 2022")),
    "Treasury": ("tabs_treasury", ("Daily cash", "Credit")),
    "Plan": ("tabs_plan", ("Funding plan", "Hedging")),
}


def open_tab(at: AppTest, leaf: str) -> AppTest:
    if leaf == "Overview":
        at.session_state["tabs_main"] = "Overview"
        return at.run()
    section, key = next((s, k) for s, (k, names) in LEAVES.items() if leaf in names)
    at.session_state["tabs_main"] = section
    at.session_state[key] = leaf
    return at.run()


def page_text(at: AppTest) -> str:
    """What the page says, including the help tooltip of a heading (longer explanations live there)."""
    return " ".join(f"{m.value} {m.proto.help}" for m in at.markdown)


def text_of_all_tabs(at: AppTest) -> str:
    return " ".join(page_text(open_tab(at, leaf)) for leaf in
                    ("Overview", *(n for _, names in LEAVES.values() for n in names)))
