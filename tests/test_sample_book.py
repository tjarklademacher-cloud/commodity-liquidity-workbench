"""The default book: believable, fictional, and unchanged where it is pinned."""

import re
from pathlib import Path

import pandas as pd
import pytest

from core.advanced_schemas import CashflowSettings
from core.cashflow_engine import collection_schedule
from core.credit_risk import counterparty_exposure_table
from core.margin_engine import default_margin_settings
from core.schemas import DEFAULT_INVENTORY_POSITIONS, DEFAULT_RECEIVABLES, REQUIRED_TICKERS, FacilityTerms, ReceivableItem
from core.treasury_analytics import TreasurySettings, build_book, run_book_scenario

ROOT = Path(__file__).resolve().parent.parent


def test_receivables_are_mostly_current_and_total_is_unchanged():
    assert sum(r.gross_amount for r in DEFAULT_RECEIVABLES) == pytest.approx(83.0e6)
    current = [r for r in DEFAULT_RECEIVABLES if r.days_past_due == 0]
    late = [r for r in DEFAULT_RECEIVABLES if 1 <= r.days_past_due <= 30]
    old = [r for r in DEFAULT_RECEIVABLES if r.days_past_due > 90]
    assert (len(current), len(late), len(old)) == (5, 2, 1)
    due = [r.due_in_days for r in current]
    assert len(set(due)) == len(due) and all(d is not None for d in due)


def test_overdue_is_fourteen_point_seven_million():
    """8.5 (8 days late) + 3.8 (17 days late) + 2.4 (104 days late) = 14.7 of 83.0."""
    terms = FacilityTerms()
    book = build_book(DEFAULT_INVENTORY_POSITIONS, DEFAULT_RECEIVABLES, terms, default_margin_settings(),
                      TreasurySettings())
    exp = {i.counterparty_id: i.amount for i in book.invoices}
    overdue = {i.counterparty_id: i.amount if i.days_past_due > 0 else 0.0 for i in book.invoices}
    table = counterparty_exposure_table(book.counterparties, exp, overdue, 365.0)
    assert table["overdue"].sum() == pytest.approx(14.7e6)
    assert [i.due_in_days for i in book.invoices] == [12, 26, 0, 41, 19, 33, 0, 0]


def test_collections_are_spread_over_several_days(market):
    ts = TreasurySettings(horizon_days=30)
    run = run_book_scenario(DEFAULT_INVENTORY_POSITIONS, DEFAULT_RECEIVABLES, market.snapshot, FacilityTerms(),
                            default_margin_settings(), ts, {t: 0.0 for t in REQUIRED_TICKERS})
    drop = -pd.Series(run.ledger["receivables"][0]).diff().fillna(0.0)
    days = drop[drop > 1.0]
    assert len(days) >= 4 and days.max() <= 28.0e6 + 1
    assert run.reconciliation_residual < 1e-4


def test_due_date_overrides_the_global_term_and_missing_keeps_the_old_rule():
    """Day 0 is Friday 2026-11-20, so 12 calendar days is Wednesday 2 December, the 8th business day.
    No due date -> the global 20 days. Overdue -> the overdue delay, whatever the due date says."""
    cf = CashflowSettings(horizon_days=20, invoice_terms_days=20, overdue_collection_delay_days=3)

    def item(**kw):
        return ReceivableItem(buyer_name="A", commodity="Cocoa", gross_amount=1.0, is_investment_grade=True, **kw)

    rows = [item(days_past_due=0, due_in_days=12), item(days_past_due=0), item(days_past_due=5, due_in_days=12)]
    assert collection_schedule(rows, FacilityTerms(), cf) == [8, 20, 3]
    old = {"buyer_name": "A", "commodity": "Cocoa", "gross_amount": 1.0, "days_past_due": 0,
           "is_investment_grade": True}
    assert ReceivableItem.model_validate(old).due_in_days is None


def test_no_real_companies_in_the_app():
    real = re.compile(r"Barry|Callebaut|Cargill|Olam", re.I)
    for path in [ROOT / "app.py", *(ROOT / "core").glob("*.py"), *(ROOT / "ui").glob("*.py")]:
        assert not real.search(path.read_text(encoding="utf-8")), path.name
    assert all(r.buyer_name.startswith("Example ") for r in DEFAULT_RECEIVABLES)


def test_contracts_are_whole_with_the_difference_explained(snapshot):
    from ui.components import _inventory_calc_columns, contract_rounding_text, default_inventory_df
    from core.schemas import COMMODITY_SPECS

    df = default_inventory_df()
    contracts = _inventory_calc_columns(df, snapshot, COMMODITY_SPECS)["Contracts"]
    assert all(float(c).is_integer() for c in contracts)
    assert "Lumber: 698.2 exact, whole contracts hedge" in contract_rounding_text(df)
