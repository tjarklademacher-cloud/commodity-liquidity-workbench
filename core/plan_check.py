"""Second check for the contingency funding plan: does each action also cover the daily engine's peak?

`core/contingency.py` sizes every action so the static stress buffer returns to zero. The daily treasury
engine asks a different question: with drawing delays, whole-contract initial margin and the order of each
day's payments, is cash ever short? This module applies each sized action to the inputs of the daily engine,
reports what is still unfunded, and finds the size that leaves no unfunded day.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from core.advanced_schemas import MarginSettings
from core.liquidity_metrics import deterministic_summary
from core.schemas import ContingencyPlan, FacilityTerms, FundingAction, InventoryPosition, MarketQuote, ReceivableItem
from core.treasury_analytics import TreasurySettings, run_book_scenario

COVERED_TOL = 1.0          # USD; below this a gap counts as closed
MAX_SIZING_STEPS = 12
LARGE_SIZE = 1e9           # an action that cannot help at this size cannot help at any realistic size

_TERM_FIELD = {"cash": "unrestricted_cash", "margin_line": "margin_line_limit", "facility": "facility_limit"}


def _scaled(positions: Sequence[InventoryPosition], keep: float) -> list[InventoryPosition]:
    return [InventoryPosition(ticker=p.ticker, physical_qty=p.physical_qty, hedged_qty=p.hedged_qty * keep)
            for p in positions]


def _size_by_steps(gap_at: Callable[[float], float], start: float, first_gap: float) -> float | None:
    """Grow the size by the remaining gap until the gap closes. None if no size closes it."""
    if gap_at(LARGE_SIZE) > COVERED_TOL:
        return None
    size, gap = start, first_gap
    for _ in range(MAX_SIZING_STEPS):
        if gap <= COVERED_TOL:
            return size
        size += gap
        gap = gap_at(size)
    return size if gap <= COVERED_TOL else None


def check_plan_against_daily_engine(
    plan: ContingencyPlan,
    positions: Sequence[InventoryPosition],
    receivables: Sequence[ReceivableItem],
    market_snapshot: Mapping[str, MarketQuote],
    terms: FacilityTerms,
    margin: MarginSettings,
    settings: TreasurySettings,
) -> ContingencyPlan:
    """Return the plan with the daily peak and, per action, the gap left and the size that covers the peak."""
    hedged_value = sum(p.hedged_qty * market_snapshot[p.ticker].spot_price for p in positions)

    def peak(pos: Sequence[InventoryPosition], t: FacilityTerms, ts: TreasurySettings = settings) -> float:
        run = run_book_scenario(pos, receivables, market_snapshot, t, margin, ts, plan.target_shocks)
        return float(deterministic_summary(run)["peak_funding"])

    def gap_for(key: str, size: float) -> float:
        if key == "hedges":
            keep = 1.0 - (size / hedged_value if hedged_value > 0 else 0.0)
            return peak(_scaled(positions, min(1.0, max(0.0, keep))), terms)
        field = _TERM_FIELD[key]
        return peak(positions, FacilityTerms.model_validate({**terms.model_dump(), field: getattr(terms, field) + size}))

    base = peak(positions, terms)
    same_day = base
    if base > COVERED_TOL and settings.drawdown_delay_days > 0:
        same_day = peak(positions, terms, TreasurySettings.model_validate(
            {**settings.model_dump(), "drawdown_delay_days": 0}))
    checked: list[FundingAction] = []
    for a in plan.actions:
        size = a.required_usd if a.feasible and a.required_usd is not None else 0.0
        gap = gap_for(a.key, size) if size > 0 else base
        if gap <= COVERED_TOL:
            both: float | None = size
        elif a.key == "hedges":
            both = None
            if gap_for(a.key, hedged_value) <= COVERED_TOL:
                lo, hi = int(100 * size / hedged_value), 100     # whole percentage points of the hedge book
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if gap_for(a.key, hedged_value * mid / 100) <= COVERED_TOL:
                        hi = mid
                    else:
                        lo = mid
                both = hedged_value * hi / 100
        else:
            both = _size_by_steps(lambda s, k=a.key: gap_for(k, s), size, gap)
        checked.append(FundingAction.model_validate({
            **a.model_dump(), "daily_gap_left_usd": gap if gap > COVERED_TOL else 0.0,
            "covers_daily": gap <= COVERED_TOL, "size_covering_both_usd": both}))
    # Actions that pass both checks first, then those that pass the static check only; the order is otherwise kept.
    checked.sort(key=lambda a: (not (a.feasible and a.covers_daily), not a.feasible))
    return ContingencyPlan.model_validate({
        **plan.model_dump(), "actions": [a.model_dump() for a in checked],
        "daily_peak_usd": base, "daily_horizon_days": settings.horizon_days,
        "daily_draw_delay_days": settings.drawdown_delay_days, "daily_peak_same_day_draw_usd": same_day})
