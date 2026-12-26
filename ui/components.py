"""Reusable Streamlit presentation pieces: header, verdict, KPI rows, panels, validated editors, exports."""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from core.data_feed import file_stamp
from core.haircuts import compute_inventory_valuation
from core.schemas import (
    COMMODITY_SPECS,
    DEFAULT_INVENTORY_POSITIONS,
    DEFAULT_RECEIVABLES,
    BorrowingBaseResult,
    CommoditySpec,
    InventoryPosition,
    MarketLoadResult,
    MarketQuote,
    ReceivableItem,
    StressScenarioResult,
)
from core.stress_engine import build_bb_certificate_csv, build_bb_certificate_json
from ui.motion import counting_number
from ui.state import apply_edits
from ui.theme import (
    AUTHOR,
    COLORS,
    HOUSE_NAME,
    RUNWAY_SOURCES,
    RUNWAY_USES,
    STATUS,
    display_currency,
    MINUS,
    fmt_millions,
    fmt_number,
    fmt_pct,
    fmt_shock,
    fmt_signed_millions,
    money_divisor,
    money_unit,
    regime_label,
    regime_status,
)

INVENTORY_EDITABLE = ["Physical Qty", "Hedged Qty"]
INVENTORY_CALC = ["Spot", "30d Vol", "Hedge %", "Adv Rate", "GMV", "Eligible", "Contracts", "Price Source"]
AR_COLUMNS = ["Buyer Name", "Commodity", "Gross Amount ($)", "Due In Days", "Days Past Due", "Investment Grade"]


def default_inventory_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Ticker": p.ticker,
                "Commodity": COMMODITY_SPECS[p.ticker].name,
                "Unit": COMMODITY_SPECS[p.ticker].unit,
                "Physical Qty": p.physical_qty,
                "Hedged Qty": p.hedged_qty,
            }
            for p in DEFAULT_INVENTORY_POSITIONS
        ]
    )


def default_receivables_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Buyer Name": r.buyer_name,
                "Commodity": r.commodity,
                "Gross Amount ($)": r.gross_amount,
                "Due In Days": r.due_in_days,
                "Days Past Due": r.days_past_due,
                "Investment Grade": r.is_investment_grade,
            }
            for r in DEFAULT_RECEIVABLES
        ]
    ).astype({"Due In Days": "Float64"})


def _py(value: Any) -> Any:
    """Convert pandas/numpy scalars to plain Python, mapping missing values to None."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return value
    return value.item() if hasattr(value, "item") else value


def _html(markup: str) -> str:
    """Collapse indented HTML so Markdown never mistakes it for a code block."""
    return " ".join(line.strip() for line in markup.splitlines() if line.strip())


def _status_badge(text: str, status: str, css_class: str = "badge") -> str:
    return f'<span class="{css_class}" style="color:{STATUS[status][0]};">{html.escape(text)}</span>'


_SENTENCE_END = re.compile(r"(?<!vs)(?<=[.?!]) (?=[A-Z0-9\u2212+])")


def split_lead(text: str) -> tuple[str, str]:
    """First sentence and the rest. Only the first one stays on the page; the rest opens on request."""
    parts = _SENTENCE_END.split(text.strip(), maxsplit=1)
    return parts[0], parts[1] if len(parts) > 1 else ""


def _tooltip(text: str) -> str | None:
    """Plain text for a Markdown tooltip: a "$" pair would start a formula."""
    return text.replace("$", "\\$") or None


def render_header(data_status: tuple[str, str]) -> None:
    """Page title and where the prices come from."""
    status_label, status = data_status
    dot_color = STATUS[status][0] if status != "neutral" else COLORS["muted"]
    st.markdown(
        '<div class="app-header"><div class="title">Commodity Liquidity Workbench</div>'
        f'<div class="chip"><span class="dot" style="background:{dot_color};"></span>{html.escape(status_label)}</div>'
        "</div>", unsafe_allow_html=True)


def render_scenario_state(slot: Any, regime: Any, scenario: str, short: str, net_buffer: float | None = None) -> None:
    """State of the active scenario, at the end of the scenario bar: the only place that names it on a page.

    Overview prints the buffer as its headline; every other section passes `net_buffer` to carry it here.
    """
    color, _ = STATUS[regime_status(regime)]
    figure = f'<span class="num">{fmt_signed_millions(net_buffer)}</span>' if net_buffer is not None else ""
    note = f"Net liquidity buffer, {short}" if net_buffer is not None else short
    slot.markdown(f'<div class="summary-strip" role="status" title="{html.escape(scenario)}"><div class="state" '
                  f'style="color:{color};">{figure}<span class="dot" style="background:{color};"></span>'
                  f'{html.escape(regime_label(regime))}</div><div class="k">{html.escape(note)}</div></div>',
                  unsafe_allow_html=True)


def render_footer(meta: Sequence[tuple[str, str]]) -> None:
    items = "".join(f"<span>{html.escape(k)} <b>{html.escape(v)}</b></span>" for k, v in meta)
    st.markdown(f'<div class="page-footer"><div class="meta">{items}</div><div>{html.escape(HOUSE_NAME)} is an '
                'illustrative book; positions, receivables and facility terms are not real.</div></div>',
                unsafe_allow_html=True)


MAX_FIGURES = 4


def _folded_figure_html(card: dict[str, Any]) -> str:
    """The same figure as a row under "More figures". A state keeps its colour and its name there."""
    color = STATUS[card["status"]][0] if card.get("status") and card.get("status_text") else ""
    flag = f'<span style="color:{color};font-weight:600;">{html.escape(card["status_text"])}.</span> ' if color else ""
    tint = f' style="color:{color};"' if color else ""
    return (f'<div class="audit-row"><span class="k">{html.escape(card["label"])}<small>{flag}{card.get("context") or ""}'
            f'</small></span><span class="v"{tint}>{html.escape(card["value"])}</span></div>')


def _figure_html(card: dict[str, Any]) -> str:
    """One figure: label, number, short note. A state colours the number and is named in the note."""
    status = card.get("status")
    color = STATUS[status][0] if status and card.get("status_text") else ""
    flag = (f'<span class="flag" style="color:{color};">{html.escape(card["status_text"])}.</span> ' if color else "")
    # An amount never breaks between its sign and its currency.
    text = re.sub(rf"([{MINUS}+][^\s\d]+[\d.,]+M?)", r'<span class="nowrap">\1</span>', card.get("context") or "")
    context = f'<div class="context">{flag}{text}</div>' if text or flag else ""
    tint = f' style="color:{color};"' if color else ""
    return (f'<div class="figure"><div class="label">{html.escape(card["label"])}</div>'
            f'<div class="value"{tint}>{html.escape(card["value"])}</div>{context}</div>')


def _runway_track(label: str, total: float, segments: Sequence[tuple[str, float]], palette: Sequence[str],
                  scale: float, gap: float = 0.0, gap_kind: str = "short") -> str:
    """One bar of the liquidity runway plus its key. Every segment is drawn, with width 0 if empty, so that the
    elements persist and glide to their next width. The key names only what is there."""
    parts = [(name, amount, palette[i % len(palette)]) for i, (name, amount) in enumerate(segments)]
    bars = "".join(f'<span class="seg" style="width:{amount / scale * 100:.3f}%;background:{color};"></span>'
                   for _, amount, color in parts)
    bars += f'<span class="gap {gap_kind}" style="width:{gap / scale * 100:.3f}%;"></span>'
    keys = "".join(f'<span class="key"><i style="background:{color};"></i>{html.escape(name)} '
                   f"<b>{fmt_millions(amount)}</b></span>" for name, amount, color in parts if amount > 0)
    if gap > 0:
        keys += (f'<span class="key"><i class="{gap_kind}"></i>{"Short" if gap_kind == "short" else "Left"} '
                 f"<b>{fmt_millions(gap)}</b></span>")
    return (f'<div class="track"><div class="track-head"><span>{html.escape(label)}</span>'
            f'<b>{fmt_millions(total)}</b></div><div class="bar">{bars}</div>'
            f'<div class="keys">{keys}</div></div>')


def runway_html(sources: Sequence[tuple[str, float]], uses: Sequence[tuple[str, float]]) -> str:
    """Liquidity runway: available cash above, cash calls below, on one scale. The difference is the buffer.

    Amounts are USD. The gap is drawn on the shorter bar: a shortfall on the available bar, a surplus on the calls
    bar.
    """
    src, use = [(n, max(v, 0.0)) for n, v in sources], [(n, max(v, 0.0)) for n, v in uses]
    total_src, total_use = sum(v for _, v in src), sum(v for _, v in use)
    scale = max(total_src, total_use)
    if scale <= 0:
        return ""
    gap = total_src - total_use
    return ('<div class="runway">'
            + _runway_track("Available", total_src, src, RUNWAY_SOURCES, scale, max(-gap, 0.0), "short")
            + _runway_track("Cash calls", total_use, use, RUNWAY_USES, scale, max(gap, 0.0), "left")
            + "</div>")


def track_change(net_buffer: float) -> float | None:
    """Difference to the previous headline. It stays on screen until the headline moves again."""
    ss = st.session_state
    last = ss.get("_headline")
    if last is None:
        ss["_headline"] = (net_buffer, None)
    elif abs(net_buffer - last[0]) >= 5000:
        ss["_headline"] = (net_buffer, net_buffer - last[0])
    return ss["_headline"][1]


def render_verdict(primary: dict[str, Any], sources: Sequence[tuple[str, float]],
                   uses: Sequence[tuple[str, float]], change: float | None = None) -> None:
    """Liquidity verdict: the headline buffer, its reason, and the bars that produce it. The state itself is named once,
    in the scenario bar; here it colours a negative number.

    `primary` keys: label, amount (USD), context (trusted HTML built by the app), status and status_text.
    """
    color = STATUS["breach"][0] if primary["amount"] < 0 else COLORS["text"]
    text = fmt_signed_millions(primary["amount"])
    chip = f'<div class="change">{fmt_signed_millions(change)} vs. previous</div>' if change is not None else ""
    with st.container(key="hero"):
        left, right = st.columns([1, 1.45], gap="large", vertical_alignment="center")
        with left:
            st.markdown(
                f'<div class="verdict"><div class="eyebrow" aria-hidden="true">{html.escape(primary["label"])}</div>'
                f'<div class="sr-only">{html.escape(primary["label"])} <div class="value">{text}</div> '
                f'{html.escape(primary["status_text"])}</div></div>', unsafe_allow_html=True)
            counting_number(text, primary["amount"] / money_divisor(), display_currency().symbol,
                            fmt_signed_millions(-1e6)[0], color=color, key="hero_number")
            st.markdown(f'{chip}<div class="context">{primary["context"]}</div>', unsafe_allow_html=True)
        with right:
            st.markdown(runway_html(sources, uses), unsafe_allow_html=True)


def render_kpi_row(cards: Sequence[dict[str, Any]]) -> None:
    """Figures in one unboxed row, the most important first. From the fifth on they fold into "More figures"."""
    shown, rest = cards[:MAX_FIGURES], cards[MAX_FIGURES:]
    body = "".join(_figure_html(c) for c in shown)
    more = ""
    if rest:
        rows = "".join(_folded_figure_html(c) for c in rest)
        more = f'<details class="more"><summary>More figures</summary>{rows}</details>'
    st.markdown(f'<div class="figures"><div class="figure-row n{len(shown)}">{body}</div>{more}</div>',
                unsafe_allow_html=True)


def section_head(title: str, subtitle: str = "") -> None:
    """Heading with at most one sentence below it. Further sentences move into the help tooltip."""
    lead, rest = split_lead(subtitle)
    sub = f'<div class="sub">{html.escape(lead)}</div>' if lead else ""
    st.markdown(f'<div class="section-head"><div class="title">{html.escape(title)}</div>{sub}</div>',
                unsafe_allow_html=True, help=_tooltip(rest))


# How a table column prints its values. Money comes in as USD and is shown in reporting-currency millions.
_CELL_FORMATS: dict[str, Callable[[Any], str]] = {
    "money": lambda v: fmt_number(v / money_divisor()),
    "signed": lambda v: fmt_number(v / money_divisor(), signed=True),
    "eur": lambda v: fmt_number(v / 1e6),
    "share": lambda v: fmt_pct(v, 1),
    "ratio": lambda v: fmt_pct(v, 0),
    "pct": fmt_pct,
    "shock": fmt_shock,
    "shock1": lambda v: fmt_shock(v, 1),
    "shock2": lambda v: fmt_shock(v, 2),
    "int": lambda v: fmt_number(v, 0),
    "n2": fmt_number,
    "n3": lambda v: fmt_number(v, 3),
    "n4": lambda v: fmt_number(v, 4),
}


@dataclass(frozen=True)
class Col:
    """One table column: source field, header, and a `_CELL_FORMATS` kind (text when empty)."""

    field: str
    label: str
    kind: str = ""
    unit: bool = True
    width: str | None = None

    @property
    def header(self) -> str:
        if not self.unit:
            return self.label
        unit = {"money": f" ({money_unit()})", "signed": f" ({money_unit()})", "eur": " (EUR M)"}.get(self.kind, "")
        return self.label + unit


def show_table(df: pd.DataFrame, cols: Sequence[Col], *, details: Sequence[Col] = (), key: str | None = None,
               height: int | str = "auto", strong_rows: Sequence[int] = (), units: bool = True) -> None:
    """Read-only table in the app's number style. Cells without a value read "n/a".

    `details` are columns that would not fit beside the important ones at 1440 px; a "Show details" switch adds
    them. `units=False` leaves the unit out of the headers when the panel text already states it.
    """
    if details and st.toggle("Show details", key=f"details_{key}"):
        cols = [*cols, *details]
    if not units:
        cols = [replace(c, unit=False) for c in cols]
    view = pd.DataFrame({c.header: df[c.field].to_numpy() for c in cols})
    for c in cols:
        if c.kind:
            view = view.assign(**{c.header: pd.to_numeric(view[c.header])})
        else:
            view = view.assign(**{c.header: view[c.header].astype("object").where(view[c.header].notna(), "n/a")})
    styled = view.style.format({c.header: _CELL_FORMATS[c.kind] for c in cols if c.kind}, na_rep="n/a")
    if strong_rows:
        styled = styled.apply(lambda r: ["font-weight: 600" if r.name in strong_rows else ""] * len(r), axis=1)
    st.dataframe(styled, width="stretch", height=height, hide_index=True, placeholder="n/a",
                 column_config={c.header: st.column_config.Column(width=c.width) for c in cols if c.width})


def step_head(number: int | None, question: str, answer: str = "", note: str = "") -> None:
    """One step of the Overview story: a question and, if there is one, its answer in a sentence."""
    sub = f'<div class="answer">{html.escape(answer)}</div>' if answer else ""
    n = f'<span class="n">{number}</span>' if number else ""
    st.markdown(f'<div class="step-head{" first" if number == 1 else ""}"><h2>{n}{html.escape(question)}</h2>{sub}</div>',
                unsafe_allow_html=True, help=_tooltip(note))


def provenance_note(text: str) -> None:
    """Method or source note. One sentence stays visible; a longer note opens on request."""
    lead, rest = split_lead(text)
    if len(rest) < 60:
        st.markdown(f'<div class="provenance">{html.escape(text)}</div>', unsafe_allow_html=True)
        return
    st.markdown(f'<details class="note"><summary>{html.escape(lead)} <span class="cue">Read more</span></summary>'
                f"{html.escape(rest)}</details>", unsafe_allow_html=True)


def _dismiss_intro() -> None:
    st.session_state["intro_dismissed"] = True


def render_intro() -> None:
    """First-visit hint in one slim row. Hidden for the session once dismissed."""
    if st.session_state.get("intro_dismissed"):
        return
    with st.container(key="hint", horizontal=True, vertical_alignment="center", gap="small"):
        st.markdown('<div class="hint-text">Can a fully hedged merchant still run out of cash? '
                    'Move the price shock above and watch the bars.</div>', unsafe_allow_html=True, width="content")
        st.button("Dismiss", key="intro_dismiss_btn", on_click=_dismiss_intro, type="tertiary")


@st.dialog("Guide", position="right", width="medium")
def methodology_drawer() -> None:
    """Commercial brief: the problem and what each module measures."""
    st.markdown(
        """
**The problem.** A merchant holding physical metals, lumber and softs (cocoa, coffee, sugar) sells futures against them. In a
rally the inventory gains value on paper, but the short futures lose money in cash, every day, through
variation margin. Exchanges also raise initial margin when volatility jumps. The inventory gain only
turns into cash when the goods are sold, or as extra availability under the asset-based loan. That
availability is limited by haircuts, buyer concentration caps and the facility ceiling. A fully hedged
and solvent book can therefore run short of cash. In a sell-off the cash flows reverse: margin flows
back in, but the borrowing base shrinks and the lender can demand a deficiency paydown.

**Net liquidity buffer**, the number used throughout: unrestricted cash + revolver headroom + margin
inflows, minus margin calls, initial margin step-up, any borrowing base deficiency cure and, if set in the
sidebar, interest and carry due within the chosen horizon. Below zero the desk cannot meet its cash calls.

**Who uses it.** Treasury, trading and risk teams at a physical merchant deciding how much cash, margin
funding and facility headroom to hold, and when to act. Lenders and credit committees use the same view.

**Overview.** Three questions: can we pay in this scenario, at which price move does the book break, and what
fixes it. A last block repeats the scenario day by day.

**Collateral**

- **Borrowing base:** from gross collateral to the certified base, with CSV and JSON certificate export.
- **Inventory:** the hedged stock and its volatility- and hedge-adjusted haircuts.
- **Receivables:** aging, advance rates and a single-buyer cap solved as a fixed point.

**Stress**

- **Stress sweep:** parallel shocks from −20% to +20%, where margin calls exhaust liquidity and where the base
  falls below the drawn balance.
- **Scenario heatmap:** metals and softs shocked independently on a 17 × 17 grid.
- **Comparison:** baseline, active scenario and a saved alternative side by side, and which input moves the
  buffer most.
- **Monte Carlo:** correlated price paths over 1 to 20 trading days, starting from today's prices. The percentile
  buffers are levels: how much is left in a bad week. The liquidity runway records when each path first runs short.
- **Replays:** today's book run through the loaded price history, or through observed futures prices from the
  Covid-19 crash, the 2021 Brazil frost, the 2022 Russia-Ukraine shock and the 2024 cocoa squeeze.
- **Case study 2022:** observed Dutch gas prices from the 2022 crisis run through a hypothetical hedged gas merchant.

**Treasury**

- **Daily cash:** the active scenario day by day, with margin, collections, revolver draws and repayments.
  Liquidity-at-Risk, used only here, measures how far liquidity falls.
- **Credit:** exposure and expected credit loss by buyer, and what delays, downgrades and defaults do to cash.

**Plan**

- **Funding plan:** the moves that break the book (reverse stress test), early-warning triggers, and the size of
  each remedial action that restores a zero buffer.
- **Hedging:** hedge ratios from 0% to 100%, and the trade-off between margin calls in a rally and unprotected
  inventory value in a fall.

*Assumptions:* quantities, receivables and the drawn balance are held fixed; haircuts use the current
30-day realized volatility; margin is settled in cash on the shock day.
        """
    )


def regime_explanation_text(stress: StressScenarioResult) -> str:
    """Plain-language diagnosis of the active regime, in the reporting currency (mirrors the core classifier)."""
    regime = str(stress.regime)
    if regime == "CRITICAL_SQUEEZE":
        return (f"Cash calls exceed available liquidity by {fmt_millions(-stress.net_liquidity_buffer)}: margin and "
                "cure obligations cannot be funded from cash, revolver headroom and any margin line.")
    if regime == "MARGIN_TRAP_WARNING":
        covered = min(stress.margin_line_draw, stress.vm_outflow)
        uncovered = stress.vm_outflow - covered
        line = f" after {fmt_millions(covered)} from the margin line" if covered > 0 else ""
        return (f"Futures variation margin of {fmt_millions(uncovered)}{line} outpaces the "
                f"{fmt_millions(max(0.0, stress.headroom_change))} of new revolver headroom: the inventory gain is "
                "held back by haircuts, caps and the facility ceiling while hedges drain cash.")
    if regime == "BB_DEFICIENCY_WARNING":
        return (f"The borrowing base has fallen below the drawn balance: a {fmt_millions(stress.bb_deficiency_cure)} "
                "deficiency cure is due, partly offset by futures margin inflows.")
    return "Liquid resources cover all margin and cure obligations; no deficiency and no margin trap."


def render_author_panel() -> None:
    """Compact 'built by' block for the bottom of the settings drawer."""
    st.markdown(
        f'<div class="side-section">About</div><div class="author"><div class="name">{html.escape(AUTHOR["name"])}'
        f'</div><div>{html.escape(AUTHOR["bio"])}</div><div style="margin-top:6px;">'
        f'<a href="{AUTHOR["github"]}" target="_blank">GitHub</a> · '
        f'<a href="{AUTHOR["repo"]}" target="_blank">Source code</a></div>'
        f'<div style="margin-top:6px;color:{COLORS["muted"]};">{html.escape(HOUSE_NAME)} is an illustrative book; '
        "positions, receivables and facility terms are not real.</div></div>",
        unsafe_allow_html=True,
    )


def action_checks(action: Any) -> tuple[tuple[str, str], tuple[str, str] | None]:
    """The two separate checks of a funding action as (text, status). The second is None if it was not run."""
    static = ("Covered", "healthy") if action.feasible else ("Not covered", "neutral")
    if action.covers_daily is None:
        return static, None
    if action.covers_daily:
        return static, ("Covered", "healthy")
    return static, (f"Short by {fmt_millions(action.daily_gap_left_usd)}", "caution")


def action_need_text(action: Any) -> str:
    """Short form of `action_both_text` for the row itself, so a size that is too small is not read as the answer."""
    if action.covers_daily is None or action.covers_daily:
        return ""
    if action.size_covering_both_usd is None:
        return "No size is enough"
    return f"Needs {fmt_millions(action.size_covering_both_usd)}"


def action_both_text(action: Any, draw_delay_days: int | None) -> str:
    """What it takes for this action alone to pass both checks."""
    if action.covers_daily is None or action.covers_daily:
        return ""
    if action.size_covering_both_usd is not None:
        what = "of hedged notional removed" if action.key == "hedges" else "on its own"
        return f"Size that covers both checks {what}: {fmt_millions(action.size_covering_both_usd)}."
    late = (f" The daily engine draws the revolver first, and that cash arrives {draw_delay_days} business "
            f"{'day' if draw_delay_days == 1 else 'days'} later." if draw_delay_days else "")
    return "No size of this action covers the daily peak on its own." + late


def render_action_list(actions: Sequence[Any], draw_delay_days: int | None = None) -> None:
    """Ranked remedial actions, one aligned row each: name, size and both checks. How and trade-off open below."""
    rows = []
    for i, a in enumerate(actions, start=1):
        size = fmt_millions(a.required_usd) if a.required_usd is not None else "No size"
        static, daily = action_checks(a)
        need = action_need_text(a)
        cells = "".join(
            f'<span class="check"><span class="what">{what}: </span>'
            f"{_status_badge(*check) if check else 'Not tested'}{note}</span>"
            for what, check, note in (("Static gap", static, ""),
                                      ("Daily peak", daily, f'<span class="need">{need}</span>' if need else "")))
        both = action_both_text(a, draw_delay_days)
        cap = (f" Can contribute up to {fmt_millions(a.capacity_usd)}." if a.capacity_usd is not None
               and not a.feasible else "")
        rows.append(
            f'<details><summary class="cells"><span class="arrow" aria-hidden="true">\u203a</span>'
            f'<span class="name">{i}. {html.escape(a.label)}</span><span class="amount">{size}</span>{cells}</summary>'
            f'<div class="body"><div>{html.escape(a.detail)}{html.escape(cap)} {html.escape(both)}</div>'
            f"<div>Trade-off: {html.escape(a.side_effect)}</div></div></details>"
        )
    head = ('<div class="cells head"><span></span><span>Action</span><span class="amount">Amount</span>'
            "<span>Static gap</span><span>Daily peak</span></div>")
    st.markdown(f'<div class="actions">{head}{"".join(rows)}</div>', unsafe_allow_html=True)


def render_trigger_list(triggers: Sequence[Any], label_fn: Any) -> None:
    rows = "".join(
        f'<div class="trigger"><span class="num">{fmt_shock(t.shock_pct, 2)}</span>'
        f'<span class="what"><b>{html.escape(label_fn(t.regime))}</b>{html.escape(t.description)}</span></div>'
        for t in triggers
    )
    st.markdown(f"<div>{rows}</div>", unsafe_allow_html=True)


def render_briefing(items: Sequence[str]) -> None:
    """Findings (trusted HTML) as plain sentences in columns."""
    rows = "".join(f'<div class="briefing-item">{text}</div>' for text in items)
    st.markdown(f'<div class="briefing">{rows}</div>', unsafe_allow_html=True)


def render_audit_rows(rows: Sequence[tuple[str, str, bool]]) -> None:
    """Label/value rows. Each row: (label, trusted_html_value, is_text). Numbers use tabular figures."""
    body = "".join(
        f'<div class="audit-row"><span class="k">{html.escape(k)}</span>'
        f'<span class="v{" text" if is_text else ""}">{v}</span></div>'
        for k, v, is_text in rows
    )
    st.markdown(f"<div>{body}</div>", unsafe_allow_html=True)


def _inventory_calc_columns(
    qty_df: pd.DataFrame, snapshot: Mapping[str, MarketQuote], specs: Mapping[str, CommoditySpec]
) -> pd.DataFrame:
    rows = []
    for _, row in qty_df.iterrows():
        ticker = row["Ticker"]
        quote = snapshot[ticker]
        calc = {
            "Spot": quote.spot_price,
            "30d Vol": quote.realized_vol_30d * 100,
            "Hedge %": float("nan"),
            "Adv Rate": float("nan"),
            "GMV": float("nan"),
            "Eligible": float("nan"),
            "Contracts": float("nan"),
        }
        try:
            pos = InventoryPosition.model_validate(
                {"ticker": ticker, "physical_qty": _py(row["Physical Qty"]), "hedged_qty": _py(row["Hedged Qty"])}
            )
        except ValidationError:
            pos = None
        if pos is not None:
            v = compute_inventory_valuation(pos, quote, specs[ticker])
            calc.update(
                {
                    "Hedge %": v.hedge_ratio * 100,
                    "Adv Rate": v.advance_rate * 100,
                    "GMV": v.gross_market_value,
                    "Eligible": v.eligible_collateral,
                    "Contracts": float(round(v.futures_contracts)),
                }
            )
        rows.append(calc)
    return pd.DataFrame(rows, index=qty_df.index)


def contract_rounding_text(qty_df: pd.DataFrame, specs: Mapping[str, CommoditySpec] = COMMODITY_SPECS) -> str:
    """Tooltip: whole contracts, and what rounding leaves out for each commodity."""
    parts = []
    for _, row in qty_df.iterrows():
        spec, qty = specs[row["Ticker"]], _py(row["Hedged Qty"])
        if not isinstance(qty, (int, float)) or qty <= 0:
            continue
        exact = qty / spec.contract_multiplier
        diff = (round(exact) - exact) * spec.contract_multiplier
        if abs(diff) >= 0.5:
            parts.append(f"{spec.name}: {exact:,.1f} exact, whole contracts hedge {abs(diff):,.0f} {spec.unit} "
                         f"{'more' if diff > 0 else 'less'}")
    return ("Exchanges trade whole contracts, so the count is rounded to the nearest one. "
            + ("; ".join(parts) + "." if parts else "No rounding difference with these quantities."))


def inventory_editor(
    baseline_df: pd.DataFrame,
    snapshot: Mapping[str, MarketQuote],
    nonce: int,
    specs: Mapping[str, CommoditySpec] = COMMODITY_SPECS,
    price_sources: Mapping[str, str] | None = None,
    default_source: str = "",
) -> None:
    """Fixed-row inventory editor. Values are read back through `parse_inventory`."""
    key = f"inv_editor_{nonce}"
    pending = apply_edits(baseline_df, st.session_state.get(key) or {})
    calc = _inventory_calc_columns(pending, snapshot, specs)
    calc["Price Source"] = [(price_sources or {}).get(t, default_source) for t in baseline_df["Ticker"]]
    calc[["GMV", "Eligible"]] = calc[["GMV", "Eligible"]].round(0)   # whole dollars; the model keeps the exact values
    display_df = pd.concat([baseline_df, calc], axis=1)
    st.data_editor(
        display_df,
        key=key,
        width="stretch",
        num_rows="fixed",
        hide_index=True,
        disabled=["Ticker", "Commodity", "Unit", *INVENTORY_CALC],
        column_config={
            "Physical Qty": st.column_config.NumberColumn("Physical qty", min_value=0.0, format="localized"),
            "Hedged Qty": st.column_config.NumberColumn("Hedged qty", min_value=0.0, format="localized"),
            "Spot": st.column_config.NumberColumn("Spot ($)", format="localized"),
            "30d Vol": st.column_config.NumberColumn("30d vol", format="%.2f%%"),
            "Hedge %": st.column_config.NumberColumn("Hedge ratio", format="%.1f%%"),
            "Adv Rate": st.column_config.NumberColumn("Advance rate", format="%.3f%%"),
            "GMV": st.column_config.NumberColumn("Market value (USD)", format="localized"),
            "Eligible": st.column_config.NumberColumn("Eligible (USD)", format="localized"),
            "Price Source": st.column_config.TextColumn("Price source"),
            "Contracts": st.column_config.NumberColumn(
                "Contracts", format="%d", help=contract_rounding_text(pending, specs)),
        },
    )


def parse_inventory(edited: pd.DataFrame, baseline_df: pd.DataFrame) -> tuple[list[InventoryPosition], list[str]]:
    """Validate the inventory frame; an invalid row falls back to its baseline quantities and is reported."""
    positions: list[InventoryPosition] = []
    errors: list[str] = []
    base_lookup = {p.ticker: p for p in DEFAULT_INVENTORY_POSITIONS}
    for idx, row in edited.iterrows():
        ticker = str(row["Ticker"])
        try:
            positions.append(
                InventoryPosition.model_validate(
                    {"ticker": ticker, "physical_qty": _py(row["Physical Qty"]), "hedged_qty": _py(row["Hedged Qty"])}
                )
            )
        except ValidationError as exc:
            fallback = baseline_df.loc[idx]
            errors.append(f"{ticker}: {exc.errors()[0]['msg']}. Using baseline quantities.")
            try:
                positions.append(
                    InventoryPosition.model_validate(
                        {"ticker": ticker, "physical_qty": _py(fallback["Physical Qty"]),
                         "hedged_qty": _py(fallback["Hedged Qty"])}
                    )
                )
            except ValidationError:
                positions.append(base_lookup[ticker])
    return positions, errors


def receivables_editor(baseline_df: pd.DataFrame, nonce: int) -> None:
    """Dynamic-row receivables editor. Values are read back through `parse_receivables`."""
    st.data_editor(
        baseline_df,
        key=f"ar_editor_{nonce}",
        width="stretch",
        num_rows="dynamic",
        hide_index=True,
        placeholder="",
        column_config={
            "Buyer Name": st.column_config.TextColumn("Buyer", required=True),
            "Commodity": st.column_config.TextColumn("Commodity", required=True),
            "Gross Amount ($)": st.column_config.NumberColumn("Gross amount (USD)", min_value=0.0, format="dollar"),
            "Due In Days": st.column_config.NumberColumn(
                "Due in (days)", min_value=0, max_value=365, step=1, format="%d",
                help="Calendar days until a current invoice is due. Leave empty for an overdue invoice; an empty "
                     "cell on a current invoice uses the general invoice terms."),
            "Days Past Due": st.column_config.NumberColumn("Days past due", min_value=0, step=1, format="%d"),
            "Investment Grade": st.column_config.CheckboxColumn("Investment grade", default=False),
        },
    )


def parse_receivables(edited: pd.DataFrame) -> tuple[list[ReceivableItem], list[str]]:
    """Validate the receivables frame; invalid or incomplete rows are excluded and reported."""
    items: list[ReceivableItem] = []
    errors: list[str] = []
    for n, (_, row) in enumerate(edited.iterrows(), start=1):
        values = {c: _py(row.get(c)) for c in AR_COLUMNS}
        if all(v in (None, "", False) for v in values.values()):
            continue
        try:
            items.append(
                ReceivableItem.model_validate(
                    {
                        "buyer_name": values["Buyer Name"],
                        "commodity": values["Commodity"],
                        "gross_amount": values["Gross Amount ($)"],
                        "days_past_due": values["Days Past Due"],
                        "due_in_days": values["Due In Days"],
                        "is_investment_grade": bool(values["Investment Grade"]),
                    }
                )
            )
        except ValidationError as exc:
            first = exc.errors()[0]
            field = ".".join(str(x) for x in first["loc"])
            errors.append(f"Row {n} ({values['Buyer Name'] or 'unnamed'}): {field}: {first['msg']}. Row excluded.")
    return items, errors


def certificate_download_buttons(
    bb_result: BorrowingBaseResult, stress_result: StressScenarioResult, market: MarketLoadResult
) -> None:
    stamp = file_stamp(market)
    with st.container(horizontal=True, gap="small"):
        st.download_button(
            "Certificate CSV",
            data=build_bb_certificate_csv(bb_result, stress_result, market, HOUSE_NAME),
            file_name=f"borrowing_base_certificate_{stamp}.csv",
            mime="text/csv",
            width="content",
            key="dl_cert_csv",
            help="Borrowing base certificate in USD, the model currency.",
        )
        st.download_button(
            "Certificate JSON",
            data=build_bb_certificate_json(bb_result, stress_result, market, HOUSE_NAME),
            file_name=f"borrowing_base_certificate_{stamp}.json",
            mime="application/json",
            width="content",
            key="dl_cert_json",
            help="Borrowing base certificate in USD, the model currency.",
        )


def covenant_audit_rows(bb_result: BorrowingBaseResult) -> None:
    capped = ", ".join(bb_result.capped_buyer_names) or "None"
    ok = bb_result.final_borrowing_base >= bb_result.drawn_revolver
    status = _status_badge("Covered" if ok else "Collateral shortfall", "healthy" if ok else "breach")
    render_audit_rows(
        [
            ("Base vs. drawn balance", status, True),
            ("Borrowing base", fmt_millions(bb_result.final_borrowing_base), False),
            ("Drawn balance", fmt_millions(bb_result.drawn_revolver), False),
            ("Collateral coverage", f"{bb_result.collateral_coverage_ratio:.3f}x", False),
            ("Facility utilization (drawn / limit)", fmt_pct(bb_result.facility_utilization_pct), False),
            ("Single-buyer cap", f"{fmt_pct(bb_result.concentration_cap_pct, 1)} of base", False),
            ("Cap per buyer", fmt_millions(bb_result.cap_dollar_limit), False),
            ("Capped buyers", html.escape(capped), True),
            ("Weighted inventory advance rate", fmt_pct(bb_result.weighted_inv_advance_rate), False),
            ("Weighted hedge ratio", fmt_pct(bb_result.weighted_hedge_ratio), False),
        ]
    )


def solver_audit_rows(bb_result: BorrowingBaseResult) -> None:
    method = "Sorted-suffix closed form" if bb_result.solver_used_closed_form else "Active-set fixed point"
    ok = bb_result.solver_residual < 0.01
    render_audit_rows(
        [
            ("Equation", "BB = BB<sub>inv</sub> + &Sigma; min(AR<sub>j</sub>, cap &times; BB)", True),
            ("Method", method, True),
            ("Iterations", str(bb_result.solver_iterations), False),
            ("Residual", f"${bb_result.solver_residual:,.6f} "
                         + _status_badge("Below $0.01" if ok else "Check", "healthy" if ok else "caution"), False),
            ("Cap dollar limit", fmt_millions(bb_result.cap_dollar_limit), False),
        ]
    )


def haircut_methodology_expander(specs: Mapping[str, CommoditySpec] = COMMODITY_SPECS) -> None:
    with st.expander("Commodity specifications and haircut formula"):
        spec_df = pd.DataFrame(
            [
                {
                    "Ticker": s.ticker, "Commodity": s.name, "Exchange": s.exchange, "Unit": s.unit,
                    "Contract size": s.contract_multiplier, "Base haircut": fmt_pct(s.base_haircut),
                    "Ref. vol": fmt_pct(s.ref_vol), "Vol slope": s.vol_slope,
                    "Unhedged penalty": fmt_pct(s.unhedged_penalty_rate),
                    "Min haircut": fmt_pct(s.min_haircut), "Max haircut": fmt_pct(s.max_haircut),
                }
                for s in specs.values()
            ]
        )
        st.dataframe(spec_df, width="stretch", hide_index=True)
        st.markdown(
            """
            - `hedge_ratio = clip(hedged_qty / physical_qty, 0, 1)` (over-hedges still post full futures VM)
            - `vol_addon = vol_slope × max(0, realized_vol_30d − ref_vol)`
            - `unhedged_penalty = (1 − hedge_ratio) × unhedged_penalty_rate`
            - `total_haircut = clip(base + vol_addon + unhedged_penalty, min_haircut, max_haircut)`
            - `eligible = physical_qty × spot × (1 + shock) × (1 − total_haircut)`
            - Stacked bars use a sequential effective decomposition so every bar sums to exactly 100%.
            """
        )


def stress_methodology_expander() -> None:
    with st.expander("Stress methodology"):
        st.markdown(
            """
            - `headroom = max(0, min(facility_limit, BB) − drawn_revolver)`
            - `futures MtM = −Σ hedged_qty × spot × shock` (short hedges lose when prices rally)
            - `IM step-up = im_stepup_fraction × baseline IM` when `max|shock| ≥ trigger` (1e-9 tolerance)
            - `deficiency cure = max(0, drawn_revolver − shocked BB)`
            - `net buffer = cash + shocked headroom + VM inflow − (VM call + IM step-up + cure)`
            - Regime priority: Out of cash (buffer below 0), then Margin trap (VM call above new
              headroom), then Collateral shortfall (cure above 0), otherwise Healthy.
            """
        )
