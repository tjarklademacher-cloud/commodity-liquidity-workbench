"""Plotly chart builders. Single y-axis per panel, no in-figure titles (panels carry the headings)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.schemas import (
    COMMODITY_SPECS,
    METALS_TICKERS,
    REQUIRED_TICKERS,
    SOFTS_TICKERS,
    BorrowingBaseResult,
    CommoditySpec,
    CrisisReplayResult,
    FacilityTerms,
    HedgeFrontierResult,
    HistoricalReplayResult,
    InventoryValuation,
    MonteCarloResult,
    RunwayResult,
    ShockGridResult,
    StressScenarioResult,
    StressSweepResult,
)
from ui.theme import (
    COLORS,
    COMMODITY_COLORS,
    COMMODITY_DASH,
    FAN_INNER,
    FAN_OUTER,
    FONT_SANS,
    FONT_SIZES,
    MARK,
    MINUS,
    MONEY_TICKS,
    PORTFOLIO_COLOR,
    SHORT_FILL,
    SLATE,
    STATUS,
    ZONE_LABELS,
    ZONE_TINT,
    apply_institutional_layout,
    bridge_label,
    fmt_millions,
    fmt_number,
    fmt_shock,
    money_divisor,
    regime_label,
    regime_status,
    wrap_label,
)

# Marks (bars, fills, lines) use the soft palette; text labels use the darker STATUS colours for contrast.
# Blue is the main series, slate the comparison; red marks a shortfall and nothing else.
BREACH, CAUTION = MARK["breach"], MARK["caution"]
BREACH_TEXT, CAUTION_TEXT = STATUS["breach"][0], STATUS["caution"][0]
ACCENT = COLORS["accent"]


def _m(val: float) -> float:
    return val / money_divisor()


def _mtext(val: float) -> str:
    return fmt_millions(val)


def _note(fig: go.Figure, x: float, text: str, color: str, top: bool, align: str = "left", row: int | None = None,
          yref: str = "paper", lift: int = 0) -> None:
    """Compact text label pinned to the top or bottom edge of the plot at data x; `lift` raises it in pixels."""
    xanchor = "left" if align == "left" else "right"
    shift = 4 if align == "left" else -4
    kwargs = dict(x=x, y=1.0 if top else 0.0, yref=yref if row is None else f"y{'' if row == 1 else row} domain",
                  xref="x" if row in (None, 1) else f"x{row}", text=text, showarrow=False, xanchor=xanchor,
                  yanchor="top" if top else "bottom", xshift=shift, yshift=-2 if top else 2 + lift,
                  font=dict(size=FONT_SIZES["small"], color=color, family=FONT_SANS), bgcolor="rgba(255, 255, 255, 0.85)")
    fig.add_annotation(**kwargs)


def _left_titles(fig: go.Figure, count: int) -> None:
    """Subplot titles in the shared label style, flush with the left edge of their panel."""
    axes = [ax for ax in fig.select_xaxes()]
    for title, axis in zip(fig.layout.annotations[:count], axes):
        title.update(font=dict(color=COLORS["text_secondary"], size=FONT_SIZES["small"], family=FONT_SANS),
                     x=axis.domain[0], xanchor="left")


VALUE_COLUMN_PX = 92  # right margin that holds the value column of a horizontal bridge


def horizontal_bridge(
    labels: Sequence[str],
    measures: Sequence[str],
    amounts: Sequence[float | None],
    texts: Sequence[str],
    *,
    colors: tuple[str, str, str],
    hover_text: Sequence[str] | None = None,
    name: str = "Bridge",
    axis_format: str | None = MONEY_TICKS,
    xaxis_title: str = "",
) -> go.Figure:
    """Horizontal waterfall with the values printed in a fixed column at the right edge.

    Long step names sit on the y axis (one row each), so they never collide however narrow the panel, and the
    value column sits in the right margin, so reference lines, connectors and bars never cut a digit. Rows read
    top to bottom in bridge order. The trace keeps its text for hover; the column is drawn as annotations.
    """
    rise, fall, total = colors
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            y=list(labels),
            x=list(amounts),
            measure=list(measures),
            text=list(texts),
            textposition="none",
            customdata=list(hover_text if hover_text is not None else texts),
            connector=dict(line=dict(color=COLORS["neutral_fill"], width=1)),
            increasing=dict(marker=dict(color=rise)),
            decreasing=dict(marker=dict(color=fall)),
            totals=dict(marker=dict(color=total)),
            hovertemplate="%{y}<br>%{customdata}<extra></extra>",
            name=name,
        )
    )
    for label, measure, text in zip(labels, measures, texts):
        if not text:
            continue
        strong = measure == "total"
        fig.add_annotation(
            x=1.0, xref="paper", y=label, yref="y", xanchor="right", xshift=VALUE_COLUMN_PX - 4, showarrow=False,
            text=f"<b>{text}</b>" if strong else text,
            font=dict(size=FONT_SIZES["small"], color=COLORS["text"], family=FONT_SANS),
        )
    height = 64 + 38 * len(labels)
    apply_institutional_layout(fig, height=max(height, 260), xaxis_title=xaxis_title)
    fig.update_layout(showlegend=False, hovermode="closest", bargap=0.32,
                      margin=dict(l=8, r=VALUE_COLUMN_PX, t=34, b=44 if xaxis_title else 28))
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="", automargin=True,
                     tickfont=dict(size=FONT_SIZES["small"], color=COLORS["text_secondary"]))
    fig.update_xaxes(showgrid=True, gridcolor=COLORS["grid"], showline=False, zeroline=True,
                     zerolinecolor=COLORS["border"], zerolinewidth=1, tickformat=axis_format, nticks=3)
    return fig


def _bridge_range(fig: go.Figure, points: Sequence[float], pad: float = 0.06) -> None:
    lo, hi = min([*points, 0.0]), max([*points, 0.0])
    span = max(hi - lo, 1e-6)
    fig.update_xaxes(range=[lo - span * (pad if lo < 0 else 0.0), hi + span * pad])


def _top_marker(fig: go.Figure, x: float, text: str, color: str, side: str) -> None:
    """Reference-line label in the top margin, on one side of the line so two close lines never collide."""
    fig.add_annotation(x=x, xref="x", y=1.0, yref="paper", yanchor="bottom", yshift=2, showarrow=False, text=text,
                       xanchor="right" if side == "left" else "left", xshift=-3 if side == "left" else 3,
                       font=dict(size=FONT_SIZES["small"], color=color, family=FONT_SANS))


def build_borrowing_base_waterfall(bb_result: BorrowingBaseResult) -> go.Figure:
    """Gross collateral to final borrowing base bridge, with facility limit and drawn balance."""
    wf = bb_result.waterfall
    fig = horizontal_bridge(
        [bridge_label(w.label) for w in wf],
        [w.measure for w in wf],
        [None if w.measure == "total" else _m(w.amount) for w in wf],
        [_mtext(w.amount) for w in wf],
        colors=(COLORS["accent_hover"], SLATE[0], COLORS["accent"]),
        name="Borrowing base bridge",
    )
    limit, drawn = _m(bb_result.facility_limit), _m(bb_result.drawn_revolver)
    fig.add_vline(x=limit, line=dict(color=COLORS["reference"], dash="dash", width=1.2))
    fig.add_vline(x=drawn, line=dict(color=COLORS["text"], dash="dot", width=1.2))
    # The lower line's label goes left of it and the higher one's to the right, so they never overlap.
    low_first = drawn <= limit
    _top_marker(fig, drawn, f"Drawn {_mtext(bb_result.drawn_revolver)}", COLORS["text"],
                "left" if low_first else "right")
    _top_marker(fig, limit, f"Limit {_mtext(bb_result.facility_limit)}", COLORS["muted"],
                "right" if low_first else "left")
    peak = max([w.running_total for w in wf] + [bb_result.facility_limit]) if wf else bb_result.facility_limit
    fig.update_xaxes(range=[0.0, _m(peak) * 1.2])
    return fig


def build_haircut_decomposition_chart(inventory_items: Sequence[InventoryValuation]) -> go.Figure:
    """100% stacked advance rate vs. effective haircut components per commodity."""
    names = [i.name for i in inventory_items]
    custom = [
        [i.base_haircut * 100, i.vol_addon * 100, i.unhedged_penalty * 100, i.raw_haircut * 100,
         i.total_haircut * 100, i.realized_vol_30d * 100, i.hedge_ratio * 100]
        for i in inventory_items
    ]
    hover_tail = (
        "<br>Raw: base %{customdata[0]:.2f}%, vol add-on %{customdata[1]:.2f}%, unhedged %{customdata[2]:.2f}%"
        "<br>Haircut %{customdata[3]:.2f}% raw, %{customdata[4]:.2f}% after floor/cap"
        "<br>30d vol %{customdata[5]:.2f}%, hedge ratio %{customdata[6]:.1f}%<extra></extra>"
    )
    components = [
        ("Advance rate", [i.advance_rate for i in inventory_items], COLORS["accent"], "#FFFFFF"),
        ("Base haircut", [i.eff_base_haircut for i in inventory_items], SLATE[0], COLORS["text"]),
        ("Volatility add-on", [i.eff_vol_addon for i in inventory_items], SLATE[1], COLORS["text"]),
        ("Unhedged penalty", [i.eff_unhedged_penalty for i in inventory_items], SLATE[2], COLORS["text"]),
    ]
    floor = [i.eff_floor_adjustment for i in inventory_items]
    if any(f > 0.0 for f in floor):
        components.append(("Minimum haircut floor", floor, SLATE[3], COLORS["text"]))
    fig = go.Figure()
    for label, values, color, text_color in components:
        fig.add_trace(
            go.Bar(
                y=names, x=[v * 100 for v in values], name=label, orientation="h",
                marker=dict(color=color, line=dict(color="#FFFFFF", width=1)), customdata=custom,
                text=[f"{v * 100:.1f}%" if v >= 0.04 else "" for v in values],
                textposition="inside", insidetextanchor="middle", textfont=dict(color=text_color, size=FONT_SIZES["small"]),
                hovertemplate=f"<b>%{{y}}</b><br>{label}: %{{x:.2f}}% of market value" + hover_tail,
            )
        )
    apply_institutional_layout(fig, height=330, xaxis_title="Share of gross market value (%)")
    fig.update_layout(barmode="stack", hovermode="closest", margin=dict(l=72, r=28, t=36))
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=True, gridcolor=COLORS["grid"])
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=FONT_SIZES["small"], color=COLORS["text_secondary"]))
    return fig


def build_volatility_history_chart(vol_df: pd.DataFrame, specs: Mapping[str, CommoditySpec]) -> go.Figure:
    """Rolling 30-day realized volatility, one small panel per commodity on a shared scale, with its reference."""
    tickers = list(vol_df.columns)
    names = [specs[t].name if t in specs else t for t in tickers]
    cols = 2
    rows = max(1, -(-len(tickers) // cols))
    fig = make_subplots(rows=rows, cols=cols, shared_xaxes=True, shared_yaxes=True, vertical_spacing=0.09,
                        horizontal_spacing=0.05, subplot_titles=names)
    for i, (ticker, label) in enumerate(zip(tickers, names)):
        series = vol_df[ticker].dropna()
        where = dict(row=i // cols + 1, col=i % cols + 1)
        fig.add_trace(
            go.Scatter(x=series.index, y=series.to_numpy() * 100, mode="lines", name=label,
                       line=dict(color=ACCENT, width=1.6),
                       hovertemplate=f"{label}: %{{y:.2f}}%<extra></extra>"), **where)
        if ticker in specs:
            fig.add_hline(y=specs[ticker].ref_vol * 100, line=dict(color=COLORS["reference"], dash="dot", width=1),
                          **where)
    apply_institutional_layout(fig, height=390)
    _left_titles(fig, len(names))
    fig.update_layout(showlegend=False, margin=dict(t=24, b=40))
    fig.update_xaxes(nticks=4, tickformat="%b\n%Y")
    fig.update_yaxes(ticksuffix="%", rangemode="tozero", nticks=4)
    return fig


def build_receivables_concentration_chart(bb_result: BorrowingBaseResult) -> go.Figure:
    """Pre-cap vs. capped eligible AR per buyer against the single-buyer cap."""
    items = bb_result.receivable_items
    buyers = [wrap_label(r.buyer_name, 20) for r in items]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=buyers, x=[_m(r.pre_cap_eligible) for r in items], name="Before cap", orientation="h",
            marker=dict(color=SLATE[1]), hovertemplate="%{y}<br>Before cap: %{x:$,.2f}M<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=buyers, x=[_m(r.final_eligible) for r in items], name="After cap", orientation="h",
            marker=dict(color=[CAUTION if r.is_capped else ACCENT for r in items]), showlegend=False,
            # A capped bar ends on the cap line; the extra space keeps the line out of its figure.
            text=[("\u00a0\u00a0" if r.is_capped else "") + _mtext(r.final_eligible) if r.final_eligible > 0 else ""
                  for r in items],
            textposition="outside", textangle=0, cliponaxis=False, constraintext="none",
            textfont=dict(color=COLORS["text"], size=FONT_SIZES["small"], family=FONT_SANS),
            hovertemplate="%{y}<br>After cap: %{x:$,.2f}M<extra></extra>",
        )
    )
    # The legend shows the normal colour; amber (capped) is explained in the subtitle.
    fig.add_trace(go.Bar(y=buyers[:1], x=[None], name="After cap", orientation="h", marker=dict(color=ACCENT)))
    for r in items:
        if not r.is_aging_eligible:
            fig.add_annotation(x=0.0, y=wrap_label(r.buyer_name, 20), text="Over 90 days, ineligible", showarrow=False,
                               xanchor="left", xshift=4, font=dict(color=COLORS["muted"], size=FONT_SIZES["small"]))
    cap_m = _m(bb_result.cap_dollar_limit)
    cap_style = dict(color=COLORS["reference"], dash="dash", width=1.2)
    fig.add_vline(x=cap_m, line=cap_style)
    # The cap is named in the legend, which wraps, rather than in a floating label that could hit the legend.
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=cap_style, hoverinfo="skip",
                             name=f"Cap {bb_result.concentration_cap_pct:.1%} of base, ${cap_m:.2f}M"))
    peak = max([_m(r.pre_cap_eligible) for r in items] + [cap_m, 1.0])
    apply_institutional_layout(fig, height=max(280, 80 + 40 * len(items)))
    fig.update_layout(barmode="group", hovermode="closest", bargap=0.3, bargroupgap=0.06,
                      margin=dict(l=8, t=36, b=28),
                      legend=dict(itemclick=False, itemdoubleclick=False))
    fig.update_xaxes(range=[0.0, peak * 1.22], tickformat=MONEY_TICKS, showgrid=True, gridcolor=COLORS["grid"],
                     showline=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="", automargin=True,
                     tickfont=dict(size=FONT_SIZES["small"], color=COLORS["text_secondary"]))
    return fig


def _regime_segments(sweep_result: StressSweepResult) -> list[tuple[float, float, str]]:
    pts = sweep_result.points
    if not pts:
        return []
    step = (pts[1].shock_pct - pts[0].shock_pct) * 100 if len(pts) > 1 else 1.0
    segments: list[tuple[float, float, str]] = []
    start = pts[0].shock_pct * 100 - step / 2
    current = pts[0].regime
    for prev, nxt in zip(pts[:-1], pts[1:]):
        if nxt.regime != current:
            mid = (prev.shock_pct + nxt.shock_pct) * 50
            segments.append((start, mid, current))
            start, current = mid, nxt.regime
    segments.append((start, pts[-1].shock_pct * 100 + step / 2, current))
    return segments


def _add_regime_bands(fig: go.Figure, sweep_result: StressSweepResult, row: int | None = None) -> None:
    for i, (x0, x1, regime) in enumerate(_regime_segments(sweep_result)):
        kwargs = dict(row=row, col=1) if row else {}
        fig.add_vrect(x0=x0, x1=x1, fillcolor=ZONE_TINT[regime_status(regime)], line_width=0, layer="below",
                      **kwargs)
        if x1 - x0 >= 5:  # a narrower zone has no room for its name; the hover still gives it
            status = regime_status(regime)
            # Names stand above the plot, so they can never meet an axis label, a grid line or the curve.
            fig.add_annotation(x=(x0 + x1) / 2, xref="x", xanchor="center", y=1.0, yref="y domain",
                               text=f"<b>{ZONE_LABELS[regime]}</b>", showarrow=False, yanchor="bottom", yshift=4, name="zone",
                               font=dict(size=FONT_SIZES["small"], color=STATUS[status][0], family=FONT_SANS))


def _zone_headroom(fig: go.Figure, df: pd.DataFrame, **where) -> None:
    """Room below the line for the breakeven labels."""
    y = df["net_liquidity_buffer"] / money_divisor()
    lo, hi = min(float(y.min()), 0.0), max(float(y.max()), 0.0)
    span = max(hi - lo, 1.0)
    fig.update_yaxes(range=[lo - 0.24 * span, hi + 0.08 * span], **where)


def _buffer_trace(df: pd.DataFrame) -> go.Scatter:
    """Net buffer line. Straight segments, not a spline: the curve has real kinks at the cap and the IM trigger."""
    u = money_divisor()
    custom = [[regime_label(r), res / u, out / u, bb / u] for r, res, out, bb in
              zip(df["regime"], df["total_liquid_resources"], df["total_cash_outflows"], df["shocked_bb"])]
    return go.Scatter(
        x=df["shock_pct"] * 100, y=df["net_liquidity_buffer"] / u, mode="lines",
        name="Net liquidity buffer", line=dict(color=ACCENT, width=2.4), customdata=custom,
        hovertemplate=("<b>Buffer %{y:$,.2f}M</b> at %{x:+.0f}%<br>%{customdata[0]}<br>"
                       "Liquid resources %{customdata[1]:$,.2f}M<br>Cash outflows %{customdata[2]:$,.2f}M<br>"
                       "Borrowing base %{customdata[3]:$,.2f}M<extra></extra>"),
    )


def _add_active_point(fig: go.Figure, df: pd.DataFrame, shock_pct: float, row: int | None = None) -> None:
    """Mark the active shock on the curve and print its buffer there. Skipped if the shock is not a sweep point."""
    hit = df[(df["shock_pct"] - shock_pct).abs() < 1e-9]
    if hit.empty:
        return
    value = float(hit["net_liquidity_buffer"].iloc[0])
    x, y = shock_pct * 100, _m(value)
    color = BREACH if value < 0 else ACCENT
    where = dict(row=row, col=1) if row else {}
    fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", name="Active shock", showlegend=False, hoverinfo="skip",
                             marker=dict(size=13, color=color, line=dict(color="#FFFFFF", width=2.5))), **where)
    # The curve falls to the right: the free space is above right while the buffer is positive, below left once negative.
    left, above = value < 0, value >= 0 and shock_pct > -0.05
    fig.add_annotation(x=x, y=y, xref="x", yref="y", showarrow=False, xanchor="right" if left else "left",
                       xshift=-12 if left else 12, yanchor="bottom" if above else "top",
                       yshift=2 if above else -2, text=f"<b>{_mtext(value)}</b> at {fmt_shock(shock_pct)}", bgcolor=COLORS["surface"],
                       font=dict(size=FONT_SIZES["body"], color=BREACH_TEXT if value < 0 else COLORS["text"], family=FONT_SANS))


def build_buffer_profile_chart(sweep_result: StressSweepResult, active_shock_pct: float | None) -> go.Figure:
    """Overview: net liquidity buffer across parallel shocks with regime shading and breakevens."""
    df = sweep_result.to_dataframe()
    fig = go.Figure(_buffer_trace(df))
    _add_regime_bands(fig, sweep_result)
    fig.add_hline(y=0.0, line=dict(color=COLORS["reference"], width=1))
    if active_shock_pct is not None:
        _add_active_point(fig, df, active_shock_pct)
    if sweep_result.upside_squeeze_breakeven_pct is not None:
        be = sweep_result.upside_squeeze_breakeven_pct * 100
        fig.add_vline(x=be, line=dict(color=BREACH, dash="dot", width=1))
        _note(fig, be, f"Out of cash above {fmt_shock(be / 100, 2)}", BREACH_TEXT, top=False, align="right")
    if sweep_result.downside_deficiency_breakeven_pct is not None:
        be = sweep_result.downside_deficiency_breakeven_pct * 100
        fig.add_vline(x=be, line=dict(color=CAUTION, dash="dot", width=1))
        _note(fig, be, f"Shortfall below {fmt_shock(be / 100, 2)}", CAUTION_TEXT, top=False, lift=18)
    apply_institutional_layout(fig, height=380, yaxis_title="Net liquidity buffer (USD M)",
                               xaxis_title="Parallel price shock, all commodities (%)")
    fig.update_layout(showlegend=False, hovermode="closest", margin=dict(t=40))
    fig.update_xaxes(ticksuffix="%", range=[-20.5, 20.5])
    fig.update_yaxes(tickformat=MONEY_TICKS)
    _zone_headroom(fig, df)
    return fig


def build_stress_sweep_chart(
    sweep_result: StressSweepResult,
    active_shock_pct: float,
    is_custom_per_commodity: bool = False,
) -> go.Figure:
    """Two stacked panels: net buffer, then liquid resources vs. cash outflows, across parallel shocks."""
    df = sweep_result.to_dataframe()
    x = df["shock_pct"] * 100
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14, row_heights=[0.56, 0.44],
        subplot_titles=("Net liquidity buffer (USD M)", "Liquid resources vs. cash outflows (USD M)"),
    )
    fig.add_trace(_buffer_trace(df), row=1, col=1)
    _add_regime_bands(fig, sweep_result, row=1)
    fig.add_hline(y=0.0, line=dict(color=COLORS["reference"], width=1), row=1, col=1)
    if not is_custom_per_commodity:
        _add_active_point(fig, df, active_shock_pct, row=1)
    if sweep_result.upside_squeeze_breakeven_pct is not None:
        be = sweep_result.upside_squeeze_breakeven_pct * 100
        fig.add_vline(x=be, line=dict(color=BREACH, dash="dot", width=1), row=1, col=1)
        _note(fig, be, f"Out of cash above {fmt_shock(be / 100, 2)}", BREACH_TEXT, top=False, align="right", row=1)
    if sweep_result.downside_deficiency_breakeven_pct is not None:
        be = sweep_result.downside_deficiency_breakeven_pct * 100
        fig.add_vline(x=be, line=dict(color=CAUTION, dash="dot", width=1), row=1, col=1)
        _note(fig, be, f"Shortfall below {fmt_shock(be / 100, 2)}", CAUTION_TEXT, top=False, lift=18, row=1)
    res, out = df["total_liquid_resources"] / money_divisor(), df["total_cash_outflows"] / money_divisor()
    # Red only where the calls exceed the resources.
    fig.add_trace(go.Scatter(x=x, y=res, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=out.where(out > res, res), mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=SHORT_FILL, showlegend=False, hoverinfo="skip"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=res, mode="lines", name="Liquid resources", line=dict(color=ACCENT, width=2),
                             hovertemplate="Resources %{y:$,.2f}M<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=out, mode="lines", name="Cash outflows", line=dict(color=SLATE[0], width=2),
                             hovertemplate="Outflows %{y:$,.2f}M<extra></extra>"), row=2, col=1)
    apply_institutional_layout(fig, height=560)
    _left_titles(fig, 2)
    fig.layout.annotations[0].yshift = 38  # above the zone names
    fig.update_layout(margin=dict(t=64, b=48), legend=dict(y=0.4, yanchor="bottom", x=1.0, xanchor="right"))
    fig.update_xaxes(ticksuffix="%", range=[-20.5, 20.5])
    fig.update_xaxes(title=dict(text="Parallel price shock, all commodities (%)",
                                font=dict(size=FONT_SIZES["small"], color=COLORS["muted"])), row=2, col=1)
    fig.update_yaxes(tickformat=MONEY_TICKS)
    _zone_headroom(fig, df, row=1, col=1)
    fig.data[0].showlegend = False
    return fig


def build_active_shock_sources_uses_chart(stress_result: StressScenarioResult, terms: FacilityTerms) -> go.Figure:
    """Liquidity sources minus cash uses, bridging to the net liquidity buffer for the active shock."""
    steps = [
        ("Unrestricted cash", terms.unrestricted_cash),
        ("Revolver headroom", stress_result.shocked_headroom),
        ("Variation margin received", stress_result.vm_inflow),
        *([("Margin line draw", stress_result.margin_line_draw)] if stress_result.margin_line_draw > 0 else []),
        ("Variation margin paid", -stress_result.vm_outflow),
        ("Initial margin step-up", -stress_result.im_addon_outflow),
        ("Deficiency cure", -stress_result.bb_deficiency_cure),
        *([("Interest and carry", -stress_result.funding_carry_outflow)]
          if stress_result.funding_carry_outflow > 0 else []),
    ]
    steps = [step for step in steps if abs(step[1]) >= 5e3]  # a row without an amount says nothing
    labels = [s[0] for s in steps] + ["Net liquidity buffer"]
    amounts = [s[1] for s in steps] + [stress_result.net_liquidity_buffer]
    fig = horizontal_bridge(
        labels,
        ["relative"] * len(steps) + ["total"],
        [_m(a) for a in amounts[:-1]] + [None],
        [_mtext(a) for a in amounts],
        colors=(COLORS["accent_hover"], SLATE[0],
                ACCENT if stress_result.net_liquidity_buffer >= 0 else BREACH),
        hover_text=[_mtext(a) for a in amounts],
        name="Sources and uses",
    )
    running, points = 0.0, [0.0]
    for a in amounts[:-1]:
        running += a
        points.append(_m(running))
    _bridge_range(fig, points + [_m(stress_result.net_liquidity_buffer)])
    return fig


def _adverse_scale(zmin: float, zmax: float) -> list[list]:
    """Red below zero, blue above, both fading towards zero. The hue changes exactly at zero."""
    span = (zmax - zmin) or 1.0
    f0 = min(max((0.0 - zmin) / span, 0.0), 1.0)
    red, pale_red, pale_blue, blue = "#D2564E", "#FBE9E7", "#F3F8FE", "#A9CFF7"
    if f0 <= 0.0:
        return [[0.0, pale_blue], [1.0, blue]]
    if f0 >= 1.0:
        return [[0.0, red], [1.0, pale_red]]
    return [[0.0, red], [f0, pale_red], [f0, pale_blue], [1.0, blue]]


def group_label(tickers: Sequence[str]) -> str:
    """Plain-language name of a group of commodities moved together, e.g. 'Gold & copper'."""
    names = [COMMODITY_SPECS[t].name.lower() for t in tickers]
    text = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " & " + names[-1]
    return text[:1].upper() + text[1:]


def _sign_boundary(x: Sequence[float], y: Sequence[float],
                   z: Sequence[Sequence[float]]) -> tuple[list[float | None], list[float | None]]:
    """Cell-edge segments separating a non-negative buffer from a negative one (None breaks between segments)."""

    def edges(axis: Sequence[float]) -> list[float]:
        mids = [(a + b) / 2 for a, b in zip(axis[:-1], axis[1:])]
        first = axis[0] - (mids[0] - axis[0]) if mids else axis[0] - 0.5
        last = axis[-1] + (axis[-1] - mids[-1]) if mids else axis[-1] + 0.5
        return [first, *mids, last]

    ex, ey = edges(x), edges(y)
    bx: list[float | None] = []
    by: list[float | None] = []
    for i in range(len(y)):
        for j in range(len(x)):
            neg = z[i][j] < 0
            if j + 1 < len(x) and neg != (z[i][j + 1] < 0):
                bx += [ex[j + 1], ex[j + 1], None]
                by += [ey[i], ey[i + 1], None]
            if i + 1 < len(y) and neg != (z[i + 1][j] < 0):
                bx += [ex[j], ex[j + 1], None]
                by += [ey[i + 1], ey[i + 1], None]
    return bx, by


def build_shock_heatmap(grid: ShockGridResult, active_point: tuple[float, float] | None = None) -> go.Figure:
    """Metals vs. softs/lumber shock grid of net liquidity buffer with the $0 contour.

    Axis and hover names come from the ticker groups the grid actually moves, so they follow the book.
    """
    metals, softs = group_label(METALS_TICKERS), group_label(SOFTS_TICKERS)
    x = [v * 100 for v in grid.softs_axis]
    y = [v * 100 for v in grid.metals_axis]
    z = [[v / money_divisor() for v in row] for row in grid.net_buffer]
    custom = [[[regime_label(grid.regime[i][j]), grid.shocked_bb[i][j] / money_divisor()] for j in range(len(x))]
              for i in range(len(y))]
    zmin = min(min(r) for r in z)
    zmax = max(max(r) for r in z)
    fig = go.Figure(
        go.Heatmap(
            x=x, y=y, z=z, zmin=zmin, zmax=zmax, customdata=custom, xgap=1, ygap=1,
            colorscale=_adverse_scale(zmin, zmax),
            text=[[fmt_number(v, 1, signed=True) for v in row] for row in z], texttemplate="%{text}",
            textfont=dict(size=FONT_SIZES["small"], family=FONT_SANS),
            colorbar=dict(title=dict(text="Net buffer<br>(USD M)", font=dict(size=FONT_SIZES["small"], color=COLORS["muted"])),
                          tickfont=dict(size=FONT_SIZES["small"], color=COLORS["muted"]), tickformat=MONEY_TICKS, outlinewidth=0,
                          thickness=10, len=0.9),
            hovertemplate=(f"{metals} %{{y:+.1f}}%<br>{softs} %{{x:+.1f}}%<br>Net buffer %{{z:$,.2f}}M"
                           "<br>Shocked BB %{customdata[1]:$,.2f}M<br>%{customdata[0]}<extra></extra>"),
        )
    )
    bx, by = _sign_boundary(x, y, z)
    if bx:
        # The $0 frontier follows the gaps between cells, so it never crosses a printed value.
        fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", name="$0 buffer", hoverinfo="skip",
                                 line=dict(color=COLORS["text"], width=2)))
    if active_point is not None:
        fig.add_trace(
            go.Scatter(
                x=[active_point[1] * 100], y=[active_point[0] * 100], mode="markers", name="Active scenario",
                marker=dict(size=15, color="rgba(0, 0, 0, 0)", line=dict(color=COLORS["accent"], width=2.5)),
                hoverinfo="skip",
            )
        )
    apply_institutional_layout(fig, height=600, yaxis_title=f"{metals} shock (%)",
                               xaxis_title=f"{softs} shock (%)")
    fig.update_layout(hovermode="closest", showlegend=False, margin=dict(t=12, l=64))
    fig.update_xaxes(ticksuffix="%", showline=False, ticks="")
    fig.update_yaxes(ticksuffix="%", nticks=10, showgrid=False)
    return fig


def build_mc_distribution_chart(mc: MonteCarloResult) -> go.Figure:
    """Histogram of simulated net liquidity buffers; paths at or below the 5th percentile shaded as the tail."""
    vals = [v / money_divisor() for v in mc.net_buffer_samples]
    p05 = mc.p05_net_buffer / money_divisor()
    lo, hi = min(vals + [0.0]), max(vals)
    size = max((max(vals) - min(vals)) / 70.0, 0.01)
    bins = dict(start=min(vals) - size, end=hi + size, size=size)
    body = [v for v in vals if v > p05]
    tail = [v for v in vals if v <= p05]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=body, xbins=bins, name="Simulated paths", marker=dict(color=COLORS["accent_hover"]),
                               opacity=0.85, hovertemplate="%{x:$.2f}M: %{y} paths<extra></extra>"))
    fig.add_trace(go.Histogram(x=tail, xbins=bins, name="Worst 5% of paths", marker=dict(color=BREACH),
                               opacity=0.85, hovertemplate="%{x:$.2f}M: %{y} paths<extra></extra>"))
    markers = [
        # Each label gets its own row above the tallest bar, so labels never cover each other or a bar.
        (mc.p01_net_buffer / money_divisor(), f"1st percentile: {_mtext(mc.p01_net_buffer)}", BREACH, "dash", 1.0, "right"),
        (p05, f"5th percentile: {_mtext(mc.p05_net_buffer)}", BREACH, "dash", 0.92, "left"),
        (mc.mean_net_buffer / money_divisor(), f"Mean: {_mtext(mc.mean_net_buffer)}", COLORS["muted"], "dot", 0.84,
         "right"),
        (0.0, "$0 buffer", COLORS["text"], "solid", 0.76, "left"),
    ]
    for xv, label, color, dash, ypos, side in markers:
        fig.add_vline(x=xv, line=dict(color=color, dash=dash, width=1.2))
        fig.add_annotation(x=xv, y=ypos, xref="x", yref="paper", text=label, showarrow=False,
                           xanchor="left" if side == "left" else "right", xshift=4 if side == "left" else -4,
                           yanchor="top", font=dict(size=FONT_SIZES["small"], color=BREACH_TEXT if color == BREACH else color))
    apply_institutional_layout(fig, height=420, yaxis_title="Number of paths",
                               xaxis_title=f"Net liquidity buffer after {mc.horizon_days} trading days (USD M)")
    fig.update_layout(barmode="overlay", hovermode="closest", margin=dict(t=36))
    fig.update_xaxes(tickformat=MONEY_TICKS, range=[lo - size * 2, hi + size * 2])
    tallest = int(np.histogram(vals, bins=np.arange(bins["start"], bins["end"] + size, size))[0].max())
    fig.update_yaxes(range=[0, tallest * 1.4])
    return fig


def build_correlation_heatmap(mc: MonteCarloResult, specs: Mapping[str, CommoditySpec]) -> go.Figure:
    names = [specs[t].name for t in REQUIRED_TICKERS]
    z = [[mc.correlation[a][b] for b in REQUIRED_TICKERS] for a in REQUIRED_TICKERS]
    fig = go.Figure(
        go.Heatmap(
            x=names, y=names, z=z, zmin=-1, zmax=1, xgap=2, ygap=2,
            colorscale=[[0.0, SLATE[0]], [0.5, "#FFFFFF"], [1.0, COLORS["accent"]]],
            text=[[fmt_number(v) for v in row] for row in z], texttemplate="%{text}",
            textfont=dict(size=FONT_SIZES["small"], family=FONT_SANS), showscale=False,
            hovertemplate="%{y} / %{x}: %{z:+.3f}<extra></extra>",
        )
    )
    apply_institutional_layout(fig, height=320)
    fig.update_layout(hovermode="closest", margin=dict(l=64, r=8, t=8, b=32))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showline=False, ticks="", autotickangles=[0, 45])
    fig.layout.xaxis.tickangle = None   # let Plotly turn the names where they would touch
    return fig


def build_replay_chart(replay: HistoricalReplayResult, terms: FacilityTerms) -> go.Figure:
    """Three stacked panels: BB vs. limit/drawn, daily futures VM, 5-day stressed liquidity buffer."""
    df = replay.frame
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.42, 0.29, 0.29],
        subplot_titles=(
            "Borrowing base and limits (USD M)",
            "Daily variation margin (USD M, + = inflow)",
            "5-day stressed liquidity buffer (USD M)",
        ),
    )
    bb_m = df["borrowing_base"] / money_divisor()
    y_lo = min(float(bb_m.min()), terms.drawn_revolver / money_divisor()) * 0.97
    y_hi = max(float(bb_m.max()), terms.facility_limit / money_divisor()) * 1.02
    fig.add_trace(
        go.Scatter(x=df.index, y=bb_m, name="Borrowing base", mode="lines",
                   line=dict(color=ACCENT, width=1.8), hovertemplate="BB %{y:$,.2f}M<extra></extra>"),
        row=1, col=1,
    )
    fig.add_hrect(y0=y_lo, y1=terms.drawn_revolver / money_divisor(), fillcolor=ZONE_TINT["breach"], line_width=0,
                  layer="below", row=1, col=1)
    fig.add_hline(y=terms.facility_limit / money_divisor(), line=dict(color=COLORS["reference"], dash="dash", width=1.2),
                  row=1, col=1)
    fig.add_hline(y=terms.drawn_revolver / money_divisor(), line=dict(color=COLORS["text"], dash="dot", width=1.2), row=1, col=1)
    fig.add_annotation(x=0, xref="x domain", y=terms.facility_limit / money_divisor(), yref="y", xanchor="left",
                       yanchor="bottom", showarrow=False, text="Facility limit",
                       font=dict(size=FONT_SIZES["small"], color=COLORS["muted"]))
    fig.add_annotation(x=0, xref="x domain", y=terms.drawn_revolver / money_divisor(), yref="y", xanchor="left",
                       yanchor="top", showarrow=False, text="Drawn balance, collateral shortfall below",
                       font=dict(size=FONT_SIZES["small"], color=COLORS["text"]))
    vm = df["daily_vm"] / money_divisor()
    fig.add_trace(
        go.Bar(x=df.index, y=vm, name="Daily VM",
               marker=dict(color=[COLORS["accent_hover"] if v >= 0 else SLATE[0] for v in vm]),
               hovertemplate="VM %{y:$,.2f}M<extra></extra>"),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df["rolling_vm"] / money_divisor(), name="5-day net VM", mode="lines",
                   line=dict(color=COLORS["muted"], width=1.2), hovertemplate="5-day VM %{y:$,.2f}M<extra></extra>"),
        row=2, col=1,
    )
    buf = df["stressed_buffer"] / money_divisor()
    fig.add_trace(
        go.Scatter(x=df.index, y=buf.clip(lower=0.0), mode="lines", line=dict(width=0), fill="tozeroy",
                   fillcolor="rgba(0, 113, 227, 0.07)", showlegend=False, hoverinfo="skip"),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=buf.clip(upper=0.0), mode="lines", line=dict(width=0), fill="tozeroy",
                   fillcolor=SHORT_FILL, showlegend=False, hoverinfo="skip"),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=buf, name="Stressed buffer", mode="lines", line=dict(color=ACCENT, width=1.6),
                   hovertemplate="Buffer %{y:$,.2f}M<extra></extra>"),
        row=3, col=1,
    )
    fig.add_hline(y=0.0, line=dict(color=COLORS["reference"], width=1), row=3, col=1)
    apply_institutional_layout(fig, height=760)
    _left_titles(fig, 3)
    fig.update_layout(hovermode="x unified", showlegend=False, margin=dict(t=28, b=32))
    fig.update_yaxes(range=[y_lo, y_hi], row=1, col=1)
    fig.update_yaxes(tickformat=MONEY_TICKS)
    return fig


def build_hedge_frontier_chart(res: HedgeFrontierResult) -> go.Figure:
    """Two panels over hedge ratio: buffer in a +20% rally / -20% crash and worst case; unhedged crash loss."""
    x = [r * 100 for r in res.ratios]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, row_heights=[0.6, 0.4],
        subplot_titles=("Net liquidity buffer (USD M)", "Unhedged value lost in a 20% fall (USD M)"),
    )
    series = [
        ("Buffer in a +20% rally", res.buffer_up_20, ACCENT, "solid"),
        (f"Buffer in a {MINUS}20% crash", res.buffer_down_20, SLATE[0], "solid"),
        (f"Worst case across {MINUS}20% to +20%", res.min_buffer, PORTFOLIO_COLOR, "dot"),
    ]
    for name, ys, color, dash in series:
        fig.add_trace(go.Scatter(x=x, y=[v / money_divisor() for v in ys], mode="lines+markers", name=name,
                                 line=dict(color=color, width=2 if color == PORTFOLIO_COLOR else 1.6, dash=dash),
                                 marker=dict(size=4),
                                 hovertemplate=f"Hedge %{{x:.0f}}%<br>{name}: %{{y:$,.2f}}M<extra></extra>"),
                      row=1, col=1)
    fig.add_hline(y=0.0, line=dict(color=COLORS["reference"], width=1), row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=[v / money_divisor() for v in res.crash_value_loss], name="Unhedged loss",
                         marker=dict(color=SLATE[1]), showlegend=False,
                         hovertemplate="Hedge %{x:.0f}%<br>Loss %{y:$,.2f}M<extra></extra>"),
                  row=2, col=1)
    for xv, label, color, top in [(res.current_ratio * 100, f"Current {res.current_ratio:.0%}", COLORS["muted"], True),
                                  (res.recommended_ratio * 100, f"Liquidity-optimal {res.recommended_ratio:.0%}",
                                   COLORS["accent"], False)]:
        fig.add_vline(x=xv, line=dict(color=color, width=1.5, dash="dash" if color == COLORS["muted"] else "solid"))
        _note(fig, xv, label, color, top=top, row=1, align="right" if xv > 60 else "left")
    apply_institutional_layout(fig, height=520)
    _left_titles(fig, 2)
    fig.update_layout(hovermode="x unified", margin=dict(t=28, b=48),
                      legend=dict(y=1.06, yanchor="bottom", x=1.0, xanchor="right"))
    fig.update_xaxes(ticksuffix="%", range=[-2.5, 102.5])
    fig.update_xaxes(title=dict(text="Hedge ratio (futures as % of physical quantity)",
                                font=dict(size=FONT_SIZES["small"], color=COLORS["muted"])), row=2, col=1)
    fig.update_yaxes(tickformat=MONEY_TICKS)
    return fig


def build_runway_fan_chart(rw: RunwayResult) -> go.Figure:
    """Percentile fan of the simulated net liquidity buffer by trading day."""
    days = rw.days
    p = {k: [v / money_divisor() for v in vals] for k, vals in rw.percentiles.items()}
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=days, y=p["p95"], mode="lines", line=dict(width=0), hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=days, y=p["p5"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=FAN_OUTER, name="5th to 95th percentile",
                             hovertemplate="Day %{x}: 5th pct %{y:$,.2f}M<extra></extra>"))
    fig.add_trace(go.Scatter(x=days, y=p["p75"], mode="lines", line=dict(width=0), hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=days, y=p["p25"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=FAN_INNER, name="25th to 75th percentile",
                             hovertemplate="Day %{x}: 25th pct %{y:$,.2f}M<extra></extra>"))
    fig.add_trace(go.Scatter(x=days, y=p["p50"], mode="lines", line=dict(color=COLORS["accent"], width=2.4),
                             name="Median",
                             hovertemplate="Day %{x}: median %{y:$,.2f}M<extra></extra>"))
    fig.add_hline(y=0.0, line=dict(color=COLORS["reference"], width=1))
    apply_institutional_layout(fig, height=360, yaxis_title="Net liquidity buffer (USD M)",
                               xaxis_title="Trading days from today")
    fig.update_layout(hovermode="x unified", margin=dict(t=36))
    fig.update_xaxes(nticks=11)
    fig.update_yaxes(tickformat=MONEY_TICKS)
    return fig


def build_runway_breach_chart(rw: RunwayResult) -> go.Figure:
    """Cumulative probability that the buffer has gone below zero by each trading day."""
    fig = go.Figure(go.Scatter(
        x=rw.days, y=[v * 100 for v in rw.prob_breached_by_day], mode="lines", line_shape="hv",
        line=dict(color=ACCENT, width=2.4), fill="tozeroy", fillcolor=FAN_OUTER, name="Probability",
        hovertemplate="By day %{x}: %{y:.2f}% of paths<extra></extra>",
    ))
    top = max([v * 100 for v in rw.prob_breached_by_day] + [1.0])
    apply_institutional_layout(fig, height=360, yaxis_title="Paths with a shortfall (%)",
                               xaxis_title="Trading days from today")
    fig.update_layout(showlegend=False, hovermode="x unified", margin=dict(t=12))
    fig.update_xaxes(nticks=11)
    fig.update_yaxes(ticksuffix="%", range=[0, top * 1.15])
    return fig


def build_crisis_replay_chart(res: CrisisReplayResult, specs: Mapping[str, CommoditySpec],
                              terms: FacilityTerms) -> go.Figure:
    """Observed price moves (top) and the modelled borrowing base and net liquidity buffer (below)."""
    df = res.frame
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.36, 0.32, 0.32],
        subplot_titles=(
            "Observed: futures price move since episode start (%)",
            "Modelled: borrowing base vs. facility limit and drawn balance (USD M)",
            "Modelled: net liquidity buffer (USD M)",
        ),
    )
    for t in res.covered_tickers:
        fig.add_trace(go.Scatter(
            x=df.index, y=df[f"move_{t}"] * 100, mode="lines", name=specs[t].name,
            line=dict(color=COMMODITY_COLORS.get(t, PORTFOLIO_COLOR), width=1.6, dash=COMMODITY_DASH.get(t, "solid")),
            hovertemplate=f"{specs[t].name} %{{y:+.1f}}%<extra></extra>"), row=1, col=1)
    fig.add_hline(y=0.0, line=dict(color=COLORS["border"], width=1), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["shocked_bb"] / money_divisor(), mode="lines", name="Borrowing base",
                             line=dict(color=ACCENT, width=1.8), showlegend=False,
                             hovertemplate="BB %{y:$,.2f}M<extra></extra>"), row=2, col=1)
    fig.add_hline(y=terms.facility_limit / money_divisor(), line=dict(color=COLORS["reference"], dash="dash", width=1.2),
                  row=2, col=1)
    fig.add_hline(y=terms.drawn_revolver / money_divisor(), line=dict(color=COLORS["text"], dash="dot", width=1.2), row=2, col=1)
    for level, text, side, color in ((terms.facility_limit, "Facility limit", "bottom", COLORS["muted"]),
                                     (terms.drawn_revolver, "Drawn balance", "top", COLORS["text"])):
        fig.add_annotation(x=0, xref="x2 domain", y=level / money_divisor(), yref="y2", xanchor="left", yanchor=side,
                           showarrow=False, text=text, font=dict(size=FONT_SIZES["small"], color=color))
    nlb = df["net_liquidity_buffer"] / money_divisor()
    fig.add_trace(go.Scatter(x=df.index, y=nlb.clip(lower=0.0), mode="lines", line=dict(width=0), fill="tozeroy",
                             fillcolor="rgba(0, 113, 227, 0.07)", showlegend=False, hoverinfo="skip"), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=nlb.clip(upper=0.0), mode="lines", line=dict(width=0), fill="tozeroy",
                             fillcolor=SHORT_FILL, showlegend=False, hoverinfo="skip"), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=nlb, mode="lines", name="Net buffer", showlegend=False,
                             line=dict(color=ACCENT, width=1.6),
                             customdata=[regime_label(r) for r in df["regime"]],
                             hovertemplate="Buffer %{y:$,.2f}M (%{customdata})<extra></extra>"), row=3, col=1)
    fig.add_hline(y=0.0, line=dict(color=COLORS["reference"], width=1), row=3, col=1)
    apply_institutional_layout(fig, height=760)
    _left_titles(fig, 3)
    fig.update_layout(hovermode="x unified", margin=dict(t=28, b=32),
                      legend=dict(y=1.04, yanchor="bottom", x=1.0, xanchor="right"))
    fig.update_yaxes(ticksuffix="%", row=1, col=1)
    fig.update_yaxes(tickformat=MONEY_TICKS, row=2, col=1)
    fig.update_yaxes(tickformat=MONEY_TICKS, row=3, col=1)
    return fig


# ---- Advanced model charts ---------------------------------------------------------------------------------

def build_margin_contribution_chart(adv) -> go.Figure:
    """Per-commodity margin cash: variation margin paid, additional initial margin (stacked), VM received."""
    lines = adv.lines
    names = [ln.name for ln in lines]
    vm_paid = [max(0.0, -ln.vm_cash) / money_divisor() for ln in lines]
    vm_recv = [-max(0.0, ln.vm_cash) / money_divisor() for ln in lines]
    im_inc = [max(0.0, ln.im_required_1 - ln.im_required_0) / money_divisor() for ln in lines]
    fig = go.Figure()
    for label, vals, color in [("Variation margin paid", vm_paid, SLATE[0]), ("Additional initial margin", im_inc, SLATE[1]),
                               ("Variation margin received", vm_recv, COLORS["accent_hover"])]:
        fig.add_trace(go.Bar(y=names, x=vals, name=label, orientation="h", marker=dict(color=color),
                             hovertemplate=f"%{{y}}<br>{label}: %{{x:$,.2f}}M<extra></extra>"))
    fig.add_vline(x=0.0, line=dict(color=COLORS["border"], width=1))
    apply_institutional_layout(fig, height=320, xaxis_title="USD millions (outflows right, inflows left)")
    fig.update_layout(barmode="relative", hovermode="closest", margin=dict(l=72, t=36))
    fig.update_xaxes(tickformat=MONEY_TICKS, showgrid=True, gridcolor=COLORS["grid"])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def build_economic_pnl_chart(adv) -> go.Figure:
    """Per-commodity economic P&L: physical inventory, futures hedge and combined (economic, not cash)."""
    names = [ln.name for ln in adv.lines]
    series = [
        ("Physical inventory", [ln.physical_pnl for ln in adv.lines], SLATE[1]),
        ("Futures hedge (= variation margin)", [ln.futures_pnl for ln in adv.lines], COLORS["accent_hover"]),
        ("Combined", [ln.physical_pnl + ln.futures_pnl for ln in adv.lines], PORTFOLIO_COLOR),
    ]
    fig = go.Figure()
    for label, vals, color in series:
        fig.add_trace(go.Bar(x=names, y=[v / money_divisor() for v in vals], name=label, marker=dict(color=color),
                             hovertemplate=f"%{{x}}<br>{label}: %{{y:$,.2f}}M<extra></extra>"))
    fig.add_hline(y=0.0, line=dict(color=COLORS["border"], width=1))
    apply_institutional_layout(fig, height=320, yaxis_title="USD millions")
    fig.update_layout(barmode="group", hovermode="closest", margin=dict(t=36))
    fig.update_yaxes(tickformat=MONEY_TICKS)
    return fig


def build_pareto_chart(res: HedgeFrontierResult) -> go.Figure:
    """Worst-case liquidity buffer against unhedged crash loss for each hedge ratio (no weights)."""
    x = [v / money_divisor() for v in res.crash_value_loss]
    y = [v / money_divisor() for v in res.min_buffer]
    labels = [f"{r:.0%}" for r in res.ratios]
    # Label every quarter only (hover names every ratio): closer labels run into each other on a phone.
    # The two branches form an inverted V; labels go to the outer side of the dominated branch and the inner side
    # of the efficient one, away from the line and the y axis.
    shown = [abs(r * 4 - round(r * 4)) < 1e-9 for r in res.ratios]
    eff = res.pareto_efficient
    fig = go.Figure()
    for efficient, name, pos, color, marker, mode in (
        (False, "Dominated", "top right", COLORS["muted"], dict(color=SLATE[1], size=8), "markers+text"),
        (True, "Pareto-efficient", "bottom right", COLORS["accent"], dict(color=COLORS["accent"], size=8),
         "lines+markers+text"),
    ):
        idx = [i for i, e in enumerate(eff) if e == efficient]
        fig.add_trace(go.Scatter(
            x=[x[i] for i in idx], y=[y[i] for i in idx], mode=mode, name=name,
            text=[labels[i] if shown[i] else "" for i in idx], customdata=[labels[i] for i in idx],
            textposition=pos, textfont=dict(size=FONT_SIZES["small"], color=color), marker=marker,
            line=dict(color=COLORS["accent"], width=1.5),
            hovertemplate="Hedge %{customdata}<br>Crash loss %{x:$,.2f}M<br>Worst buffer %{y:$,.2f}M<extra></extra>"))
    fig.add_hline(y=0.0, line=dict(color=COLORS["reference"], width=1))
    apply_institutional_layout(fig, height=380, yaxis_title="Worst-case buffer (USD M)",
                               xaxis_title="Unhedged value lost in a 20% fall (USD M)")
    span_x = max(max(x) - min(x), 1e-6) if x else 1.0
    span_y = max(max(y) - min(y), 1e-6) if y else 1.0
    fig.update_layout(hovermode="closest", margin=dict(t=36))
    # Pad both axes so the percentage labels beside the outermost points stay inside the plot area.
    fig.update_xaxes(tickformat=MONEY_TICKS, showgrid=True, gridcolor=COLORS["grid"],
                     range=[min(x) - span_x * 0.12, max(x) + span_x * 0.1] if x else None)
    fig.update_yaxes(tickformat=MONEY_TICKS, range=[min(y) - span_y * 0.06, max(y + [0.0]) + span_y * 0.12] if y else None)
    return fig


def build_ledger_chart(df: pd.DataFrame, terms: FacilityTerms) -> go.Figure:
    """Daily ledger: cash and liquidity; daily cash flows; facility usage. Day 0 is the opening position."""
    d = df["day"]
    u = money_divisor()
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.36, 0.36, 0.28],
                        subplot_titles=("Cash and unpaid obligations (USD M)",
                                        "Daily cash flows (USD M, + = in)",
                                        "Revolver and margin line drawn (USD M)"))
    fig.add_trace(go.Scatter(x=d, y=df["available_liquidity"] / u, name="Available liquidity",
                             line=dict(color=COLORS["accent"], width=1.8), mode="lines+markers", marker=dict(size=4),
                             hovertemplate="Day %{x}: liquidity %{y:$,.2f}M<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d, y=df["cash"] / u, name="Cash", line=dict(color=PORTFOLIO_COLOR, width=1.6),
                             hovertemplate="Day %{x}: cash %{y:$,.2f}M<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=d, y=-df["shortfall"] / u, name="Unpaid obligation", marker=dict(color=BREACH),
                         hovertemplate="Day %{x}: unpaid %{y:$,.2f}M<extra></extra>"), row=1, col=1)
    fig.add_hline(y=0.0, line=dict(color=COLORS["border"], width=1), row=1, col=1)
    flows = [
        ("VM paid", -df["vm_paid"], SLATE[0]), ("Initial margin posted", -df["im_posted"], SLATE[1]),
        ("Cure and interest", -(df["cure_paid"] + df["interest"]), COLORS["text_secondary"]),
        ("VM received", df["vm_received"] + df["im_released"], ACCENT),
        ("Collections", df["collections"], COLORS["accent_hover"]),
        ("Funding arrived", df["revolver_arrival"] + df["margin_line_arrival"], "#B9D6F5"),
    ]
    for label, vals, color in flows:
        fig.add_trace(go.Bar(x=d, y=vals / u, name=label, marker=dict(color=color),
                             hovertemplate=f"Day %{{x}}: {label} %{{y:$,.2f}}M<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=d, y=df["revolver_drawn"] / u, name="Revolver drawn",
                             line=dict(color=PORTFOLIO_COLOR, width=1.6),
                             hovertemplate="Day %{x}: revolver %{y:$,.2f}M<extra></extra>"), row=3, col=1)
    fig.add_trace(go.Scatter(x=d, y=df["permitted_borrowing"] / u, name="Permitted borrowing",
                             line=dict(color=COLORS["reference"], width=1.2, dash="dash"),
                             hovertemplate="Day %{x}: permitted %{y:$,.2f}M<extra></extra>"), row=3, col=1)
    fig.add_trace(go.Scatter(x=d, y=df["margin_line_drawn"] / u, name="Margin line drawn",
                             line=dict(color=ACCENT, width=1.4),
                             hovertemplate="Day %{x}: margin line %{y:$,.2f}M<extra></extra>"), row=3, col=1)
    apply_institutional_layout(fig, height=720)
    _left_titles(fig, 3)
    fig.update_layout(barmode="relative", hovermode="x unified", margin=dict(t=28, b=120),
                      legend=dict(orientation="h", y=-0.12, yanchor="top", x=0.0, xanchor="left"))
    fig.update_xaxes(title=dict(text="Business day", font=dict(size=FONT_SIZES["small"], color=COLORS["muted"])), row=3, col=1)
    fig.update_yaxes(tickformat=MONEY_TICKS)
    return fig


def build_liquidity_fan_chart(days: Sequence[int], pct: Mapping[str, Sequence[float]], ylabel: str) -> go.Figure:
    """Percentile fan (5-95, 25-75, median) of a USD series by day."""
    u = money_divisor()
    p = {k: [v / u for v in vals] for k, vals in pct.items()}
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=days, y=p["p95"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=days, y=p["p5"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=FAN_OUTER, name="5th to 95th percentile",
                             hovertemplate="Day %{x}: 5th pct %{y:$,.2f}M<extra></extra>"))
    fig.add_trace(go.Scatter(x=days, y=p["p75"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=days, y=p["p25"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=FAN_INNER, name="25th to 75th percentile",
                             hovertemplate="Day %{x}: 25th pct %{y:$,.2f}M<extra></extra>"))
    fig.add_trace(go.Scatter(x=days, y=p["p50"], mode="lines", line=dict(color=COLORS["accent"], width=2.4),
                             name="Median", hovertemplate="Day %{x}: median %{y:$,.2f}M<extra></extra>"))
    fig.add_hline(y=0.0, line=dict(color=COLORS["reference"], width=1))
    apply_institutional_layout(fig, height=340, yaxis_title=ylabel, xaxis_title="Business day")
    fig.update_layout(hovermode="x unified", margin=dict(t=36))
    fig.update_yaxes(tickformat=MONEY_TICKS)
    return fig


def build_probability_chart(days: Sequence[int], probs: Sequence[float], ylabel: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=list(days), y=[v * 100 for v in probs], mode="lines", line_shape="hv",
                               line=dict(color=ACCENT, width=2.4), fill="tozeroy", fillcolor=FAN_OUTER,
                               hovertemplate="By day %{x}: %{y:.2f}%<extra></extra>"))
    top = max([v * 100 for v in probs] + [1.0])
    apply_institutional_layout(fig, height=340, yaxis_title=ylabel, xaxis_title="Business day")
    fig.update_layout(showlegend=False, hovermode="x unified", margin=dict(t=12))
    fig.update_yaxes(ticksuffix="%", range=[0, top * 1.15])
    return fig


def build_backtest_chart(frame: pd.DataFrame) -> go.Figure:
    """Forecast 5-day margin outflow quantile against the realized outflow; breaches marked."""
    u = money_divisor()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=frame["date"], y=frame["forecast_outflow"] / u, name="Forecast outflow (quantile)",
                             line=dict(color=COLORS["accent"], width=1.6),
                             hovertemplate="%{x|%Y-%m-%d}: forecast %{y:$,.2f}M<extra></extra>"))
    fig.add_trace(go.Scatter(x=frame["date"], y=frame["realized_outflow"] / u, name="Realized outflow",
                             line=dict(color=SLATE[0], width=1.1),
                             hovertemplate="%{x|%Y-%m-%d}: realized %{y:$,.2f}M<extra></extra>"))
    br = frame[frame["breach"]]
    fig.add_trace(go.Scatter(x=br["date"], y=br["realized_outflow"] / u, mode="markers", name="Breach",
                             marker=dict(color=BREACH, size=6),
                             hovertemplate="%{x|%Y-%m-%d}: breach %{y:$,.2f}M<extra></extra>"))
    fig.add_hline(y=0.0, line=dict(color=COLORS["border"], width=1))
    apply_institutional_layout(fig, height=300, yaxis_title="5-day hedge margin outflow (USD M)")
    fig.update_layout(hovermode="x unified", margin=dict(t=36))
    fig.update_yaxes(tickformat=MONEY_TICKS)
    return fig
