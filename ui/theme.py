"""Single source of truth for the workbench's visual system.

Tokens here mirror `.streamlit/config.toml`. Streamlit's native theme handles widgets, tabs, tables and
fonts; the CSS below only styles the few custom HTML elements (header, verdict panels, briefing,
audit rows) and the keyed `panel_*` containers that hold charts.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import plotly.graph_objects as go
import streamlit as st

from core.schemas import LiquidityRegime

COLORS: dict[str, str] = {
    "canvas": "#F5F5F7",
    "surface": "#FFFFFF",
    "sidebar": "#FBFBFD",
    "track": "#E8E8ED",
    "border": "#E5E5EA",
    "grid": "#EBEBEF",
    "text": "#1D1D1F",
    "text_secondary": "#424245",
    "muted": "#6E6E73",
    "accent": "#0071E3",
    "accent_text": "#0060C2",  # small blue text on grey surfaces: 4.5 to 1 or better
    "accent_hover": "#5AA2F0",
    "accent_soft": "#E8F1FC",
    "neutral_fill": "#D2D2D7",
    "neutral_light": "#EDEDF0",
    "reference": "#6E6E73",
    "hero_start": "#0A1426",
    "hero_end": "#16325C",
}

# Soft, layered shadows in the style of macOS cards: a hairline contact shadow plus a wide, faint ambient one.
SHADOW = {
    "card": "0 0 0 1px rgba(0, 0, 0, 0.03), 0 1px 2px rgba(0, 0, 0, 0.04), 0 6px 20px rgba(0, 0, 0, 0.04)",
    "raised": "0 0 0 1px rgba(0, 0, 0, 0.03), 0 4px 10px rgba(0, 0, 0, 0.05), 0 18px 40px rgba(0, 0, 0, 0.08)",
    "control": "0 1px 2px rgba(0, 0, 0, 0.10), 0 3px 8px rgba(0, 0, 0, 0.06)",
}

RADIUS = {"control": 12, "card": 20, "panel": 22, "hero": 28}
TOP_BAR = 44  # height of the slim Streamlit top bar in px
SCENARIO_BAR = 72  # height of the scenario bar on wide screens in px
STICKY_TABS = TOP_BAR + SCENARIO_BAR + 8
EASE = "cubic-bezier(0.25, 0.8, 0.25, 1)"

# Semantic risk states: (text colour, background colour). Use only where the model defines the state.
STATUS: dict[str, tuple[str, str]] = {
    "healthy": ("#166534", "#ECFDF3"),
    "caution": ("#9A3412", "#FFF7ED"),
    "breach": ("#991B1B", "#FEF2F2"),
    "neutral": ("#475569", "#F1F5F9"),
}

# Chart marks for the same states: softer than the text colours, which are too heavy for large bars and fills.
MARK: dict[str, str] = {"healthy": "#3C9A68", "caution": "#D98A3A", "breach": "#D2564E"}
# Durations in ms. Every use is switched off under prefers-reduced-motion (see the end of the CSS and ui/motion.py).
MOTION = {"bar": 350, "count": 400, "regime": 250, "tab": 200, "content": 180, "feedback": 100, "hover": 160,
          "progress": 2500, "case_study": 14000}
RISE = 8  # px that new content travels while it fades in
# The six text sizes of the app: five in px, and one fluid size for the headline figure. Charts use "small" and "body".
FONT_SIZES = {"small": 12, "body": 14, "title": 17, "heading": 20, "figure": 26}
FONT_DISPLAY = "clamp(42px, 5.2vw, 64px)"
# Quiet series colours shared by every chart, dark to light.
SLATE = ("#8E9BB0", "#C5CEDB", "#E3E8EF")
FAN_OUTER, FAN_INNER = "rgba(0, 113, 227, 0.10)", "rgba(0, 113, 227, 0.22)"
# Segments of the liquidity runway on the dark verdict panel. Red and green stay reserved for the gap.
RUNWAY_SOURCES = ("#8EC5FF", "#4B95E8", "#2F6DB5", "#5E86B8", "#B9D6F5")
RUNWAY_USES = ("#F0D9B0", "#CDB384", "#A48F6B", "#857760")

REGIME_STATUS: dict[LiquidityRegime, str] = {
    LiquidityRegime.HEALTHY: "healthy",
    LiquidityRegime.MARGIN_TRAP_WARNING: "caution",
    LiquidityRegime.BB_DEFICIENCY_WARNING: "caution",
    LiquidityRegime.CRITICAL_SQUEEZE: "breach",
}

REGIME_LABELS: dict[LiquidityRegime, str] = {
    LiquidityRegime.HEALTHY: "Healthy",
    LiquidityRegime.MARGIN_TRAP_WARNING: "Margin trap",
    LiquidityRegime.BB_DEFICIENCY_WARNING: "BB deficiency",
    LiquidityRegime.CRITICAL_SQUEEZE: "Critical squeeze",
}

# Plain names for the shaded zones of the buffer charts.
ZONE_LABELS: dict[LiquidityRegime, str] = {
    LiquidityRegime.HEALTHY: "Healthy",
    LiquidityRegime.MARGIN_TRAP_WARNING: "Margin<br>trap",
    LiquidityRegime.BB_DEFICIENCY_WARNING: "Collateral<br>shortfall",
    LiquidityRegime.CRITICAL_SQUEEZE: "Out of<br>cash",
}
MARGIN_TRAP_DEFINITION = ("Margin trap: prices rise, the hedges need cash today, and the matching gain on the stored "
                          "goods arrives only when they are sold.")

COMMODITY_COLORS: dict[str, str] = {
    "GC=F": "#9B8018",
    "HG=F": "#AA5C35",
    "LBR=F": "#386A52",
    "CC=F": "#6D4A3C",
    "KC=F": "#3E2C23",
    "SB=F": "#7C8DA6",
}
COMMODITY_DASH: dict[str, str] = {"GC=F": "solid", "HG=F": "dash", "LBR=F": "dot", "CC=F": "dashdot",
                                  "KC=F": "longdash", "SB=F": "longdashdot"}
PORTFOLIO_COLOR = "#1D1D1F"

HOUSE_NAME = "Lademacher Commodities"
AUTHOR = {
    "name": "Tjark Lademacher",
    "bio": "Commodity trade finance and risk analytics",
    "github": "https://github.com/tjarklademacher-cloud",
    "repo": "https://github.com/tjarklademacher-cloud/commodity-liquidity-workbench",
}

FONT_SANS = ("-apple-system, BlinkMacSystemFont, SF Pro Text, SF Pro Display, Inter, Segoe UI, Helvetica Neue, "
             "Helvetica, Arial, sans-serif")
FONT_MONO = "SF Mono, SFMono-Regular, JetBrains Mono, Menlo, Consolas, monospace"

SPACE = {"xs": 4, "s": 8, "m": 12, "l": 16, "xl": 24, "xxl": 32}

_PLOTLY_CONFIG: dict = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["zoom2d", "pan2d", "lasso2d", "select2d", "autoScale2d", "resetScale2d", "zoomIn2d",
                               "zoomOut2d", "toggleSpikelines", "hoverClosestCartesian", "hoverCompareCartesian"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}
# Axis money format. The symbol comes from the Plotly locale, so the sign goes before the currency.
MONEY_TICKS = "$,~f"


def plotly_config() -> dict:
    """Figure config with the reporting currency as Plotly's currency symbol."""
    symbol = display_currency().symbol
    if symbol == "$":
        return dict(_PLOTLY_CONFIG)
    return {**_PLOTLY_CONFIG, "locale": "reporting",
            "locales": {"reporting": {"format": {"currency": [symbol, ""]}}}}


# Display names for the core waterfall step labels (the model's own labels are left unchanged).
BRIDGE_LABELS: dict[str, str] = {
    "Gross Inventory": "Gross inventory",
    "Inv. Haircuts": "Inventory haircuts",
    "Eligible Inventory": "Eligible inventory",
    "Gross AR": "Gross receivables",
    "Dilution Reserve": "Dilution reserve",
    "AR Haircuts": "Receivable advance haircuts",
    "Conc. Cutback": "Concentration cutback",
    "Final Borrowing Base": "Borrowing base",
}


def bridge_label(label: str) -> str:
    if label.startswith("Aging >"):
        return f"Aged over {label.removeprefix('Aging >').removesuffix('d')} days"
    return BRIDGE_LABELS.get(label, label)


def wrap_label(name: str, width: int = 14) -> str:
    """Break a long axis label into two balanced lines at a word boundary (Plotly line break)."""
    words = name.split()
    if len(name) <= width or len(words) < 2:
        return name
    best = min(range(1, len(words)), key=lambda k: abs(len(" ".join(words[:k])) - len(" ".join(words[k:]))))
    return " ".join(words[:best]) + "<br>" + " ".join(words[best:])


def regime_label(regime: LiquidityRegime | str) -> str:
    return REGIME_LABELS[LiquidityRegime(str(regime))]


def regime_status(regime: LiquidityRegime | str) -> str:
    return REGIME_STATUS[LiquidityRegime(str(regime))]


def apply_institutional_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
    yaxis_title: str = "",
    xaxis_title: str = "",
) -> go.Figure:
    """Shared Plotly styling. Titles normally live in the surrounding panel, so `title` defaults to none."""
    top = 44 if title else 12
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, font=dict(size=FONT_SIZES["body"], color=COLORS["text"], family=FONT_SANS), x=0.0,
                   xanchor="left") if title else None,
        height=height,
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(family=FONT_SANS, size=FONT_SIZES["small"], color=COLORS["text_secondary"]),
        margin=dict(l=56, r=16, t=top, b=44),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=COLORS["text"], bordercolor=COLORS["text"], align="left",
                        font=dict(color="#FFFFFF", family=FONT_SANS, size=FONT_SIZES["small"])),
        hoverdistance=24,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0.0,
                    bgcolor="rgba(0, 0, 0, 0)", font=dict(size=FONT_SIZES["small"], color=COLORS["text_secondary"]),
                    itemclick="toggleothers"),
        modebar=dict(bgcolor="rgba(0, 0, 0, 0)", color="#B4B4BB", activecolor=COLORS["accent"]),
        bargap=0.32,
        barcornerradius=4,
    )
    # No default nticks: Plotly then spaces ticks by the available width, and category names are never dropped.
    # automargin lets Plotly grow a margin to fit tick labels and axis titles instead of clipping them.
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor=COLORS["border"], ticks="outside",
                     tickcolor="rgba(0, 0, 0, 0)", ticklen=6, tickfont=dict(size=FONT_SIZES["small"], color=COLORS["muted"]),
                     automargin=True, showspikes=False, tickangle=0)
    fig.update_yaxes(showgrid=True, gridcolor=COLORS["grid"], zeroline=False, showline=False,
                     tickfont=dict(size=FONT_SIZES["small"], color=COLORS["muted"]), automargin=True)
    if yaxis_title:
        fig.update_yaxes(title=dict(text=yaxis_title, font=dict(size=FONT_SIZES["small"], color=COLORS["muted"]), standoff=8))
    if xaxis_title:
        fig.update_xaxes(title=dict(text=xaxis_title, font=dict(size=FONT_SIZES["small"], color=COLORS["muted"]), standoff=8))
    return fig


def inject_custom_css() -> None:
    """CSS for custom HTML elements, keyed panel containers and a light, rounded finish on native widgets.

    Colours, fonts and base radii come from the native theme (`.streamlit/config.toml`); this layer adds the
    card surfaces, the segmented tab control, pill buttons, focus rings and hover depth.
    """
    c = COLORS
    sh = SHADOW
    m = MOTION
    f = FONT_SIZES
    r = RADIUS
    st.markdown(
        f"""
<style>
/* Page frame: narrower side padding so charts and tables get the room at common laptop widths. */
.block-container {{ padding: {TOP_BAR + 8}px 2rem 3rem 2rem; max-width: 1480px; }}
html {{ scroll-behavior: smooth; }}
html, body, [data-testid="stApp"] {{ -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;
  text-rendering: optimizeLegibility; }}
[data-testid="stApp"], [data-testid="stApp"] p, [data-testid="stApp"] li, [data-testid="stApp"] label,
[data-testid="stApp"] h1, [data-testid="stApp"] h2, [data-testid="stApp"] h3, [data-testid="stApp"] button,
[data-testid="stApp"] input, [data-testid="stApp"] textarea {{ font-family: {FONT_SANS}; }}
[data-testid="stApp"] h1, [data-testid="stApp"] h2, [data-testid="stApp"] h3 {{ letter-spacing: -0.02em; }}
@media (max-width: 900px) {{ .block-container {{ padding-left: 1rem; padding-right: 1rem; }} }}
.nowrap {{ white-space: nowrap; }}
.num, .kpi .value {{ font-variant-numeric: tabular-nums; }}
/* Native labels and captions sit on the same size scale as the custom HTML. */
[data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBar"] p, [data-testid="stRadioOption"] p,
[data-testid="stCheckbox"] p, [data-testid="stButton"] p, [data-testid="stDownloadButton"] p,
[data-testid="stPopover"] button p, [data-testid="stSidebar"] summary p {{ font-size: {f["small"]}px; }}
[data-testid="stDataFrame"] {{ font-variant-numeric: tabular-nums; }}
[data-testid="stMain"] [data-testid="stHorizontalBlock"] {{ gap: 1.1rem; }}
::selection {{ background: {c["accent_soft"]}; }}

/* Top bar: slim and solid, so scrolled content never shows through behind the scenario bar. */
[data-testid="stHeader"] {{ height: {TOP_BAR}px; min-height: {TOP_BAR}px; background: {c["canvas"]}; }}

/* Sidebar: a quiet white column with a hairline edge, like a macOS source list. */
[data-testid="stSidebar"] {{ border-right: 1px solid {c["border"]}; }}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{ padding-top: 1.5rem; }}

/* Chart menu: download and full screen, bottom right, only on hover or focus, so it never covers a legend. */
.stPlotlyChart .modebar-container {{ top: auto !important; bottom: 2px; width: auto !important; opacity: 0;
  transition: opacity {m["hover"]}ms ease; }}
.stPlotlyChart:hover .modebar-container, .stPlotlyChart:focus-within .modebar-container {{ opacity: 1; }}
.stPlotlyChart .modebar {{ position: static !important; display: flex; border-radius: 999px; padding: 0 6px;
  background: {c["surface"]} !important; box-shadow: 0 0 0 1px {c["border"]}; }}
.stPlotlyChart .modebar-btn::before {{ display: none !important; }}
.stPlotlyChart .modebar-btn::after {{ top: auto !important; bottom: 130% !important; }}

/* Scrollbars: thin and rounded. */
* {{ scrollbar-width: thin; scrollbar-color: rgba(0, 0, 0, 0.18) transparent; }}
::-webkit-scrollbar {{ width: 10px; height: 10px; }}
::-webkit-scrollbar-thumb {{ background: rgba(0, 0, 0, 0.16); border-radius: 999px; border: 3px solid transparent;
  background-clip: content-box; }}
::-webkit-scrollbar-thumb:hover {{ background-color: rgba(0, 0, 0, 0.28); }}

/* Sections: a segmented control. A grey track holds the five sections; the active one is a raised white pill.
   The bar stays in view under the scenario bar. A canvas-coloured shadow, clipped to the bar's own height, gives it
   a solid full-width background so nothing shows through beside it. */
[data-testid="stTabs"] [role="tablist"] {{
  gap: 2px; flex-wrap: wrap; position: sticky; top: {STICKY_TABS}px; z-index: 20; width: fit-content; max-width: 100%;
  padding: 4px; margin-bottom: 6px; border-radius: 22px; overflow: visible;
  background: {c["track"]}; border: none; box-shadow: 0 0 0 100vmax {c["canvas"]}; clip-path: inset(-8px -100vmax);
}}
.st-key-tabs_main > div > [role="tablist"]::after, .st-key-tabs_main > [role="tablist"]::after {{ display: none; }}
[data-testid="stTabs"] [role="tab"] {{
  border-radius: 999px; padding: 7px 20px; height: auto; white-space: nowrap; background: transparent;
  transition: background {m["tab"]}ms {EASE}, box-shadow {m["tab"]}ms {EASE}, transform {m["hover"]}ms {EASE};
}}
[data-testid="stTabs"] [role="tab"] p {{ font-size: {f["body"]}px; font-weight: 500; color: {c["text_secondary"]};
  transition: color {m["tab"]}ms {EASE}; }}
@media (max-width: 640px) {{ [data-testid="stTabs"] [role="tab"] {{ padding: 6px 8px; }}
  [data-testid="stTabs"] [role="tablist"] {{ gap: 0; }}
  [data-testid="stTabs"] [role="tab"] p {{ font-size: {f["body"]}px; }} }}
[data-testid="stTabs"] [role="tab"]:hover {{ background: rgba(255, 255, 255, 0.6); }}
[data-testid="stTabs"] [role="tab"]:hover p {{ color: {c["text"]}; }}
[data-testid="stTabs"] [role="tab"]:active {{ transform: scale(0.97); }}
/* The white pill is one element that slides to the selected tab. */
[data-testid="stTabs"] .react-aria-SelectionIndicator {{ display: block; inset: 0; width: 100%; height: 100%;
  z-index: -1; border-radius: 999px; background: {c["surface"]} !important; box-shadow: {sh["control"]};
  transition: translate {m["tab"]}ms {EASE}, width {m["tab"]}ms {EASE}; }}
[data-testid="stTabs"] [data-testid="stTabs"] .react-aria-SelectionIndicator {{ inset: auto 0 0 0; height: 2px;
  z-index: 0; border-radius: 2px; background: {c["accent"]} !important; box-shadow: none; }}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {{ color: {c["text"]}; font-weight: 600; }}
[data-testid="stTabs"] [role="tab"]:focus-visible {{ outline: none; box-shadow: 0 0 0 3px rgba(0, 113, 227, 0.35); }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] {{ display: none; }}
[data-testid="stTabs"] [role="tabpanel"] {{ padding-top: 14px; }}
/* New content fades in with a small rise. Elements that only change value stay in place and do not move. */
[role="tabpanel"] [class*="st-key-panel_"], [role="tabpanel"] .kpi, [role="tabpanel"] .st-key-hero {{
  transition: opacity {m["content"]}ms ease-out, transform {m["content"]}ms ease-out; }}
@starting-style {{
  [role="tabpanel"] [class*="st-key-panel_"], [role="tabpanel"] .kpi, [role="tabpanel"] .st-key-hero {{
    opacity: 0; transform: translateY({RISE}px); }}
}}

/* Loading: a thin line answers at once and old values dim until the new ones arrive. */
[data-testid="stApp"]::before {{ content: ""; position: fixed; top: 0; left: 0; height: 3px; width: 0; opacity: 0;
  background: {c["accent"]}; z-index: 1000000; pointer-events: none;
  transition: opacity {m["tab"]}ms ease-out, width 0ms linear {m["tab"]}ms; }}
[data-testid="stApp"][data-test-script-state="running"]::before {{ width: 92%; opacity: 1;
  transition: opacity {m["feedback"]}ms ease-out, width {m["progress"]}ms ease-out; }}
[data-testid="stStatusWidget"] {{ display: none; }}
[data-testid="stElementContainer"][data-stale="true"] {{ opacity: 0.55 !important;
  transition: opacity {m["feedback"]}ms ease-out !important; }}
[data-testid="stTabs"] [data-testid="stTabs"] [role="tablist"] {{ position: static; z-index: auto; width: 100%; gap: 4px 22px;
  padding: 0 4px; margin-bottom: 4px; border-radius: 0; background: none; clip-path: none; box-shadow: inset 0 -1px 0 {c["border"]}; }}
[data-testid="stTabs"] [data-testid="stTabs"] [role="tab"] {{ padding: 6px 0 10px 0; border-radius: 0;
  background: none; box-shadow: none; }}
[data-testid="stTabs"] [data-testid="stTabs"] [role="tab"] p {{ color: {c["muted"]}; }}
[data-testid="stTabs"] [data-testid="stTabs"] [role="tab"]:hover p {{ color: {c["text"]}; }}
[data-testid="stTabs"] [data-testid="stTabs"] [role="tab"][aria-selected="true"] p {{ color: {c["text"]}; }}
[data-testid="stTabs"] [data-testid="stTabs"] [role="tab"]:focus-visible {{ border-radius: 6px;
  box-shadow: 0 0 0 3px rgba(0, 113, 227, 0.35); }}

/* Panels: one white card per analytical block. Panels side by side in a row share the row height. */
[class*="st-key-panel_"] {{
  background: {c["surface"]}; border: none; border-radius: {r["panel"]}px; padding: 22px 24px;
  box-shadow: {sh["card"]};
}}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:last-child:has(> [class*="st-key-panel_"]) {{
  flex: 1 1 auto;
}}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:last-child > [class*="st-key-panel_"] {{
  height: 100%;
}}
[class*="st-key-panel_"] [data-testid="stPlotlyChart"] {{ margin-bottom: -6px; }}
/* Jumping to a panel or tabbing into it must not hide its title behind the two sticky bars. */
[class*="st-key-panel_"], [data-testid="stExpander"] {{ scroll-margin-top: {STICKY_TABS + 60}px; }}
.st-key-hint {{ flex-wrap: nowrap; background: {c["accent_soft"]}; border-radius: {r["control"]}px; padding: 4px 8px 4px 16px; }}
.hint-text {{ font-size: {f["body"]}px; color: {c["text"]}; line-height: 1.45; }}
.summary-strip {{ display: flex; flex-wrap: wrap; align-items: center; gap: 4px 12px; font-size: {f["body"]}px; padding: 0 4px; }}
.summary-strip b {{ font-size: {f["title"]}px; letter-spacing: -0.02em; color: {c["text"]}; }}
.summary-strip .k {{ color: {c["muted"]}; }}
.st-key-feed_notice {{ background: {STATUS["caution"][1]}; border-radius: {RADIUS["card"]}px; padding: 8px 8px 8px 16px;
  color: {STATUS["caution"][0]}; font-weight: 500; }}

/* Phones: the 17 x 17 heatmap has no room for cell values; colour, contour and hover carry them. */
@media (max-width: 640px) {{ [class*="st-key-chart_heatmap"] .heatmap-label {{ display: none; }} }}

/* Expanders: soft rounded cards with a gentle hover. */
[data-testid="stExpander"] details {{ border: none; border-radius: {r["card"] - 4}px; background: {c["surface"]};
  box-shadow: {sh["card"]}; transition: box-shadow {m["tab"]}ms {EASE}; overflow: hidden; }}
[data-testid="stExpander"] details:hover {{ box-shadow: {sh["raised"]}; }}
[data-testid="stExpander"] summary {{ font-size: {f["body"]}px; font-weight: 500; color: {c["text_secondary"]};
  padding-top: 12px; padding-bottom: 12px; transition: color {m["hover"]}ms {EASE}; }}
[data-testid="stExpander"] summary:hover {{ color: {c["accent_text"]}; }}
[data-testid="stSidebar"] [data-testid="stExpander"] details {{ box-shadow: none; background: {c["neutral_light"]}; }}

/* Buttons: pill shaped, a subtle lift on hover and a press-in on click. */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button,
[data-testid="stBaseButton-tertiary"], [data-testid="stFormSubmitButton"] button {{
  border-radius: 999px; font-weight: 500; padding-left: 18px; padding-right: 18px;
  transition: transform {m["hover"]}ms {EASE}, box-shadow {m["tab"]}ms {EASE}, background-color {m["tab"]}ms {EASE},
    border-color {m["tab"]}ms {EASE}, filter {m["tab"]}ms {EASE};
}}
[data-testid="stBaseButton-primary"], [data-testid="stDownloadButton"] button[kind="primary"] {{
  box-shadow: 0 1px 2px rgba(0, 113, 227, 0.25), 0 4px 12px rgba(0, 113, 227, 0.18);
}}
[data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button[kind="secondary"] {{
  background: {c["surface"]}; border-color: {c["border"]}; box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
}}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-secondary"]:hover,
[data-testid="stDownloadButton"] button:hover, [data-testid="stFormSubmitButton"] button:hover {{
  transform: translateY(-1px); box-shadow: {sh["raised"]};
}}
[data-testid="stBaseButton-primary"]:hover {{ filter: brightness(1.06); }}
[data-testid="stBaseButton-primary"]:active, [data-testid="stBaseButton-secondary"]:active,
[data-testid="stDownloadButton"] button:active, [data-testid="stFormSubmitButton"] button:active {{
  transform: scale(0.97); box-shadow: none;
}}

/* Keyboard focus: one clear ring on everything that can be operated. */
[data-testid="stApp"] button:focus-visible, [data-testid="stApp"] a:focus-visible, [role="dialog"] button:focus-visible,
[data-testid="stSlider"] [data-focus-visible], [data-testid="stApp"] label[data-focus-visible] {{
  outline: 2px solid {c["accent"]} !important; outline-offset: 2px; border-radius: 999px; }}
[data-testid="stSliderThumbValue"], [data-testid="stBaseButton-segmented_controlActive"],
[data-testid="stButtonGroup"] [aria-checked="true"], [data-testid="stButtonGroup"] [data-selected="true"] {{
  color: {c["accent_text"]} !important; }}

/* Inputs: rounded fields with the macOS blue focus ring. */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"], [data-testid="stNumberInputContainer"] {{
  border-radius: {r["control"]}px; transition: box-shadow {m["hover"]}ms {EASE}, border-color {m["hover"]}ms {EASE};
}}
[data-testid="stNumberInputContainer"]:focus-within, [data-baseweb="input"]:focus-within,
[data-baseweb="select"] > div:focus-within, [data-baseweb="textarea"]:focus-within {{
  box-shadow: 0 0 0 4px rgba(0, 113, 227, 0.16);
}}
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] {{ border-radius: 999px;
  transition: background-color {m["hover"]}ms {EASE}; }}

/* Sliders: a larger white thumb with a soft shadow, like a system slider. */
[data-testid="stSlider"] [role="slider"] {{ width: 20px; height: 20px; background: {c["surface"]};
  border: 0.5px solid rgba(0, 0, 0, 0.06); box-shadow: {sh["control"]}; transition: transform {m["hover"]}ms {EASE}; }}
[data-testid="stSlider"] [role="slider"]:hover {{ transform: scale(1.08); }}

/* Radios and checkboxes get a hover tint so every option reads as clickable. */
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label {{ border-radius: 999px; transition: opacity {m["hover"]}ms {EASE}; }}
[data-testid="stRadio"] label:hover, [data-testid="stCheckbox"] label:hover {{ opacity: 0.8; }}

/* Tables, alerts and popovers share the rounded language. */
[data-testid="stDataFrame"], [data-testid="stTable"] {{ border-radius: {r["control"] + 2}px; overflow: hidden; }}
[data-testid="stAlert"] > div {{ border-radius: {r["control"] + 4}px; border: none; }}
[data-baseweb="popover"] > div {{ border-radius: {r["control"] + 2}px; box-shadow: {sh["raised"]}; }}
[data-testid="stTooltipContent"] {{ border-radius: 10px; }}

/* Header: title, price source, actions. */
.app-header {{ display: flex; flex-wrap: wrap; align-items: center; gap: 4px 14px; padding: 0 4px; }}
.app-header .title {{ font-size: {f["heading"]}px; font-weight: 700; color: {c["text"]}; line-height: 1.3;
  letter-spacing: -0.025em; }}
.app-header .chip {{ font-size: {f["small"]}px; font-weight: 500; color: {c["text_secondary"]}; background: {c["neutral_light"]};
  padding: 4px 12px; border-radius: 999px; white-space: nowrap; }}

/* Scenario bar: the control the app is about. It stays under the top bar while the page scrolls. */
[data-testid="stLayoutWrapper"]:has(> .st-key-scenario_bar) {{ position: sticky; top: {TOP_BAR}px; z-index: 30;
  background: {c["canvas"]}; box-shadow: 0 0 0 100vmax {c["canvas"]}; clip-path: inset(-8px -100vmax); }}
.st-key-scenario_bar {{ min-height: {SCENARIO_BAR}px; justify-content: center; background: {c["surface"]}; border-radius: {r["card"]}px; padding: 8px 20px;
  box-shadow: {sh["card"]}; }}
.st-key-scenario_bar [data-testid="stWidgetLabel"] {{ min-height: 0; margin-bottom: 0; }}
.regime-pill {{ font-size: {f["body"]}px; font-weight: 600; text-align: center; padding: 7px 14px; border-radius: 999px;
  white-space: nowrap; }}

.st-key-scenario_bar [data-testid="stMarkdownContainer"], .st-key-page_header [data-testid="stMarkdownContainer"],
.st-key-hint [data-testid="stMarkdownContainer"] {{
  margin-bottom: 0; }}
/* Phones: slider and pill share the first row, preset and per-commodity shocks the second; header buttons sit side
   by side instead of stacking. */
@media (max-width: 640px) {{
  [data-testid="stTabs"] [role="tablist"] {{ position: static; }}
  .st-key-scenario_bar {{ padding: 6px 14px 10px 14px; }}
  .st-key-scenario_bar [data-testid="stHorizontalBlock"], .st-key-page_header [data-testid="stHorizontalBlock"] {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px 10px; }}
  .st-key-scenario_bar [data-testid="stHorizontalBlock"] {{ grid-template-columns: 1fr 1fr auto; }}
  .st-key-scenario_bar [data-testid="stColumn"], .st-key-page_header [data-testid="stColumn"] {{
    width: auto; min-width: 0; }}
  .st-key-scenario_bar [data-testid="stColumn"]:nth-child(1) {{ grid-column: 1 / 3; }}
  .st-key-scenario_bar [data-testid="stColumn"]:nth-child(4) {{ grid-column: 3; grid-row: 1; }}
  .st-key-scenario_bar [data-testid="stColumn"]:nth-child(2) {{ grid-column: 1; }}
  .st-key-scenario_bar [data-testid="stColumn"]:nth-child(3) {{ grid-column: 2 / 4; }}
  .st-key-page_header [data-testid="stHorizontalBlock"] {{ grid-template-columns: repeat(3, 1fr); }}
  .st-key-page_header button {{ padding-left: 8px; padding-right: 8px; }}
  .st-key-page_header [data-testid="stColumn"]:nth-child(1) {{ grid-column: 1 / -1; }}
  .regime-pill {{ font-size: {f["small"]}px; padding: 6px 10px; }}
}}

.page-footer {{ display: flex; flex-direction: column; gap: 6px; margin-top: 20px; padding: 16px 4px 0 4px;
  border-top: 1px solid {c["border"]}; font-size: {f["small"]}px; color: {c["muted"]}; }}
.page-footer .meta {{ display: flex; flex-wrap: wrap; gap: 3px 16px; }}
.page-footer .meta b {{ color: {c["text_secondary"]}; font-weight: 600; }}
.dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 6px;
  vertical-align: 1px; }}

/* Hero: the headline buffer on the left, the runway that produces it on the right, one dark surface. */
.st-key-hero {{
  position: relative; overflow: hidden; padding: 28px 34px; border-radius: {r["hero"]}px; color: #FFFFFF;
  background: radial-gradient(900px 340px at 100% 0%, rgba(90, 162, 240, 0.24), transparent 60%),
    linear-gradient(135deg, {c["hero_start"]} 0%, {c["hero_end"]} 100%);
  box-shadow: 0 10px 32px rgba(10, 20, 38, 0.18), inset 0 0 0 1px rgba(255, 255, 255, 0.05);
}}
.st-key-hero [data-testid="stHorizontalBlock"] {{ gap: 24px 44px; }}
.st-key-hero [data-testid="stVerticalBlock"] {{ gap: 4px; }}
.st-key-hero [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
.st-key-hero > [data-testid="stElementContainer"]:first-child {{ position: static; }}
.st-key-hero .accent {{ position: absolute; left: 0; top: 0; bottom: 0; width: 6px;
  transition: background-color {m["regime"]}ms ease-out; }}
.st-key-hero .eyebrow {{ font-size: {f["body"]}px; font-weight: 500; color: rgba(255, 255, 255, 0.72); line-height: 1.4; }}
.st-key-hero .status {{ display: inline-block; font-size: {f["small"]}px; font-weight: 600; padding: 4px 12px;
  border-radius: 999px; }}
.st-key-hero .change {{ display: inline-block; font-size: {f["small"]}px; font-weight: 600; padding: 4px 12px; margin-left: 8px;
  border-radius: 999px; color: #FFFFFF; background: rgba(255, 255, 255, 0.14); font-variant-numeric: tabular-nums; }}
.st-key-hero .status, .regime-pill, .summary-strip .badge {{
  transition: background-color {m["regime"]}ms ease-out, color {m["regime"]}ms ease-out; }}
.st-key-hero .context {{ font-size: {f["body"]}px; line-height: 1.5; color: rgba(255, 255, 255, 0.80); margin-top: 10px;
  max-width: 52ch; }}
.sr-only {{ position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }}
.runway {{ display: flex; flex-direction: column; gap: 22px; min-width: 0; }}
.runway .track-head {{ display: flex; justify-content: space-between; font-size: {f["body"]}px;
  color: rgba(255, 255, 255, 0.80); margin-bottom: 7px; }}
.runway .track-head b {{ color: #FFFFFF; font-weight: 600; font-variant-numeric: tabular-nums; }}
.runway .bar {{ display: flex; height: 34px; border-radius: 9px; overflow: hidden;
  background: rgba(255, 255, 255, 0.07); }}
.runway .seg {{ display: block; height: 100%; flex: none; box-shadow: inset -2px 0 0 {c["hero_start"]}; }}
.runway .gap {{ display: block; flex: none; height: 100%; }}
/* Bars glide to their new width. Every segment is always in the page, with width 0 when empty. */
.runway .seg, .runway .gap {{ transition: width {m["bar"]}ms ease-out; }}
.runway .gap.short, .runway .key i.short {{ background: repeating-linear-gradient(135deg, #FF6961 0 5px, #C93F39 5px 10px); }}
.runway .gap.left {{ background: rgba(82, 199, 134, 0.30); box-shadow: inset 0 0 0 1.5px #52C786;
  border-radius: 0 9px 9px 0; }}
.runway .key i.left {{ background: #52C786; }}
.runway .keys {{ display: flex; flex-wrap: wrap; gap: 3px 16px; margin-top: 8px; font-size: {f["small"]}px;
  color: rgba(255, 255, 255, 0.72); }}
.runway .key {{ white-space: nowrap; }}
.runway .key b {{ color: #FFFFFF; font-weight: 600; font-variant-numeric: tabular-nums; }}
.runway .key i {{ display: inline-block; width: 8px; height: 8px; border-radius: 3px; margin-right: 5px; }}
@media (max-width: 480px) {{ .st-key-hero {{ padding: 22px 18px; border-radius: 22px; }} }}

/* Metric rows: the layout depends on the card count (n-class) and the row's own width, so no row ends with an
   orphan card. A 12-column grid lets five cards split 2 + 3 and seven split 4 + 3. */
.kpi-wrap {{ container-type: inline-size; margin: 8px 0 14px 0; }}
.kpi-row {{ display: grid; grid-template-columns: repeat(12, minmax(0, 1fr)); gap: 14px; }}
.kpi-row > .kpi {{ grid-column: span 3; }}
.kpi-row.n1 > .kpi {{ grid-column: span 12; }}
.kpi-row.n2 > .kpi {{ grid-column: span 6; }}
.kpi-row.n3 > .kpi, .kpi-row.n6 > .kpi, .kpi-row.n9 > .kpi, .kpi-row.n7 > .kpi:nth-child(n + 5) {{
  grid-column: span 4; }}
.kpi-row.n5 {{ grid-template-columns: repeat(5, minmax(0, 1fr)); }}
.kpi-row.n5 > .kpi {{ grid-column: span 1; }}
@container (max-width: 960px) {{
  .kpi-row.n5 {{ grid-template-columns: repeat(6, minmax(0, 1fr)); }}
  .kpi-row.n5 > .kpi {{ grid-column: span 2; }}
  .kpi-row.n5 > .kpi:nth-child(-n + 2) {{ grid-column: span 3; }}
}}
@container (max-width: 680px) {{
  .kpi-row > .kpi, .kpi-row.n6 > .kpi, .kpi-row.n7 > .kpi:nth-child(n + 5) {{ grid-column: span 6; }}
  .kpi-row.n7 > .kpi:first-child, .kpi-row.n9 > .kpi:first-child {{ grid-column: 1 / -1; }}
}}
@container (max-width: 480px) {{
  .kpi-row, .kpi-row.n5 {{ grid-template-columns: minmax(0, 1fr); }}
  .kpi-row[class] > .kpi:nth-child(n) {{ grid-column: 1; }}
}}

/* KPI cards are size containers: the number scales with the card, never with the window, so a figure never
   breaks mid-number or runs into the neighbouring card (a two-part value wraps only at its spaces). */
.kpi {{
  container-type: inline-size; position: relative; display: flex; flex-direction: column; overflow: hidden;
  background: {c["surface"]}; border: none; border-radius: {r["card"]}px; padding: 18px 20px;
  min-width: 0; box-shadow: {sh["card"]};
}}
.kpi .eyebrow {{ font-size: {f["small"]}px; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase;
  color: {c["muted"]}; line-height: 1.35; min-width: 0; }}
.kpi .value {{ font-size: {f["figure"]}px; font-weight: 650; color: {c["text"]}; margin-top: 10px;
  line-height: 1.15; overflow-wrap: normal; word-break: keep-all; letter-spacing: -0.025em; }}
@container (max-width: 190px) {{ .kpi .value {{ font-size: {f["heading"]}px; }} }}
.kpi .context {{ font-size: {f["small"]}px; color: {c["text_secondary"]}; margin-top: 10px; line-height: 1.5; }}
.kpi .kpi-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start;
  gap: 4px 8px; }}
.kpi .status {{ display: inline-block; font-size: {f["small"]}px; font-weight: 600; padding: 3px 10px;
  border-radius: 999px; white-space: nowrap; flex-shrink: 0; }}

.step-head {{ display: flex; gap: 12px; align-items: flex-start; margin: 14px 4px 10px 4px; }}
.step-head .n {{ flex: none; width: 26px; height: 26px; border-radius: 50%; background: {c["text"]}; color: #FFFFFF;
  font-size: {f["body"]}px; font-weight: 600; display: flex; align-items: center; justify-content: center; margin-top: 1px; }}
[data-testid="stApp"] .step-head h2 {{ font-size: {f["heading"]}px; font-weight: 700; padding: 0; margin: 0; line-height: 1.4; }}
.step-head .answer {{ font-size: {f["body"]}px; color: {c["text_secondary"]}; line-height: 1.5; }}
.section-head {{ margin: 0 0 12px 0; }}
.section-head .title {{ font-size: {f["title"]}px; font-weight: 650; color: {c["text"]}; line-height: 1.3;
  letter-spacing: -0.02em; }}
.section-head .sub {{ font-size: {f["body"]}px; color: {c["muted"]}; margin-top: 4px; line-height: 1.5;
  max-width: 980px; }}

.side-section {{
  font-size: {f["small"]}px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: {c["muted"]};
  border-top: 1px solid {c["border"]}; padding-top: 16px; margin: 20px 0 6px 0;
}}
.side-section.first {{ border-top: none; padding-top: 0; margin-top: 0; }}

.briefing {{ display: flex; flex-wrap: wrap; gap: 4px 32px; }}
.briefing .briefing-item, .briefing .briefing-item:first-child {{ flex: 1 1 290px; border-top: none;
  padding: 10px 0; }}
.briefing-item {{ display: flex; gap: 12px; padding: 10px 0; border-top: 1px solid {c["grid"]};
  font-size: {f["body"]}px; line-height: 1.5; color: {c["text"]}; }}
.briefing-item:first-child {{ border-top: none; padding-top: 2px; }}
.briefing-item .marker {{ width: 4px; border-radius: 999px; flex-shrink: 0; }}
.briefing-item b {{ font-weight: 600; }}

.audit-row {{ display: flex; justify-content: space-between; align-items: baseline; gap: 16px; padding: 8px 0;
  border-top: 1px solid {c["grid"]}; font-size: {f["body"]}px; }}
.audit-row:first-child {{ border-top: none; padding-top: 2px; }}
.audit-row .k {{ color: {c["text_secondary"]}; min-width: 0; }}
.audit-row .k:has(+ .v.text) {{ flex: none; }}
.audit-row .v {{ color: {c["text"]}; text-align: right; font-weight: 500; white-space: nowrap;
  font-variant-numeric: tabular-nums; }}
.audit-row .v.text {{ font-weight: 400; white-space: normal; }}
.badge {{ display: inline-block; font-size: {f["small"]}px; font-weight: 600; padding: 3px 10px; border-radius: 999px;
  font-family: {FONT_SANS}; white-space: nowrap; }}
.provenance {{ font-size: {f["small"]}px; color: {c["muted"]}; margin: 0 0 6px 0; line-height: 1.5; }}
.author {{ font-size: {f["small"]}px; color: {c["text_secondary"]}; line-height: 1.5; }}
.author .name {{ font-weight: 600; color: {c["text"]}; font-size: {f["body"]}px; }}
.author a {{ color: {c["accent_text"]}; text-decoration: none; transition: opacity {m["hover"]}ms {EASE}; }}
.author a:hover {{ opacity: 0.7; }}

/* Reduced motion: no transition, no smooth scrolling, no lift anywhere. */
@media (prefers-reduced-motion: reduce) {{
  html {{ scroll-behavior: auto; }}
  *, *::before, *::after {{ transition: none !important; animation: none !important; }}
  button:hover, button:active, [role="tab"]:active {{ transform: none !important; }}
}}
</style>
        """,
        unsafe_allow_html=True,
    )


@dataclass(frozen=True)
class DisplayCurrency:
    """Reporting currency for outputs. The model and all inputs stay in USD; outputs divide by usd_per_unit."""

    code: str = "USD"
    symbol: str = "$"
    usd_per_unit: float = 1.0
    source: str = "model currency"
    as_of: str = ""


CURRENCY_SYMBOLS: dict[str, str] = {"USD": "$", "EUR": "\u20ac", "GBP": "\u00a3", "CHF": "CHF "}
_CURRENCY: ContextVar[DisplayCurrency] = ContextVar("display_currency", default=DisplayCurrency())


def set_display_currency(currency: DisplayCurrency) -> None:
    _CURRENCY.set(currency)


def display_currency() -> DisplayCurrency:
    return _CURRENCY.get()


@contextmanager
def using_currency(currency: DisplayCurrency) -> Iterator[None]:
    token = _CURRENCY.set(currency)
    try:
        yield
    finally:
        _CURRENCY.reset(token)


def money_divisor() -> float:
    """Divide a USD amount by this to get display-currency millions."""
    return 1e6 * display_currency().usd_per_unit


def money_unit() -> str:
    return f"{display_currency().code} M"


# A soft halo in the surface colour behind chart text: grid lines, reference lines and traces stop short of the
# glyphs instead of running through digits.
TEXT_HALO = ("0 0 2px #FFFFFF, 0 0 3px #FFFFFF, 1px 1px 2px #FFFFFF, -1px -1px 2px #FFFFFF, "
             "1px -1px 2px #FFFFFF, -1px 1px 2px #FFFFFF")
_TOP_LEGEND_MIN_Y = 0.99


def polish_figure(fig: go.Figure) -> go.Figure:
    """Final pass before rendering, so no line, grid or legend can cut through a label.

    - Text drawn in the plot area (annotations, scatter labels, bar labels outside the bar) gets a halo.
    - Annotations with a background get an opaque chip so reference lines stop at the label edge.
    - A horizontal legend at the top is anchored to the figure frame, so Plotly reserves room for every row it
      wraps to instead of drawing the second row over the plot.
    """
    for ann in fig.layout.annotations:
        ann.font.shadow = TEXT_HALO
        if ann.bgcolor is not None:
            ann.bgcolor = COLORS["surface"]
            ann.borderpad = 2
    for trace in fig.data:
        kind = getattr(trace, "type", "")
        if kind == "scatter" and trace.text is not None and "text" in (trace.mode or ""):
            trace.textfont.shadow = TEXT_HALO
        elif kind in ("bar", "waterfall") and trace.textposition in ("outside", "auto"):
            trace.outsidetextfont.shadow = TEXT_HALO
    legend = fig.layout.legend
    if (fig.layout.showlegend is not False and legend.orientation == "h" and legend.yref in (None, "paper")
            and (legend.y is None or legend.y >= _TOP_LEGEND_MIN_Y)):
        fig.update_layout(legend=dict(yref="container", y=1.0, yanchor="top"))
        fig.update_layout(margin=dict(t=max(fig.layout.margin.t or 0, 8)))
    return fig


def localize_figure(fig: go.Figure) -> go.Figure:
    """Swap the USD symbol and unit labels in a figure's text for the active reporting currency."""
    polish_figure(fig)
    cur = display_currency()
    if cur.code == "USD":
        return fig

    def swap(text):
        if isinstance(text, str):
            text = text.replace("USD millions", f"{cur.code} millions").replace("USD M", f"{cur.code} M")
            # A "$" inside %{...} is a number format; plotly_config() sets its symbol.
            return "".join(p if p.startswith("%{") else p.replace("$", cur.symbol)
                           for p in re.split(r"(%\{[^}]*\})", text))
        return text

    for trace in fig.data:
        for attr in ("hovertemplate", "texttemplate", "name"):
            if hasattr(trace, attr) and isinstance(getattr(trace, attr), str):
                setattr(trace, attr, swap(getattr(trace, attr)))
        if hasattr(trace, "text") and trace.text is not None:
            trace.text = swap(trace.text) if isinstance(trace.text, str) else [
                [swap(v) for v in row] if isinstance(row, (list, tuple)) else swap(row) for row in trace.text]
        if hasattr(trace, "customdata") and trace.customdata is not None and getattr(trace, "type", "") == "waterfall":
            trace.customdata = [swap(v) for v in trace.customdata]
        if getattr(trace, "colorbar", None) is not None and trace.colorbar.title.text:
            trace.colorbar.title.text = swap(trace.colorbar.title.text)
            if trace.colorbar.tickprefix:
                trace.colorbar.tickprefix = swap(trace.colorbar.tickprefix)
    for ann in fig.layout.annotations:
        ann.text = swap(ann.text)
    fig.for_each_xaxis(lambda ax: ax.update(tickprefix=swap(ax.tickprefix), title_text=swap(ax.title.text)))
    fig.for_each_yaxis(lambda ax: ax.update(tickprefix=swap(ax.tickprefix), title_text=swap(ax.title.text)))
    return fig


def _is_bad(val: float | None) -> bool:
    return val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val)))


MINUS = "\u2212"


def fmt_number(val: float | None, decimals: int = 2, signed: bool = False, prefix: str = "", suffix: str = "") -> str:
    """The one number style of the app: true minus sign, sign before the currency, and no sign on a rounded zero."""
    if _is_bad(val):
        return "n/a"
    digits = f"{abs(val):,.{decimals}f}"
    zero = not digits.strip("0.,")
    sign = "" if zero else MINUS if val < 0 else "+" if signed else ""
    return f"{sign}{prefix}{digits}{suffix}"


def fmt_millions(val: float | None) -> str:
    """USD amount shown in the reporting currency, in millions."""
    return "n/a" if _is_bad(val) else fmt_number(val / money_divisor(), prefix=display_currency().symbol, suffix="M")


def fmt_signed_millions(val: float | None) -> str:
    return "n/a" if _is_bad(val) else fmt_number(val / money_divisor(), signed=True, prefix=display_currency().symbol,
                                                 suffix="M")


def fmt_currency(val: float | None) -> str:
    cur = display_currency()
    return "n/a" if _is_bad(val) else fmt_number(val / cur.usd_per_unit, prefix=cur.symbol)


def fmt_shock(val: float | None, decimals: int = 0) -> str:
    """A price move, always signed: +14%."""
    return "n/a" if _is_bad(val) else fmt_number(val * 100, decimals, signed=True, suffix="%")


def plural(n: int, noun: str, many: str | None = None) -> str:
    """`1 day`, `2 days`."""
    return f"{n:,} {noun if n == 1 else many or noun + 's'}"


def fmt_pct(val: float | None, decimals: int = 2) -> str:
    if _is_bad(val):
        return "n/a"
    return fmt_number(val * 100, decimals, suffix="%")
