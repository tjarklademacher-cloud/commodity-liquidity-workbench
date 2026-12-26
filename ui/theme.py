"""Single source of truth for the workbench's visual system.

Tokens here mirror `.streamlit/config.toml`. Streamlit's native theme handles widgets, tabs, tables and
fonts; the CSS below only styles the few custom HTML elements (header, headline, figures, briefing,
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
    "canvas": "#FFFFFF",
    "surface": "#FFFFFF",
    "sidebar": "#FAFAFB",
    "track": "#EDEDF0",
    "border": "#E5E5EA",
    "grid": "#EFEFF2",
    "text": "#1D1D1F",
    "text_secondary": "#424245",
    "muted": "#6E6E73",
    "accent": "#0071E3",
    "accent_text": "#0060C2",  # small blue text on grey surfaces: 4.5 to 1 or better
    "accent_hover": "#5AA2F0",
    "accent_soft": "#E8F1FC",
    "neutral_fill": "#D2D2D7",
    "neutral_light": "#F3F3F5",
    "reference": "#6E6E73",
}

# Only things that float above the page (dialogs, menus, tooltips) cast a shadow.
SHADOW = {"raised": "0 0 0 1px rgba(0, 0, 0, 0.05), 0 8px 24px rgba(0, 0, 0, 0.10)"}

RADIUS = {"control": 8}
TOP_BAR = 40  # height of the slim Streamlit top bar in px
SCENARIO_BAR = 64  # height of the scenario bar on wide screens in px
STICKY_TABS = TOP_BAR + SCENARIO_BAR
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
SLATE = ("#8E9BB0", "#BCC6D4", "#DDE3EB", "#EEF1F5")
FAN_OUTER, FAN_INNER = "rgba(0, 113, 227, 0.10)", "rgba(0, 113, 227, 0.22)"
# Segments of the liquidity bars: blue for what is available, slate for what is called. Red and green mark the gap only.
RUNWAY_SOURCES = ("#0071E3", "#7DB6F2", "#3F93E8", "#A9CFF7", "#C9E1FA")
RUNWAY_USES = ("#66758C", "#A3AFC0", "#8490A4", "#C5CEDB")
# Regime zones behind the buffer curve: a trace of the state colour, just enough to see where a zone ends.
ZONE_TINT: dict[str, str] = {"healthy": "rgba(60, 154, 104, 0.04)", "caution": "rgba(217, 138, 58, 0.05)",
                             "breach": "rgba(210, 86, 78, 0.07)", "neutral": "rgba(0, 0, 0, 0)"}
SHORT_FILL = "rgba(210, 86, 78, 0.16)"  # area below zero, or where cash calls exceed what is available

REGIME_STATUS: dict[LiquidityRegime, str] = {
    LiquidityRegime.HEALTHY: "healthy",
    LiquidityRegime.MARGIN_TRAP_WARNING: "caution",
    LiquidityRegime.BB_DEFICIENCY_WARNING: "caution",
    LiquidityRegime.CRITICAL_SQUEEZE: "breach",
}

REGIME_LABELS: dict[LiquidityRegime, str] = {
    LiquidityRegime.HEALTHY: "Healthy",
    LiquidityRegime.MARGIN_TRAP_WARNING: "Margin trap",
    LiquidityRegime.BB_DEFICIENCY_WARNING: "Collateral shortfall",
    LiquidityRegime.CRITICAL_SQUEEZE: "Out of cash",
}

# The same names, broken over two lines for the zones of the buffer charts.
ZONE_LABELS: dict[LiquidityRegime, str] = {
    LiquidityRegime.HEALTHY: "Healthy",
    LiquidityRegime.MARGIN_TRAP_WARNING: "Margin<br>trap",
    LiquidityRegime.BB_DEFICIENCY_WARNING: "Collateral<br>shortfall",
    LiquidityRegime.CRITICAL_SQUEEZE: "Out of<br>cash",
}
SHORTFALL_DEFINITION = "Collateral shortfall: the loan exceeds the borrowing base and part must be repaid."
OUT_OF_CASH_DEFINITION = "Out of cash: cash calls exceed cash, revolver headroom and any margin line."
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
        margin=dict(l=48, r=8, t=top, b=44),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=COLORS["text"], bordercolor=COLORS["text"], align="left",
                        font=dict(color="#FFFFFF", family=FONT_SANS, size=FONT_SIZES["small"])),
        hoverdistance=24,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0.0,
                    bgcolor="rgba(0, 0, 0, 0)", font=dict(size=FONT_SIZES["small"], color=COLORS["text_secondary"]),
                    itemclick="toggleothers"),
        modebar=dict(bgcolor="rgba(0, 0, 0, 0)", color="#B4B4BB", activecolor=COLORS["accent"]),
        bargap=0.32,
        barcornerradius=2,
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
    """CSS for custom HTML elements, keyed containers and a flat finish on native widgets.

    Colours, fonts and base radii come from the native theme (`.streamlit/config.toml`). The page is white; structure
    comes from alignment, whitespace and 1px rules. Only things that float (dialogs, menus, tooltips) cast a shadow.
    """
    c = COLORS
    m = MOTION
    f = FONT_SIZES
    r = RADIUS
    s = SPACE
    st.markdown(
        f"""
<style>
/* Page frame. */
.block-container {{ padding: {TOP_BAR}px 2.5rem 3rem 2.5rem; max-width: 1360px; }}
html {{ scroll-behavior: smooth; }}
html, body, [data-testid="stApp"] {{ -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;
  text-rendering: optimizeLegibility; }}
[data-testid="stApp"], [data-testid="stApp"] p, [data-testid="stApp"] li, [data-testid="stApp"] label,
[data-testid="stApp"] h1, [data-testid="stApp"] h2, [data-testid="stApp"] h3, [data-testid="stApp"] button,
[data-testid="stApp"] input, [data-testid="stApp"] textarea {{ font-family: {FONT_SANS}; }}
[data-testid="stApp"] h1, [data-testid="stApp"] h2, [data-testid="stApp"] h3 {{ letter-spacing: -0.02em; }}
@media (max-width: 900px) {{ .block-container {{ padding-left: 1.25rem; padding-right: 1.25rem; }} }}
.nowrap {{ white-space: nowrap; }}
.num, .figure .value, .stPlotlyChart text, [data-testid="stDataFrame"] {{ font-variant-numeric: tabular-nums; }}
/* Native labels and captions sit on the same size scale as the custom HTML. */
[data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBar"] p, [data-testid="stRadioOption"] p,
[data-testid="stCheckbox"] p, [data-testid="stButton"] p, [data-testid="stDownloadButton"] p,
[data-testid="stPopover"] button p, [data-testid="stSidebar"] summary p {{ font-size: {f["small"]}px; }}
[data-testid="stMain"] [data-testid="stHorizontalBlock"] {{ gap: {s["xl"]}px {s["xxl"]}px; }}
::selection {{ background: {c["accent_soft"]}; }}

/* Top bar: slim and solid, so scrolled content never shows through behind the scenario bar. The button that opens the
   sidebar says what it opens. */
[data-testid="stHeader"] {{ height: {TOP_BAR}px; min-height: {TOP_BAR}px; background: {c["canvas"]}; }}
[data-testid="stExpandSidebarButton"] {{ width: auto !important; padding: 0 8px; gap: 6px; color: {c["text_secondary"]}; }}
[data-testid="stExpandSidebarButton"]::after {{ content: "Facility inputs"; font-size: {f["small"]}px; font-weight: 500;
  color: {c["text_secondary"]}; white-space: nowrap; }}

/* Sidebar: a quiet column with a hairline edge. */
[data-testid="stSidebar"] {{ border-right: 1px solid {c["border"]}; }}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{ padding-top: 0.5rem; }}

/* Chart menu: download and full screen, bottom right, only on hover or focus, so it never covers a legend. */
.stPlotlyChart .modebar-container {{ top: auto !important; bottom: 2px; width: auto !important; opacity: 0;
  transition: opacity {m["hover"]}ms ease; }}
.stPlotlyChart:hover .modebar-container, .stPlotlyChart:focus-within .modebar-container {{ opacity: 1; }}
.stPlotlyChart .modebar {{ position: static !important; display: flex; border-radius: {r["control"]}px; padding: 0 6px;
  background: {c["surface"]} !important; box-shadow: 0 0 0 1px {c["border"]}; }}
.stPlotlyChart .modebar-btn::before {{ display: none !important; }}
.stPlotlyChart .modebar-btn::after {{ top: auto !important; bottom: 130% !important; }}

/* Scrollbars: thin. */
* {{ scrollbar-width: thin; scrollbar-color: rgba(0, 0, 0, 0.18) transparent; }}
::-webkit-scrollbar {{ width: 10px; height: 10px; }}
::-webkit-scrollbar-thumb {{ background: rgba(0, 0, 0, 0.16); border-radius: 999px; border: 3px solid transparent;
  background-clip: content-box; }}

/* Navigation, level 1: five sections as text on a full-width rule; the open one is underlined. The row stays in view
   under the scenario bar. A canvas-coloured shadow, clipped to the row's height, gives it a solid background. */
[data-testid="stTabs"] [role="tablist"] {{
  gap: 0 28px; flex-wrap: wrap; position: sticky; top: {STICKY_TABS}px; z-index: 20; width: 100%; padding: 0;
  margin-bottom: 0; border-radius: 0; overflow: visible; border: none; border-bottom: 1px solid {c["border"]};
  background: {c["canvas"]}; box-shadow: 0 0 0 100vmax {c["canvas"]}; clip-path: inset(0 -100vmax);
}}
.st-key-tabs_main > div > [role="tablist"]::after, .st-key-tabs_main > [role="tablist"]::after {{ display: none; }}
[data-testid="stTabs"] [role="tab"] {{ border-radius: 0; padding: 10px 0 11px 0; height: auto; white-space: nowrap;
  background: transparent; }}
[data-testid="stTabs"] [role="tab"] p {{ font-size: {f["body"]}px; font-weight: 500; color: {c["muted"]};
  transition: color {m["tab"]}ms {EASE}; }}
[data-testid="stTabs"] [role="tab"]:hover p {{ color: {c["text"]}; }}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {{ color: {c["text"]}; font-weight: 600; }}
[data-testid="stTabs"] .react-aria-SelectionIndicator {{ display: block; inset: auto 0 -1px 0; height: 2px;
  border-radius: 0; background: {c["text"]} !important; box-shadow: none;
  transition: translate {m["tab"]}ms {EASE}, width {m["tab"]}ms {EASE}; }}
[data-testid="stTabs"] [role="tab"]:focus-visible {{ outline: 2px solid {c["accent"]}; outline-offset: 2px; border-radius: 4px; }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] {{ display: none; }}
[data-testid="stTabs"] [role="tabpanel"] {{ padding-top: {s["l"]}px; }}
/* Level 2: the views of a section. Smaller chips without a rule; the open one has a grey fill. */
[data-testid="stTabs"] [data-testid="stTabs"] [role="tablist"] {{ position: static; z-index: auto; gap: 4px;
  isolation: isolate;
  margin-left: -10px; width: calc(100% + 10px); border-bottom: none; box-shadow: none; clip-path: none; }}
[data-testid="stTabs"] [data-testid="stTabs"] [role="tab"] {{ padding: 5px 10px; border-radius: {r["control"]}px; }}
[data-testid="stTabs"] [data-testid="stTabs"] [role="tab"] p {{ font-size: {f["small"]}px; }}
[data-testid="stTabs"] [data-testid="stTabs"] .react-aria-SelectionIndicator {{ inset: 0; width: 100%; height: 100%;
  z-index: -1; border-radius: {r["control"]}px; background: {c["track"]} !important; }}
[data-testid="stTabs"] [data-testid="stTabs"] [role="tabpanel"] {{ padding-top: {s["xl"]}px; }}
@media (max-width: 640px) {{ [data-testid="stTabs"] [role="tablist"] {{ gap: 0 18px; }} }}
/* New content fades in with a small rise. Elements that only change value stay in place and do not move. */
[role="tabpanel"] [class*="st-key-panel_"], [role="tabpanel"] .figures, [role="tabpanel"] .st-key-hero {{
  transition: opacity {m["content"]}ms ease-out, transform {m["content"]}ms ease-out; }}
@starting-style {{
  [role="tabpanel"] [class*="st-key-panel_"], [role="tabpanel"] .figures, [role="tabpanel"] .st-key-hero {{
    opacity: 0; transform: translateY({RISE}px); }}
}}

/* Loading: a thin line answers at once and old values dim until the new ones arrive. */
[data-testid="stApp"]::before {{ content: ""; position: fixed; top: 0; left: 0; height: 2px; width: 0; opacity: 0;
  background: {c["accent"]}; z-index: 1000000; pointer-events: none;
  transition: opacity {m["tab"]}ms ease-out, width 0ms linear {m["tab"]}ms; }}
[data-testid="stApp"][data-test-script-state="running"]::before {{ width: 92%; opacity: 1;
  transition: opacity {m["feedback"]}ms ease-out, width {m["progress"]}ms ease-out; }}
[data-testid="stStatusWidget"] {{ display: none; }}
[data-testid="stElementContainer"][data-stale="true"] {{ opacity: 0.55 !important;
  transition: opacity {m["feedback"]}ms ease-out !important; }}

/* Panels: an analytical block opens with a rule and its heading. No box. Blocks side by side share the row height. */
[class*="st-key-panel_"] {{ border-top: 1px solid {c["border"]}; padding: {s["l"]}px 0 {s["s"]}px 0; margin-top: {s["l"]}px; }}
[class*="st-key-panel_"] [class*="st-key-panel_"] {{ margin-top: 0; }}
[class*="st-key-panel_plain_"] {{ border-top: none; padding-top: 0; margin-top: 0; }}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:last-child:has(> [class*="st-key-panel_"]) {{
  flex: 1 1 auto;
}}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:last-child > [class*="st-key-panel_"] {{
  height: 100%;
}}
[class*="st-key-panel_"] [data-testid="stPlotlyChart"] {{ margin-bottom: -6px; }}
/* Jumping to a panel or tabbing into it must not hide its title behind the two sticky bars. */
[class*="st-key-panel_"], [data-testid="stExpander"] {{ scroll-margin-top: {STICKY_TABS + 60}px; }}

/* First-visit hint: one line of text. */
.st-key-hint {{ flex-wrap: nowrap; margin-bottom: -{s["s"]}px; }}
.hint-text {{ font-size: {f["body"]}px; color: {c["text_secondary"]}; line-height: 1.45; }}
.st-key-feed_notice {{ border-left: 2px solid {STATUS["caution"][0]}; padding: 4px 8px 4px 12px;
  color: {STATUS["caution"][0]}; font-weight: 500; }}

/* Phones: the 17 x 17 heatmap has no room for cell values; colour, contour and hover carry them. */
@media (max-width: 640px) {{ [class*="st-key-chart_heatmap"] .heatmap-label {{ display: none; }} }}

/* Expanders: a line of text between two rules. */
[data-testid="stExpander"] > details {{ border: none; border-radius: 0; background: none; box-shadow: none;
  border-top: 1px solid {c["border"]}; border-bottom: 1px solid {c["border"]}; }}
[data-testid="stLayoutWrapper"]:has(> [data-testid="stExpander"]) + [data-testid="stLayoutWrapper"]:has(> [data-testid="stExpander"]) {{
  margin-top: calc(-1rem - 1px); }}
[data-testid="stExpander"] > details > summary {{ font-size: {f["body"]}px; font-weight: 500; color: {c["text_secondary"]};
  padding: 10px 0; background: none; transition: color {m["hover"]}ms {EASE}; }}
[data-testid="stExpander"] > details > summary:hover {{ color: {c["accent_text"]}; background: none; }}
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {{ padding-left: 0; padding-right: 0; }}
[data-testid="stSidebar"] [data-testid="stExpander"] > details {{ border-bottom: none; }}
/* Settings that belong to the results below them: only a small line of text while closed. */
[class*="st-key-quiet_"] [data-testid="stExpander"] > details {{ border: none; }}
[class*="st-key-quiet_"] [data-testid="stExpander"] > details > summary {{ padding: 0; }}
[class*="st-key-quiet_"] [data-testid="stExpander"] > details > summary p {{ font-size: {f["small"]}px; }}
[class*="st-key-quiet_"] [data-testid="stExpanderDetails"] {{ padding-top: {s["l"]}px; border-bottom: 1px solid {c["border"]}; }}

/* Buttons: flat, a grey fill on hover. */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button,
[data-testid="stBaseButton-tertiary"], [data-testid="stFormSubmitButton"] button {{
  border-radius: {r["control"]}px; font-weight: 500; box-shadow: none;
  transition: background-color {m["hover"]}ms {EASE}, border-color {m["hover"]}ms {EASE}, color {m["hover"]}ms {EASE};
}}
[data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button[kind="secondary"] {{
  background: {c["surface"]}; border-color: {c["border"]}; }}
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button[kind="secondary"]:hover {{
  background: {c["sidebar"]}; border-color: {c["neutral_fill"]}; color: {c["text"]}; }}
[data-testid="stBaseButton-tertiary"], [data-testid="stDownloadButton"] button[kind="tertiary"] {{
  color: {c["accent_text"]}; }}
.st-key-page_header [data-testid="stBaseButton-tertiary"], .st-key-page_header button[kind="tertiary"] {{
  color: {c["text_secondary"]}; padding: 4px 8px; min-height: 32px; }}
.st-key-page_header button[kind="tertiary"]:hover {{ background: {c["neutral_light"]}; color: {c["text"]}; }}

/* Keyboard focus: one clear ring on everything that can be operated. */
[data-testid="stApp"] button:focus-visible, [data-testid="stApp"] a:focus-visible, [role="dialog"] button:focus-visible,
[data-testid="stApp"] summary:focus-visible,
[data-testid="stSlider"] [data-focus-visible], [data-testid="stApp"] label[data-focus-visible] {{
  outline: 2px solid {c["accent"]} !important; outline-offset: 2px; border-radius: 4px; }}
[data-testid="stSliderThumbValue"], [data-testid="stBaseButton-segmented_controlActive"],
[data-testid="stButtonGroup"] [aria-checked="true"], [data-testid="stButtonGroup"] [data-selected="true"] {{
  color: {c["accent_text"]} !important; }}

/* Inputs. */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"], [data-testid="stNumberInputContainer"] {{
  border-radius: {r["control"]}px; transition: box-shadow {m["hover"]}ms {EASE}, border-color {m["hover"]}ms {EASE};
}}
[data-testid="stNumberInputContainer"]:focus-within, [data-baseweb="input"]:focus-within,
[data-baseweb="select"] > div:focus-within, [data-baseweb="textarea"]:focus-within {{
  box-shadow: 0 0 0 3px rgba(0, 113, 227, 0.18);
}}
[data-testid="stRadio"] label:hover, [data-testid="stCheckbox"] label:hover {{ opacity: 0.8; }}

[data-testid="stMain"] [data-testid="stNumberInputContainer"], [data-testid="stMain"] [data-testid="stNumberInputContainer"] input,
[data-testid="stMain"] [data-testid="stNumberInputContainer"] button {{ background-color: {c["surface"]}; }}
[data-testid="stMain"] [data-baseweb="select"] > div, [data-testid="stMain"] [data-testid="stSelectbox"] [data-rac] {{
  background: {c["surface"]}; }}

/* The first-visit hint wraps its text instead of pushing "Dismiss" off the page. */
.st-key-hint {{ flex-wrap: nowrap !important; }}
.st-key-hint > [data-testid="stElementContainer"]:first-child {{ flex: 0 1 auto; min-width: 0; width: auto !important; }}
.st-key-hint [data-testid="stMarkdown"] {{ width: auto !important; }}

/* Long switch labels wrap in a narrow column, and formulas are as readable as the text around them. */
[data-testid="stCheckbox"] label, [data-testid="stCheckbox"] p {{ white-space: normal; overflow: visible; }}
[data-testid="stMain"] code {{ font-size: {f["small"]}px !important; }}

/* Tables and alerts are flat; popovers float. */
[data-testid="stDataFrame"], [data-testid="stTable"] {{ border-radius: {r["control"]}px; overflow: hidden; }}
[data-testid="stAlert"] > div {{ border-radius: {r["control"]}px; border: none; }}
[data-baseweb="popover"] > div {{ border-radius: {r["control"]}px; box-shadow: {SHADOW["raised"]}; }}
[data-testid="stTooltipContent"] {{ border-radius: {r["control"]}px; }}

/* Header: title, price source, actions in one row. */
.app-header {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 14px; }}
.app-header .title {{ font-size: {f["title"]}px; font-weight: 650; color: {c["text"]}; line-height: 1.4;
  letter-spacing: -0.02em; }}
.app-header .chip {{ font-size: {f["small"]}px; color: {c["muted"]}; white-space: nowrap; }}

/* Scenario bar: the control the app is about. It stays under the top bar while the page scrolls. */
[data-testid="stLayoutWrapper"]:has(> .st-key-scenario_bar) {{ position: sticky; top: {TOP_BAR}px; z-index: 30;
  background: {c["canvas"]}; box-shadow: 0 0 0 100vmax {c["canvas"]}; clip-path: inset(0 -100vmax); }}
.st-key-scenario_bar {{ min-height: {SCENARIO_BAR}px; justify-content: center; padding: 6px 0; }}
.st-key-scenario_bar [data-testid="stWidgetLabel"] {{ min-height: 0; margin-bottom: 0; }}
.st-key-scenario_bar [data-testid="stSlider"] [data-testid="stWidgetLabel"] p {{ font-size: {f["body"]}px; font-weight: 600;
  color: {c["text"]}; }}
/* Room between the label and the value, which stands right below it at the far left of the scale. */
.st-key-scenario_bar [data-testid="stSlider"] [data-testid="stWidgetLabel"] {{ position: relative; top: -7px; }}
.st-key-scenario_bar [data-testid="stSliderThumbValue"] {{ font-size: {f["body"]}px; font-weight: 600; }}
.summary-strip {{ text-align: right; line-height: 1.35; white-space: nowrap; }}
.summary-strip .state {{ font-size: {f["body"]}px; font-weight: 600; transition: color {m["regime"]}ms ease-out; }}
.summary-strip .state .num {{ color: {c["text"]}; margin-right: 8px; }}
.summary-strip .k {{ font-size: {f["small"]}px; color: {c["muted"]}; overflow: hidden; text-overflow: ellipsis; max-width: 260px;
  margin-left: auto; }}

.st-key-scenario_bar [data-testid="stMarkdownContainer"], .st-key-page_header [data-testid="stMarkdownContainer"],
.st-key-hint [data-testid="stMarkdownContainer"] {{
  margin-bottom: 0; }}
/* Header buttons, "Per commodity" and the state never get narrower than their text: Streamlit sizes columns in percent
   and would clip them. The title, slider and preset give way instead. */
.st-key-page_header, .st-key-scenario_bar {{ container-type: inline-size; }}
.st-key-page_header [data-testid="stHorizontalBlock"], .st-key-scenario_bar [data-testid="stHorizontalBlock"] {{
  flex-wrap: nowrap; }}
.st-key-page_header [data-testid="stHorizontalBlock"] {{ gap: 4px; }}
.st-key-page_header [data-testid="stColumn"]:nth-child(n+2) {{ flex: 0 0 auto; width: auto; }}
.st-key-page_header [data-testid="stColumn"]:nth-child(n+2),
.st-key-scenario_bar [data-testid="stColumn"]:nth-child(n+3) {{ min-width: max-content; }}
/* Too narrow for one row (phones, or a small window with the sidebar open): the title gets its own row above the
   buttons; slider and state share the first row of the bar, preset and per-commodity shocks the second. These follow the
   content width, not the window width, because the sidebar takes a varying share of the window. */
@container (max-width: 670px) {{
  .st-key-page_header [data-testid="stHorizontalBlock"] {{ display: grid; grid-template-columns: auto auto auto 1fr;
    gap: 4px 8px; }}
  .st-key-page_header [data-testid="stColumn"] {{ width: auto; min-width: 0; }}
  .st-key-page_header [data-testid="stColumn"]:nth-child(1) {{ grid-column: 1 / -1; }}
  .st-key-page_header [data-testid="stColumn"]:nth-child(2) {{ margin-left: -8px; }}
}}
@container (max-width: 760px) {{
  .st-key-scenario_bar [data-testid="stHorizontalBlock"] {{ display: grid; grid-template-columns: 1fr 1fr auto;
    gap: 8px 16px; }}
  .st-key-scenario_bar [data-testid="stColumn"] {{ width: auto; min-width: 0; }}
  .st-key-scenario_bar [data-testid="stColumn"]:nth-child(1) {{ grid-column: 1 / 3; }}
  .st-key-scenario_bar [data-testid="stColumn"]:nth-child(4) {{ grid-column: 3; grid-row: 1; }}
  .st-key-scenario_bar [data-testid="stColumn"]:nth-child(2) {{ grid-column: 1; }}
  .st-key-scenario_bar [data-testid="stColumn"]:nth-child(3) {{ grid-column: 2 / 4; }}
  .summary-strip .k {{ max-width: 130px; white-space: normal; }}
}}
/* The tabs stick right below a one-row bar. Where the bar has two rows they scroll with the page instead: small windows,
   and up to 1130px while the sidebar is open (Streamlit shows the expand button only when it is closed). */
@media (max-width: 830px) {{ [data-testid="stTabs"] [role="tablist"] {{ position: static; }} }}
@media (max-width: 1130px) {{
  [data-testid="stApp"]:not(:has([data-testid="stExpandSidebarButton"])) [data-testid="stTabs"] [role="tablist"] {{
    position: static; }}
}}

.page-footer {{ display: flex; flex-direction: column; gap: 6px; margin-top: {s["xxl"]}px; padding: {s["l"]}px 0 0 0;
  border-top: 1px solid {c["border"]}; font-size: {f["small"]}px; color: {c["muted"]}; }}
.page-footer .meta {{ display: flex; flex-wrap: wrap; gap: 3px 16px; }}
.page-footer .meta b {{ color: {c["text_secondary"]}; font-weight: 600; }}
.dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 6px;
  vertical-align: 1px; }}

/* Headline: the buffer on the left, the bars that produce it on the right, straight on the page. */
.st-key-hero {{ position: relative; padding: {s["s"]}px 0 0 0; }}
.st-key-hero [data-testid="stHorizontalBlock"] {{ gap: 24px 64px; }}
.st-key-hero [data-testid="stVerticalBlock"] {{ gap: 4px; }}
.st-key-hero [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
.st-key-hero .eyebrow {{ font-size: {f["body"]}px; color: {c["muted"]}; line-height: 1.4; }}
.st-key-hero .change {{ font-size: {f["small"]}px; color: {c["muted"]}; font-variant-numeric: tabular-nums; }}
.st-key-hero .context {{ font-size: {f["body"]}px; line-height: 1.5; color: {c["text_secondary"]}; margin-top: 6px;
  max-width: 52ch; }}
.sr-only {{ position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }}
.runway {{ display: flex; flex-direction: column; gap: {s["xl"]}px; min-width: 0; }}
.runway .track-head {{ display: flex; justify-content: space-between; font-size: {f["body"]}px;
  color: {c["text_secondary"]}; margin-bottom: 6px; }}
.runway .track-head b {{ color: {c["text"]}; font-weight: 600; font-variant-numeric: tabular-nums; }}
.runway .bar {{ display: flex; height: 32px; border-radius: 4px; overflow: hidden; background: {c["neutral_light"]}; }}
.runway .seg {{ display: block; height: 100%; flex: none; box-shadow: inset -2px 0 0 {c["canvas"]}; }}
.runway .gap {{ display: block; flex: none; height: 100%; }}
/* Bars glide to their new width. Every segment is always in the page, with width 0 when empty. */
.runway .seg, .runway .gap {{ transition: width {m["bar"]}ms ease-out; }}
.runway .gap.short, .runway .key i.short {{
  background: repeating-linear-gradient(135deg, {MARK["breach"]} 0 4px, #F3CFCC 4px 8px); }}
.runway .gap.left {{ background: {STATUS["healthy"][1]}; box-shadow: inset 0 0 0 1px {MARK["healthy"]};
  border-radius: 0 4px 4px 0; }}
.runway .key i.left {{ background: {MARK["healthy"]}; }}
.runway .keys {{ display: flex; flex-wrap: wrap; gap: 3px 16px; margin-top: 8px; font-size: {f["small"]}px;
  color: {c["muted"]}; }}
.runway .key {{ white-space: nowrap; }}
.runway .key b {{ color: {c["text"]}; font-weight: 600; font-variant-numeric: tabular-nums; }}
.runway .key i {{ display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 5px; }}

/* Figure strip: at most four figures in one row, no boxes. The rest folds into "More figures". */
.figures {{ container-type: inline-size; margin: 0 0 {s["s"]}px 0; }}
.figure-row {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: {s["xl"]}px {s["xxl"]}px; }}
.figure-row.n1 {{ grid-template-columns: minmax(0, 1fr); }}
.figure-row.n2 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
.figure-row.n3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
@container (max-width: 760px) {{ .figure-row[class] {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
@container (max-width: 400px) {{ .figure-row[class] {{ grid-template-columns: minmax(0, 1fr); gap: {s["l"]}px; }} }}
.figure {{ min-width: 0; }}
.figure .label {{ font-size: {f["small"]}px; color: {c["text_secondary"]}; line-height: 1.4; }}
.figure .value {{ font-size: {f["figure"]}px; font-weight: 600; color: {c["text"]}; margin-top: 2px; line-height: 1.25;
  overflow-wrap: normal; word-break: keep-all; letter-spacing: -0.02em; }}
.figure .context {{ font-size: {f["small"]}px; color: {c["muted"]}; margin-top: 2px; line-height: 1.5; }}
.figure .flag {{ font-weight: 600; }}

/* Native disclosure inside custom HTML: more figures, notes, action details. */
details.more, details.note {{ font-size: {f["small"]}px; color: {c["muted"]}; line-height: 1.5; }}
details.more {{ margin-top: {s["m"]}px; }}
details.note {{ margin-bottom: {s["l"]}px; }}
details.more summary, details.note summary {{ cursor: pointer; width: fit-content; max-width: 100%; }}
details.more summary {{ color: {c["accent_text"]}; font-weight: 500; }}
details.note summary .cue {{ color: {c["accent_text"]}; font-weight: 500; white-space: nowrap; }}
details.note[open] summary .cue {{ display: none; }}
details.note summary {{ list-style: none; }}
details.note summary::-webkit-details-marker {{ display: none; }}
.note {{ max-width: 92ch; }}
.provenance {{ font-size: {f["small"]}px; color: {c["muted"]}; margin: 0; line-height: 1.5; max-width: 92ch; }}

.step-head {{ margin: {s["xxl"]}px 0 {s["l"]}px 0; }}
.step-head.first {{ margin-top: {s["s"]}px; }}
[data-testid="stApp"] .step-head h2 {{ font-size: {f["heading"]}px; font-weight: 650; padding: 0; margin: 0; line-height: 1.4; }}
.step-head h2 .n {{ color: {c["muted"]}; font-weight: 400; margin-right: 10px; }}
.step-head .answer {{ font-size: {f["body"]}px; color: {c["text_secondary"]}; line-height: 1.5; margin-top: 2px; max-width: 92ch; }}
.section-head {{ margin: 0 0 {s["l"]}px 0; }}
/* The help icon of a heading sits beside it, not at the far edge of the page. */
[data-testid="stMarkdown"]:has(.step-head, .section-head) {{ width: fit-content !important; max-width: 100%; }}
[data-testid="stMarkdown"]:has(.step-head, .section-head) > div {{ align-items: flex-end; }}
[data-testid="stMarkdown"]:has(.step-head, .section-head) > div > label {{ height: 21px; margin-bottom: 2px; }}
.section-head .title {{ font-size: {f["title"]}px; font-weight: 600; color: {c["text"]}; line-height: 1.35;
  letter-spacing: -0.015em; }}
.section-head .sub {{ font-size: {f["body"]}px; color: {c["muted"]}; margin-top: 2px; line-height: 1.5; max-width: 92ch; }}

.side-section {{ font-size: {f["body"]}px; font-weight: 600; color: {c["text"]};
  border-top: 1px solid {c["border"]}; padding-top: {s["l"]}px; margin: {s["l"]}px 0 2px 0; }}
.side-section.first {{ border-top: none; padding-top: 0; margin-top: 0; }}

/* Findings: plain sentences in columns. */
.briefing {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: {s["l"]}px {s["xxl"]}px; }}
.briefing-item {{ font-size: {f["body"]}px; line-height: 1.5; color: {c["text_secondary"]}; }}
.briefing-item b {{ font-weight: 600; color: {c["text"]}; }}
.trigger {{ display: grid; grid-template-columns: 76px minmax(0, 1fr); gap: 0 {s["l"]}px; padding: 9px 0;
  border-top: 1px solid {c["grid"]}; font-size: {f["body"]}px; line-height: 1.5; }}
.trigger:first-child {{ border-top: none; padding-top: 0; }}
.trigger .num {{ font-weight: 600; text-align: right; }}
.trigger .what {{ color: {c["muted"]}; }}
.trigger .what b {{ color: {c["text"]}; font-weight: 600; display: block; }}

/* Funding actions: one aligned row each; the explanation opens below it. */
.actions {{ container-type: inline-size; font-size: {f["body"]}px; }}
.actions .cells {{ display: grid; grid-template-columns: 16px minmax(0, 1fr) 100px 120px 150px; gap: 2px {s["xl"]}px;
  align-items: baseline; }}
.actions .head {{ font-size: {f["small"]}px; color: {c["muted"]}; padding-bottom: 6px; }}
.actions .amount {{ text-align: right; font-variant-numeric: tabular-nums; }}
.actions details {{ border-top: 1px solid {c["border"]}; }}
.actions details:last-child {{ border-bottom: 1px solid {c["border"]}; }}
.actions summary {{ list-style: none; cursor: pointer; padding: 10px 0; color: {c["text"]}; }}
.actions summary::-webkit-details-marker {{ display: none; }}
.actions summary:hover .name {{ color: {c["accent_text"]}; }}
.actions summary .arrow {{ line-height: 1; align-self: center; color: {c["muted"]}; transition: transform {m["hover"]}ms {EASE}; display: inline-block;
  width: 10px; text-align: center; }}
.actions details[open] summary .arrow {{ transform: rotate(90deg); }}
.actions summary .name, .actions summary .amount {{ font-weight: 600; }}
.actions .check {{ font-weight: 500; }}
.actions .check .what {{ display: none; }}
.actions .need {{ display: block; font-size: {f["small"]}px; font-weight: 400; color: {c["text_secondary"]}; }}
.actions .body {{ padding: 0 0 12px 40px; color: {c["text_secondary"]}; line-height: 1.5; max-width: 86ch; }}
.actions .body div + div {{ color: {c["muted"]}; margin-top: 4px; }}
@container (max-width: 680px) {{
  .actions .head {{ display: none; }}
  .actions .cells {{ grid-template-columns: 12px minmax(0, 1fr) auto; }}
  .actions .check {{ grid-column: 2 / -1; font-size: {f["small"]}px; }}
  .actions .check .what {{ display: inline; color: {c["muted"]}; font-weight: 400; }}
  .actions .body {{ padding-left: 28px; }}
}}

.audit-row {{ display: flex; justify-content: space-between; align-items: baseline; gap: 16px; padding: 7px 0;
  border-top: 1px solid {c["grid"]}; font-size: {f["body"]}px; }}
.audit-row:first-child {{ border-top: none; padding-top: 0; }}
.audit-row .k {{ color: {c["text_secondary"]}; min-width: 0; }}
.audit-row .k small {{ display: block; font-size: {f["small"]}px; color: {c["muted"]}; }}
.audit-row .k:has(+ .v.text) {{ flex: none; }}
.audit-row .v {{ color: {c["text"]}; text-align: right; font-weight: 500; white-space: nowrap;
  font-variant-numeric: tabular-nums; }}
.audit-row .v.text {{ font-weight: 400; white-space: normal; }}
.badge {{ font-weight: 600; white-space: nowrap; }}
.author {{ font-size: {f["small"]}px; color: {c["text_secondary"]}; line-height: 1.5; }}
.author .name {{ font-weight: 600; color: {c["text"]}; font-size: {f["body"]}px; }}
.author a {{ color: {c["accent_text"]}; text-decoration: none; }}
.author a:hover {{ text-decoration: underline; }}

/* Reduced motion: no transition and no smooth scrolling anywhere. */
@media (prefers-reduced-motion: reduce) {{
  html {{ scroll-behavior: auto; }}
  *, *::before, *::after {{ transition: none !important; animation: none !important; }}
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
