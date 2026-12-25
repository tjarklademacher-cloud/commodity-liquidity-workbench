"""Motion that CSS alone cannot do: the counting headline and the playable 2022 case study.

Both are v2 components. Python sends finished text and precomputed frames; the browser only moves between them, with no
rerun per frame. Both stop moving under `prefers-reduced-motion: reduce`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import streamlit as st

from ui.theme import COLORS, FONT_DISPLAY, FONT_SANS, FONT_SIZES, MOTION, RADIUS, STATUS

_COUNT_JS = """
export default function (component) {
  const { parentElement, data } = component;
  const el = parentElement.querySelector(".count");
  el.style.color = data.color;
  const last = parentElement.__last;
  if (last && last.text === data.text) return;
  parentElement.__last = { value: data.value, unit: data.unit, text: data.text };
  if (parentElement.__raf) cancelAnimationFrame(parentElement.__raf);
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!last || last.unit !== data.unit || still) { el.textContent = data.text; return; }
  const start = performance.now(), from = parentElement.__shown ?? last.value;
  const step = (now) => {
    const t = Math.min(1, (now - start) / data.ms);
    if (t >= 1) { parentElement.__shown = data.value; el.textContent = data.text; return; }
    const v = from + (data.value - from) * (1 - Math.pow(1 - t, 3));
    parentElement.__shown = v;
    const digits = Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    el.textContent = (v < 0 ? data.minus : "+") + data.symbol + digits + "M";
    parentElement.__raf = requestAnimationFrame(step);
  };
  parentElement.__raf = requestAnimationFrame(step);
}
"""

_count = st.components.v2.component(
    "workbench_count", html='<div class="count" aria-hidden="true"></div>',
    css=f"""
.count {{ font-family: {FONT_SANS}; font-size: {FONT_DISPLAY}; font-weight: 650; letter-spacing: -0.045em;
  line-height: 1.1; white-space: nowrap; font-variant-numeric: tabular-nums; }}
""", js=_COUNT_JS)


def counting_number(text: str, value: float, symbol: str, minus: str, color: str, key: str) -> None:
    """Counts from the previous value to `value`; the last frame is exactly `text`, as formatted by Python."""
    _count(key=key, data={"text": text, "value": value, "symbol": symbol, "minus": minus, "color": color, "unit": symbol,
                          "ms": MOTION["count"]}, height="content")


_PLAYER_JS = """
export default function (component) {
  const { parentElement, data } = component;
  const root = parentElement.querySelector(".player");
  const $ = (s) => root.querySelector(s);
  if (parentElement.__stamp === data.stamp) return;
  parentElement.__stamp = data.stamp;
  if (parentElement.__stop) parentElement.__stop();

  const n = data.dates.length, W = 1000, H = 190, PAD = 10;
  const scale = (xs) => {
    const lo = Math.min(0, ...xs), hi = Math.max(...xs), span = hi - lo || 1;
    return (v) => H - PAD - ((v - lo) / span) * (H - 2 * PAD);
  };
  const x = (i) => (i / (n - 1)) * W;
  const path = (xs, y) => xs.map((v, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1)).join("");
  const charts = [["price", data.price], ["margin", data.margin]].map(([name, xs]) => {
    const box = $("." + name), y = scale(xs), d = path(xs, y);
    box.querySelector(".ghost").setAttribute("d", d);
    box.querySelector(".line").setAttribute("d", d);
    box.querySelector(".breach").style.left = data.breach === null ? "-10px" : (x(data.breach) / W) * 100 + "%";
    box.querySelector(".breach").hidden = data.breach === null;
    return { box, xs, y };
  });
  const cashMax = Math.max(...data.cash.map(Math.abs), 1);
  const slider = $("input"), button = $("button"), note = $(".breach-note");
  slider.max = n - 1;
  let i = n - 1, playing = false, raf = 0, from = 0, start = 0;

  const draw = (k) => {
    i = Math.max(0, Math.min(n - 1, k));
    const j = Math.floor(i), pct = (i / (n - 1)) * 100;
    for (const c of charts) {
      c.box.querySelector(".reveal").style.clipPath = "inset(0 " + (100 - pct) + "% 0 0)";
      const dot = c.box.querySelector(".dot");
      dot.style.left = pct + "%";
      dot.style.top = (c.y(c.xs[j]) / H) * 100 + "%";
    }
    const cash = data.cash[j], bar = $(".cash i");
    bar.style.width = (Math.abs(cash) / cashMax) * 50 + "%";
    bar.style.left = cash < 0 ? 50 - (Math.abs(cash) / cashMax) * 50 + "%" : "50%";
    bar.classList.toggle("short", cash < 0);
    $(".date").textContent = data.dates[j];
    $(".v-price").textContent = data.price_text[j];
    $(".v-margin").textContent = data.margin_text[j];
    $(".v-cash").textContent = data.cash_text[j];
    note.classList.toggle("on", data.breach !== null && j >= data.breach);
    slider.value = j;
    slider.setAttribute("aria-valuetext", data.dates[j]);
  };
  const label = () => { button.textContent = playing ? "Pause" : "Play"; };
  const stop = () => { playing = false; cancelAnimationFrame(raf); label(); };
  const tick = (now) => {
    const k = from + ((now - start) / data.ms) * (n - 1);
    if (k >= n - 1) { draw(n - 1); stop(); return; }
    draw(k); raf = requestAnimationFrame(tick);
  };
  const still = window.matchMedia("(prefers-reduced-motion: reduce)");
  button.onclick = () => {
    if (playing) { stop(); return; }
    from = i >= n - 1 ? 0 : i; start = performance.now(); playing = true; label();
    raf = requestAnimationFrame(tick);
  };
  slider.oninput = () => { stop(); draw(Number(slider.value)); };
  const motion = () => { button.hidden = still.matches; if (still.matches) stop(); };
  still.addEventListener("change", motion); motion();
  note.textContent = data.breach_text;
  draw(n - 1); label();
  parentElement.__stop = () => { stop(); still.removeEventListener("change", motion); };
  return parentElement.__stop;
}
"""

_CHART = """<div class="chart {name}"><div class="head"><span>{label}</span><b class="v-{name}"></b></div>
<div class="plot"><svg viewBox="0 0 1000 190" preserveAspectRatio="none" aria-hidden="true"><path class="ghost"/></svg>
<div class="reveal"><svg viewBox="0 0 1000 190" preserveAspectRatio="none" aria-hidden="true"><path class="line"/></svg>
</div><span class="breach"></span><span class="dot"></span></div></div>"""

_player = st.components.v2.component(
    "workbench_case_player",
    html='<div class="player"><div class="bar"><button type="button">Play</button>'
         '<input type="range" min="0" step="1" aria-label="Day of 2022"><b class="date"></b></div>'
         + _CHART.format(name="price", label="Gas price, TTF front month (observed)")
         + _CHART.format(name="margin", label="Cumulative variation margin (negative: paid)")
         + '<div class="cash"><div class="head"><span>Unrestricted cash after same-day funding</span>'
           '<b class="v-cash"></b></div><div class="gauge"><i></i><span></span></div></div>'
           '<div class="breach-note" role="status"></div></div>',
    css=f"""
.player {{ font-family: {FONT_SANS}; font-size: {FONT_SIZES["body"]}px; color: {COLORS["text"]};
  display: flex; flex-direction: column; gap: 14px; }}
.bar {{ display: flex; align-items: center; gap: 14px; }}
button {{ font: inherit; font-weight: 600; min-width: 84px; padding: 8px 18px; border: 0; border-radius: {RADIUS["control"]}px;
  background: {COLORS["accent"]}; color: #FFFFFF; cursor: pointer; }}
button[hidden] {{ display: none; }}
input {{ flex: 1; min-width: 60px; accent-color: {COLORS["accent"]}; }}
button:focus-visible, input:focus-visible {{ outline: 3px solid {COLORS["accent"]}; outline-offset: 2px; }}
.date {{ font-variant-numeric: tabular-nums; min-width: 92px; text-align: right; }}
.head {{ display: flex; justify-content: space-between; gap: 12px; color: {COLORS["muted"]}; margin-bottom: 6px; }}
.head b {{ color: {COLORS["text"]}; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.plot {{ position: relative; height: 130px; background: {COLORS["sidebar"]}; border-radius: {RADIUS["control"]}px; }}
svg {{ position: absolute; inset: 0; width: 100%; height: 100%; }}
path {{ fill: none; vector-effect: non-scaling-stroke; }}
.ghost {{ stroke: {COLORS["neutral_fill"]}; stroke-width: 1.5px; }}
.line {{ stroke-width: 2.5px; }}
.price .line {{ stroke: {COLORS["accent"]}; }}
.margin .line {{ stroke: {COLORS["text"]}; }}
.reveal {{ position: absolute; inset: 0; }}
.dot {{ position: absolute; width: 11px; height: 11px; border-radius: 50%; transform: translate(-50%, -50%);
  background: {COLORS["text"]}; border: 2px solid #FFFFFF; }}
.breach {{ position: absolute; top: 0; bottom: 0; border-left: 2px dashed {STATUS["breach"][0]}; }}
.breach[hidden] {{ display: none; }}
.gauge {{ position: relative; height: 26px; background: {COLORS["sidebar"]}; border-radius: 8px; overflow: hidden; }}
.gauge i {{ position: absolute; top: 0; bottom: 0; background: {COLORS["accent"]}; }}
.gauge i.short {{ background: {STATUS["breach"][0]}; }}
.gauge span {{ position: absolute; left: 50%; top: 0; bottom: 0; border-left: 2px solid {COLORS["text"]}; }}
.breach-note {{ min-height: 20px; font-weight: 600; color: {STATUS["breach"][0]}; opacity: 0;
  transition: opacity {MOTION["regime"]}ms ease-out; }}
.breach-note.on {{ opacity: 1; }}
@media (prefers-reduced-motion: reduce) {{ .breach-note {{ transition: none; }} }}
""", js=_PLAYER_JS)


def case_frames(dates: Sequence[Any], prices: Sequence[float], cum_vm: Sequence[float], cash: Sequence[float],
                money: Any) -> dict[str, Any]:
    """Every frame of the 2022 player: numbers for the shapes and finished text for the labels."""
    day = [d.strftime("%Y-%m-%d") for d in dates]
    margin = [float(v) / 1e6 for v in cum_vm]
    cash_m = [float(v) / 1e6 for v in cash]
    breach = next((i for i, v in enumerate(cash) if v < -0.5), None)
    text = (f"{day[breach]}: first day with an unfunded obligation." if breach is not None
            else "Every obligation is funded in this variant.")
    return {
        "dates": day, "price": [round(float(p), 3) for p in prices], "margin": [round(v, 3) for v in margin],
        "cash": [round(v, 3) for v in cash_m], "price_text": [f"EUR {float(p):,.2f}/MWh" for p in prices],
        "margin_text": [money(v) for v in cum_vm], "cash_text": [money(v) for v in cash], "breach": breach,
        "breach_text": text, "ms": MOTION["case_study"],
    }


def case_player(frames: Mapping[str, Any], stamp: str, key: str) -> None:
    """Play, pause and scrub the year. `stamp` names the frames; the player restarts only when it changes."""
    _player(key=key, data={**frames, "stamp": stamp}, height="content")
