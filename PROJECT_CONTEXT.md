# PROJECT_CONTEXT.md

Complete hand-over context for the **Commodity Liquidity Workbench**. Read this first in a new conversation.
`CLAUDE.md` is the short rule sheet; `README.md` is the public-facing brief; this file is the full picture.

Last updated: 2026-12-25, on branch `feature/quiet-editorial` after the quiet editorial redesign (section 17, 365 tests
passing). The November model upgrade is described in section 15, `docs/METHODOLOGY.md` and
`docs/IMPLEMENTATION_STATUS.md`.

---

## 1. What this is

A Streamlit desk tool for the treasury, trading and risk team of a **physical commodity merchant** financed by
an asset-based revolving credit facility (ABL). It values a hedged six-commodity inventory plus a trade
receivables ledger, certifies a borrowing base, and measures how much cash and revolver headroom remain when
prices move.

**Core thesis, the "margin trap":** the merchant sells futures against its physical stock. In a rally the
futures lose cash every day (variation margin, VM) and exchanges raise initial margin (IM), while the gain on
the physical stock only becomes cash when sold or when the lender advances against it. That advance is capped
by haircuts, single-buyer concentration limits and the facility limit, so a solvent, fully hedged book can run
out of cash. In a sell-off the reverse happens: VM flows back in, but the borrowing base falls below the drawn
balance and the lender demands a deficiency cure.

- **Primary audience (chosen by the owner):** a trading-house desk (Geneva, Zug, London, Hamburg style
  treasury, trading and risk teams). Secondary: trade finance lenders and credit committees.
- **Purpose:** portfolio piece for hiring managers in physical commodities, trade finance and institutional
  sales, so it must look and behave like a production desk tool and every number must be defensible.
- **Owner / author:** Tjark Lademacher, "Commodity trade finance and risk analytics".
  GitHub: https://github.com/tjarklademacher-cloud
- **Repository:** https://github.com/tjarklademacher-cloud/commodity-liquidity-workbench (public, branch `main`)
- **Live app:** https://commodity-liquidity-workbench.streamlit.app (Streamlit Community Cloud, redeploys on
  every push to `main`)
- **Modelled firm:** "Lademacher Commodities", explicitly labelled an illustrative book. Positions,
  receivables and facility terms are not real.

---

## 2. Quick start and environment

From the repository root:

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python 3.11+ required
.venv/bin/python -m streamlit run app.py          # opens on http://localhost:8501
.venv/bin/python -m pytest                        # 365 tests, about 60 s
.venv/bin/python -m core.data_feed --generate-sample   # regenerate data/sample_prices.csv (deterministic)
```

Environment facts that matter:

- Python 3.11 or later is required (`StrEnum` needs 3.11+, Streamlit 1.5x needs 3.10+). Development used
  Python 3.12 in a local `.venv`; some macOS system Pythons are 3.9 and too old.
- Installed versions at time of writing: Streamlit 1.67.0, Plotly 7.1.0, pandas 3.1.1, NumPy 2.5.5,
  Pydantic 2.14.4, yfinance 1.8.0, pytest 9.2.0.
- Always launch with `.venv/bin/python -m streamlit ...`, not `.venv/bin/streamlit` (launcher scripts embed
  absolute paths and break if the venv moves).
- `.streamlit/config.toml` sets `server.headless = true`, so there is no first-run email prompt and no auto
  browser open. Port 8501 by default; use `--server.port 8502` for a second copy.
- Streamlit does not reliably hot-reload changed modules under `ui/` or `core/` without the `watchdog`
  package. After editing those, restart the server.
- Linting used during development: `pyflakes app.py ui core tests` (run ad hoc, not a project dependency).
- Pushing to `main` needs GitHub credentials with write access to the repository; Streamlit Community Cloud
  redeploys automatically after each push.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

---

## 3. Repository layout

```
app.py                  Streamlit entry point: sidebar, header, scenario bar, 5 sections with sub-tabs; draws the open tab only
core/                    pure Python models; MUST NOT import streamlit or plotly (enforced by tests)
  __init__.py             lazy PEP 562 exports of the public API (avoids runpy double-import warning)
  schemas.py              Pydantic v2 models, LiquidityRegime, COMMODITY_SPECS, defaults, presets
  data_feed.py            sample generator + CLI, cleaning, realized vol, live yfinance loader, FX loader
  haircuts.py             inventory valuation and haircut decomposition
  borrowing_base.py       receivables eligibility, fixed-point concentration cap solver, waterfall, tiers
  stress_engine.py        exact single-scenario stress, 41-point sweep, regime classifier, certificate export
  scenario_analytics.py   vectorized engine, shock grid, Monte Carlo LaR, historical replay, liquidity runway
  hedge_optimizer.py      hedge-ratio frontier
  crisis_replay.py        real crisis episodes from Yahoo Finance applied to today's book
  contingency.py          contingency funding plan: reverse stress, triggers, sized remedial actions
  plan_check.py           each remedial action against the daily engine
  advanced_schemas.py     advanced model inputs and results (margin profiles, basis, scenario spec, cash flow)
  margin_engine.py        whole-contract hedges, variation margin, per-contract initial margin, defaults
  basis_risk.py           physical vs futures prices, economic P&L identity, basis presets A to E
  advanced_scenario.py    advanced single scenario, legacy reconciliation, margin presets, sensitivities
  cashflow_engine.py      daily cash-flow ledger (vectorized over paths) and cash-flow Monte Carlo
  market_calibration.py   calibration windows, PSD repair, simulation methods, factor sample, backtest
  scenario_comparison.py  baseline / active / alternative comparison and versioned JSON configurations
  units.py                unit (mass, volume, energy, board) and currency conversion with dimension checks
  treasury_schemas.py     typed inputs of the daily engine: instruments, positions, counterparties, facility
  futures_curve.py        MarketPaths: calendar, synthetic curve, rolls, EWMA path vol, OU basis
  collateral.py           dynamic haircuts, haircut conventions, path-wise cap solver, borrowing base
  credit_risk.py          horizon PD, ECL, insurance and recovery, payment outcomes, copula defaults, migration
  treasury_engine.py      daily treasury engine (single source of truth for path-dependent state)
  liquidity_metrics.py    LaR (deterioration), ELS, breach probability, funding percentiles, survival
  return_models.py        data preparation, Gaussian / Student t / bootstrap / EWMA / GARCH, matrix checks
  model_validation.py     Kupiec, Christoffersen, rolling backtest, vol forecast scores, moments
  treasury_analytics.py   adapter from the six-commodity book, scenarios, haircut and credit stress, Monte Carlo
  hedge_frontier.py       stochastic multi-objective hedge frontier (grid search, Pareto, constraints)
  case_study_2022.py      observed TTF 2022 prices through a hypothetical gas storage merchant
ui/                      presentation layer
  theme.py                design tokens, STATUS colours, Plotly layout, CSS, currency context, formatters,
                          HOUSE_NAME and AUTHOR constants, bridge/regime label helpers
  charts.py               all Plotly figure builders (22)
  advanced_views.py       advanced settings widgets, margin and basis editors, dashboards, ledger,
                          comparison and configuration save / restore callbacks
  components.py           header, verdict, KPI rows, panels, editors, audit rows, briefing, author panel
  cache.py                st.cache_data wrappers and data-status label
  report.py               self-contained HTML credit committee report
  treasury_views.py       Treasury, Credit, Case study 2022 tabs, Overview projection, stochastic frontier panel
  controls.py             facility sidebar, scenario bar, settings drawer, market loading, presets, reset
  state.py                pending table edits, commits when a tab closes, values of widgets that are not drawn
  view_model.py           View: every figure of a run, computed only when a tab asks for it
  views.py                one function per tab
  motion.py               counting headline and playable 2022 case study (st.components.v2)
  treasury_charts.py      figures for those views (case study figures in EUR, never converted)
docs/                    dashboard.png, METHODOLOGY.md (new models), IMPLEMENTATION_STATUS.md (upgrade log)
.github/workflows/ci.yml static checks, financial benchmarks, full suite with coverage, server health check
requirements-dev.txt     ruff and pytest-cov for CI
data/sample_prices.csv   260 business days ending 2026-11-20, six tickers, generated with seed 42
tests/                   365 tests (see section 10)
.streamlit/config.toml   native light theme (mirrors ui/theme.py), headless server, error detail level
requirements.txt         bounded to tested major versions
README.md                public brief; CLAUDE.md short rules; PROJECT_CONTEXT.md this file
```

`.gitignore` excludes `.venv/`, caches, `.env*`, `.streamlit/secrets.toml`, `.claude/`, OS files, and all of
`data/` except `data/sample_prices.csv`. There are no secrets or API keys anywhere; none are needed.

---

## 4. Architecture and data flow

### 4.1 Boundary rule

`core/` contains every calculation and data loader and never imports Streamlit or Plotly, directly or
transitively. `tests/test_architecture_and_app.py` checks this with an AST scan of each `core/*.py` file and a
subprocess that imports `core` and inspects `sys.modules`. All widgets, figures, CSS, caching and session state
live in `ui/` and `app.py`.

### 4.2 What happens on each rerun (`app.py::main`)

1. `st.set_page_config` (title "Commodity Liquidity Workbench", wide layout, `initial_sidebar_state="auto"`
   so phones start with the sidebar collapsed), `inject_custom_css()`, `init_session_state()`.
2. Requests from the settings drawer run (`run_pending_request`), a shared link is applied, and the edits of closed
   tabs are folded into the book (`commit_edits_of_closed_tabs`).
3. Sidebar: facility terms only. Header and scenario bar (shock slider, preset, per-commodity shocks, regime pill).
4. Market data loads (`load_market`), the reporting currency is set (a `ContextVar`), and a `View` is created. Its
   figures are `cached_property` values: borrowing base, stress, sweep, Monte Carlo, plan and so on are computed only
   when something on screen asks for them.
5. `st.tabs` with stable keys and `on_change="rerun"`; only the open section and its open tab are drawn. Daily cash,
   credit, case study, Monte Carlo results and the Overview day-by-day block are `st.fragment`s.

### 4.3 Caching (`ui/cache.py`)

Cached functions take only hashable primitives plus price DataFrames. Pydantic inputs are serialized with
`model_inputs_json()` into JSON strings and re-validated with `model_validate` inside the cached function,
so the cache key is the full model input.

| Function | TTL | Notes |
| --- | --- | --- |
| `cached_live_market(period, winsorize)` | 900 s | live Yahoo prices, falls back internally |
| `cached_sample_market`, `cached_custom_market` | none | bundled sample / uploaded CSV bytes |
| `cached_scenario_suite(...)` | none | sweep, grid, replay; independent of the active shock slider |
| `cached_monte_carlo(...)`, `cached_runway(...)` | none | depend on paths, horizon, winsorize |
| `cached_hedge_frontier(..., scope)` | none | |
| `cached_episode_closes(key)` | 86,400 s | historical crisis prices |
| `cached_crisis_replay(..., key, winsorize)` | none | |
| `cached_fx_rate(code)` | 900 s | |

### 4.4 Vectorized engine and its contract

`scenario_analytics.evaluate_shock_matrix(positions, receivables, snapshot, terms, shock_matrix)` evaluates
many scenarios at once. Because a price shock does not change volatility, haircuts are fixed and eligible
inventory scales with `max(0, 1 + shock)`; only the concentration-cap fixed point is re-solved
(vectorized sorted-suffix closed form). It must stay **identical** to `stress_engine.run_stress_scenario`
(net buffer, borrowing base, margin-line draw and regime). Tests compare them on random mixed shocks with and
without a margin line. If you change any stress formula, change both places.

### 4.5 Public core API

Exported lazily from `core/__init__.py` (`from core import ...` works):

- `data_feed`: `generate_sample_csv`, `compute_realized_volatility`, `build_market_snapshot`,
  `load_sample_market_data`, `load_custom_csv_market_data`, `load_live_market_data`, `DEFAULT_SAMPLE_CSV_PATH`
- `haircuts`: `compute_inventory_valuation`, `compute_portfolio_inventory`, `inventory_valuations_to_dataframe`
- `borrowing_base`: `solve_concentration_cap_fixed_point`, `calculate_borrowing_base`,
  `compare_concentration_cap_tiers`, `receivable_valuations_to_dataframe`
- `stress_engine`: `classify_liquidity_regime`, `run_stress_scenario`, `run_stress_sweep`,
  `build_bb_certificate_csv`, `build_bb_certificate_json` (both accept an optional `borrower` name)
- `scenario_analytics`: `evaluate_shock_matrix`, `run_shock_grid`, `run_liquidity_monte_carlo`,
  `run_historical_replay`
- most schema classes and constants from `schemas.py` (the newest result models are not exported)

Not exported from the package; import from their modules:

- `core.data_feed.load_fx_rate`, `core.scenario_analytics.run_liquidity_runway`
- `core.hedge_optimizer.run_hedge_frontier` / `ALL_COMMODITIES`
- `core.crisis_replay.fetch_episode_closes` / `run_crisis_replay` / `CRISIS_EPISODES`
  (Yahoo fetch timeout 15 s, 70-day volatility lookback)
- `core.contingency.build_contingency_plan` / `breaking_moves` / `trigger_ladder`

---

## 5. Domain model

### 5.1 Commodities (`COMMODITY_SPECS` in `core/schemas.py`)

| Ticker | Name | Exchange | Unit | Contract size | Quote scale | Base haircut | Ref vol | Vol slope | Unhedged penalty | Min / max haircut |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| GC=F | Gold | COMEX | troy oz | 100 | 1 | 14% | 15% | 0.50 | 15% | 10% / 65% |
| HG=F | Copper | COMEX | lbs | 25,000 | 1 | 18% | 20% | 0.50 | 15% | 10% / 65% |
| LBR=F | Lumber | CME | mbf | 27.5 | 1 | 24% | 30% | 0.45 | 18% | 10% / 65% |
| CC=F | Cocoa | ICE | MT | 10 | 1 | 28% | 30% | 0.45 | 18% | 10% / 65% |
| KC=F | Coffee (arabica) | ICE | lbs | 37,500 | 0.01 | 26% | 30% | 0.45 | 18% | 10% / 65% |
| SB=F | Sugar No. 11 | ICE | lbs | 112,000 | 0.01 | 22% | 25% | 0.45 | 18% | 10% / 65% |

Coffee and sugar are quoted in US cents per pound on the exchange and on Yahoo. `quote_scale = 0.01` is
applied in `_clean_price_frame`, so every internal price is USD per physical unit. CSV files and live data
stay in exchange quote units.

`REQUIRED_TICKERS = ("GC=F", "HG=F", "LBR=F", "CC=F", "KC=F", "SB=F")`. Order matters for RNG
reproducibility and array columns. `METALS_TICKERS = (GC, HG)`, `SOFTS_TICKERS = (LBR, CC, KC, SB)`.

### 5.2 Default book (current, six commodities)

Positions (physical / hedged): Gold 9,000 / 9,000 oz; Copper 5.5M / 4.675M lbs; Lumber 32,000 / 19,200 mbf;
Cocoa 2,900 / 2,610 MT; Coffee 4.5M / 3.825M lbs (102 contracts); Sugar 44.8M / 35.84M lbs (320 contracts).

Receivables (fictional buyers; gross, due date or days late, investment grade): Example Chocolate AG 28.0M, due
in 12, IG; Example Cocoa Traders 21.5M, due in 26, IG; Example Food Ingredients 8.5M, 8 days late, IG; Example
Lumber Supply 5.2M, due in 41, non-IG; Example Copper Works 4.1M, due in 19, non-IG; Example Coffee Roasters
9.5M, due in 33, IG; Example Confectionery Group 3.8M, 17 days late, non-IG; Example Specialty Roasters 2.4M,
104 days late, non-IG.

`FacilityTerms` defaults: limit 140M, drawn 133M, unrestricted cash 5.5M, baseline IM 6.0M, single-buyer cap
15%, IM step-up trigger 10%, IM step-up 20% of baseline IM, aging limit 90 days, advance rates IG 85% /
non-IG 75%, default active shock +14%, `margin_line_limit` 0 (no margin line).

Presets (`STRESS_SCENARIO_PRESETS`): Parallel +14% (default), Baseline 0%, West Africa cocoa spike
(+30% CC, +5% others), Brazil coffee frost (+30% KC, +10% SB), Broad deflation crash (-20% all), Metals
rally / lumber slump (+20% GC and HG, -10% LBR).

### 5.3 Formulas

Inventory haircuts (`haircuts.py`):
```
shocked_price    = max(0, spot * (1 + shock))
hedge_ratio      = clip(hedged_qty / physical_qty, 0, 1)        (0 if no physical)
vol_addon        = vol_slope * max(0, realized_vol_30d - ref_vol)
unhedged_penalty = (1 - hedge_ratio) * unhedged_penalty_rate
total_haircut    = clip(base + vol_addon + unhedged_penalty, min_haircut, max_haircut)
eligible         = physical_qty * shocked_price * (1 - total_haircut)
```
Over-hedging caps the hedge ratio at 1 for haircuts, but the full hedged quantity still posts VM. Stacked
bars use a sequential "effective" decomposition (`eff_*` fields) that always sums to exactly 100%.

Receivables and cap (`borrowing_base.py`): over 90 days past due is ineligible; IG 85%, non-IG 75%. The
single-buyer cap is a share of the borrowing base it helps determine:
`BB = BB_inv + sum_j min(AR_j, cap * BB)`. Solved by active-set iteration (max 25 iterations), with an exact
O(n log n) sorted-suffix closed form as fallback when `1 - k * cap <= 1e-9` or iteration does not converge.
An 8-step `WaterfallLine` bridge reconciles gross inventory to the final base within 1e-6.

Stress (`stress_engine.run_stress_scenario`):
```
headroom          = max(0, min(facility_limit, BB) - drawn)
futures_mtm       = -sum(hedged_qty * spot * shock)          (per commodity shock)
vm_outflow        = max(0, -futures_mtm);   vm_inflow = max(0, futures_mtm)
im_addon          = im_stepup_fraction * baseline_IM  if max|shock| >= trigger - 1e-9  else 0
bb_cure           = max(0, drawn - shocked_BB)
margin_line_draw  = min(margin_line_limit, vm_outflow + im_addon)       (never funds the cure)
resources         = cash + shocked_headroom + vm_inflow + margin_line_draw
outflows          = vm_outflow + im_addon + bb_cure
net_liquidity_buffer (NLB) = resources - outflows
```
Regimes, strict priority: `CRITICAL_SQUEEZE` (NLB < 0), then `MARGIN_TRAP_WARNING` (VM not covered by the
margin line exceeds the increase in headroom), then `BB_DEFICIENCY_WARNING` (cure > 0), else `HEALTHY`.
UI labels (`REGIME_LABELS`): Out of cash, Margin trap, Collateral shortfall, Healthy. Enum values and saved files keep
their old names.

Sweep: 41 parallel shocks `np.round(np.linspace(-0.20, 0.20, 41), 6)` (rounding makes +0.10 exact).
Breakevens are linear interpolations: upside where NLB crosses zero, downside where shocked BB crosses drawn.

Scenario analytics (`scenario_analytics.py`):
- Shock grid: 17 x 17, metals shock vs softs/lumber shock, -20% to +20% in 2.5% steps.
- Monte Carlo LaR: winsorized daily log-return covariance over the last 250 observations, Cholesky,
  lognormal horizon moves (1, 5, 10, 20 days), default 5,000 paths, seed 7. The "5th percentile buffer" (and 1st) is
  a level of simulated NLB, not a loss; ES 95% is the mean of the worst 5%. Fewer than 20
  returns falls back to reference vols with zero correlation.
- Liquidity runway: 20 trading days of daily correlated paths (same covariance), seed 11, paths = sidebar
  path count. Each day applies the cumulative move since today through the engine; a path "runs short" on
  its first day with NLB < 0. Note: IM step-up follows the engine (based on the current cumulative move),
  so it is not path-dependent.
- Historical replay: today's quantities, receivables and drawn balance run through each day of the loaded
  price history with that day's 30-day vol. Stressed buffer = cash + headroom + rolling 5-day net VM - cure.

Hedge frontier (`hedge_optimizer.py`): for one commodity or all (`ALL_COMMODITIES = "ALL"`), hedge ratio
0% to 100% in 5% steps, each re-valued and run through the 41 shocks. "Liquidity-optimal" = most shocks with
NLB >= 0, ties to higher worst-case NLB, then higher ratio. It deliberately ignores price risk; the chart
shows unhedged value lost in a 20% fall next to it. For a single commodity it often says 0%; that is correct
for liquidity and is explained in the UI.

Crisis replay (`crisis_replay.py`): four episodes in `CRISIS_EPISODES`: `covid_2020` (2020-02-03 to
2020-04-30), `brazil_frost_2021` (2021-07-01 to 2021-08-31), `ukraine_2022` (2022-02-01 to 2022-04-29),
`cocoa_2024` (2024-01-02 to 2024-05-31). Prices fetched from Yahoo with a 70-day volatility lookback. Each
day's cumulative move from the episode start is applied to today's spot, with that day's observed 30-day vol
in the haircuts, through `run_stress_scenario`. Tickers with no history in the window are held at today's
price and listed as not covered.

Contingency funding plan (`contingency.py`):
- `breaking_moves`: per commodity alone, smallest rally (searched to +100% in 0.5% steps) that makes NLB < 0
  and smallest fall that makes shocked BB < drawn; linear interpolation.
- `trigger_ladder`: margin-trap onset, squeeze breakeven, deficiency breakeven and any downside critical
  point, read off the sweep.
- `build_contingency_plan`: for a target scenario (active scenario or worst sweep point), sizes four actions
  that each restore NLB = 0 on their own: raise cash (one for one), enlarge the margin line (only up to
  uncovered margin calls), raise the revolver limit (only if stressed BB exceeds the limit), cut hedges pro
  rata (bisection on a scale factor). Sorted sufficient first, then smallest size. `FundingAction` text
  fields carry no amounts; amounts are in `required_usd` / `capacity_usd` so the UI can format them in the
  reporting currency.

---

## 6. Ground truth figures (seed 42 sample, valuation date 2026-11-20)

Current default book (`tests/test_default_book.py`):

| Metric | Value |
| --- | --- |
| Gross / eligible inventory | 110.07M / 79.80M; hedged notional 93.49M |
| Gross AR / pre-cap eligible AR | 83.00M / 67.20M |
| Borrowing base at 15% cap | 144.94M; Example Chocolate AG capped; cutback 2.06M; 2 iterations |
| 17.5% / 20% cap tiers | 147.00M / 147.00M (none capped) |
| Baseline headroom / NLB | 7.00M / +12.50M Healthy (base already above the 140M limit) |
| +1% | NLB +11.57M Margin trap |
| +14% (default) | BB 158.09M, VM 13.09M, IM 1.20M, NLB -1.79M Out of cash |
| -20% | BB 126.17M, VM inflow 18.70M, cure 6.83M, NLB +16.16M BB deficiency |
| Breakevens | out of cash +12.09%, collateral shortfall -12.72% |
| Sweep regime counts | Healthy 13, Margin trap 12, Collateral shortfall 8, Out of cash 8 |
| Contingency plan at +14% | shortfall 1.79M; cash / margin line / limit increase 1.79M each; hedge cut 14% |
| Single-commodity breaking rallies | Gold +46.3%, Copper +55.6%, Cocoa +53.1%; Lumber, Coffee, Sugar none to +100% |

Legacy four-commodity book (original specification, pinned in `tests/conftest.py` fixtures `positions`,
`receivables`, `terms`, `sweep`; do not change): BB 114.12M (two largest buyers capped, 5.29M cutback),
17.5% tier 118.98M, 20% tier 119.41M, baseline NLB +9.62M, +14% NLB -1.22M, -20% cure 13.65M,
breakevens +12.41% / -5.45%, sweep 15 / 7 / 11 / 8. These prove the engines are unchanged.

Sample calibration: terminal prices GC 2710.00, HG 4.3500, LBR 565.00, CC 8150.00, KC 275.00 cents,
SB 17.10 cents; trailing 30-day vols exactly 15.5%, 23.5%, 38.5%, 51%, 36%, 27% (the last 30 draws are
standardized). Adding KC and SB left the first four series bit-identical (RNG draws appended in ticker order).

Real crisis replay results for the default book (live Yahoo data, as checked on 2026-11-22): Covid 2020 worst
NLB +6.48M (margin trap); Brazil frost 2021 +4.00M; Ukraine 2022 +6.71M; Cocoa 2024 -35.52M on 2024-04-19,
68 of 105 days critical, peak cumulative VM call 46.82M, cocoa +177.8% from episode start. Lumber is not
covered before August 2022.

---

## 7. User interface

### 7.1 Layout

- **Header**: title, data-source chip ("Synthetic sample prices" or the live date), and three buttons: Guide
  (methodology drawer), Report (HTML download), Settings (right-hand drawer: model, market data, simulation,
  configuration, share link, reset, author).
- **Scenario bar** (`scenario_bar`, sticky): shock slider, preset (applies when picked), per-commodity shocks, and the state
  of the scenario (`render_scenario_state`), the only place that names it. The sidebar starts closed ("Facility inputs").
- **Sections and tabs** (sticky, stable keys `tabs_main`, `tabs_collateral`, `tabs_stress`, `tabs_treasury`,
  `tabs_plan`): Overview; Collateral (Borrowing base, Inventory, Receivables); Stress (Stress sweep, Scenario heatmap,
  Comparison, Monte Carlo, Replays, Case study 2022); Treasury (Daily cash, Credit); Plan (Funding plan, Hedging).
- **Overview**: dismissible one-line hint; "Can we pay?" (counting headline, one sentence, "Available" and "Cash calls" bars
  that reconcile to the printed buffer); "When does it break?" (buffer chart with named zones and breakevens); "What fixes it?" (top
  three actions, each with two checks); "And day by day?" (daily engine, with the reason its figures differ).
- **Other tabs** carry the buffer next to the state in the scenario bar, then start with their content. Settings that only
  feed one result sit below it (margin, basis, ledger) or in a quiet expander above it (`quiet_*`).

| Tab | Content |
| --- | --- |
| Overview | The three steps and the day-by-day block described above |
| Borrowing base | Eligible collateral table; waterfall bridge; covenant position rows; CSV and JSON certificate downloads (USD); reconciliation ledger with bold subtotals |
| Comparison | Baseline, active and saved alternative; risk drivers one at a time |
| Inventory | Validated inventory editor (physical and hedged qty editable); haircut decomposition; 30-day vol history |
| Receivables | Validated receivables editor (add, edit, delete rows); concentration chart; cap tier table; solver check |
| Stress sweep | KPI row; treasury briefing; two-panel 41-point sweep; sources and uses waterfall; active shock ledger; full sweep table and CSV; methodology |
| Scenario heatmap | KPI row; 17 x 17 metals vs softs heatmap with zero contour and active point |
| Monte Carlo | KPI row (5th and 1st percentile buffer, ES, probabilities with horizon and start); distribution with red tail; correlation matrix; horizon vol table; liquidity runway section (KPIs, fan chart, cumulative shortfall chart) |
| Hedging | Commodity selector; KPI row; hedge frontier chart (buffer in rally, crash and worst case; unprotected loss) |
| Funding plan | Target selector (active / worst sweep point); KPI row; ranked remedial actions; early-warning triggers; single-commodity reverse stress table |
| Replays | Selector: loaded price history or one of four real episodes; provenance note; KPI row; three-panel chart; daily table and CSV for loaded history |
| Daily cash | Settings expander; deterministic daily projection (KPIs, liquidity and facility chart, cash flow waterfall, haircut sensitivity, ledger with CSV); path Monte Carlo (KPIs with sampling intervals, fan, survival, funding and deterioration distributions, tail decomposition, JSON export); validation expander (off by default) |
| Credit | LGD and insurance sliders; exposure, ECL and concentration; deterministic credit stress table; scheduled vs simulated credit Monte Carlo |
| Case study 2022 | Button loads observed TTF data; assumption inputs (EUR); KPIs; Play the year (browser-side animation of precomputed frames); variant table and CSV; price and margin chart; cash by variant; ledger CSV |

The Hedging tab also shows a stochastic frontier panel.

### 7.2 Session-state keys

Do not rename these keys; tests and callbacks depend on them.

| Key | Widget | Default |
| --- | --- | --- |
| `facility_limit_m`, `drawn_revolver_m`, `unrestricted_cash_m`, `baseline_im_m` | number inputs (USD M) | 140, 133, 5.5, 6.0 |
| `margin_line_m` | number input (USD M) | 0 |
| `cap_tier` | radio 15.0 / 17.5 / 20.0 | 15.0 |
| `im_trigger_pct`, `im_addon_pct` | sliders | 10, 20 |
| `feed_mode` | radio in Settings: synthetic sample / factor sample / live Yahoo / upload CSV | synthetic sample |
| `winsorize` | checkbox (5-sigma return winsorization) | True |
| `report_ccy` | select USD / EUR / CHF / GBP | USD |
| `parallel_shock` | slider -20..20 | 14 |
| `preset_name` | select in the scenario bar, applies on change | none |
| `override_enabled`, `shock_<TICKER>` | checkbox + six sliders -30..30 | False, 14 |
| `mc_horizon`, `mc_sims` | segmented control, select slider | 5, 5000 |
| `hedge_scope` | select (Hedging tab) | `ALL` |
| `cfp_target` | radio (Funding plan tab) | `active` |
| `replay_source` | select (Replays tab) | `loaded` |
| `reset_btn` | button (callback) | |

Advanced model keys (all reset by `reset_btn`; defaults in `ui/advanced_views.ADVANCED_WIDGET_DEFAULTS`):

| Key | Widget (tab) | Default |
| --- | --- | --- |
| `model_mode` | Settings radio Standard / Detailed | `legacy` |
| `contract_policy`, `im_mode`, `release_excess_im`, `apply_trigger_rule`, `ml_cut_pct` | Stress sweep, margin expander | `nearest`, `per_contract`, True, True, 0 |
| `margin_preset` + `apply_margin_preset_btn` | Stress sweep | first preset |
| `basis_preset` + `apply_basis_preset_btn` | Hedging, basis expander | A. Stable basis |
| `calib_window`, `sim_method`, `basis_vol`, `cf_mc_paths`, `bt_window` | Monte Carlo | 250 days, gaussian, 0, 2000, 125 |
| `cf_horizon`, `cf_ramp`, `cf_rev_rate`, `cf_ml_rate`, `cf_day_count`, `cf_rev_delay`, `cf_ml_delay`, `cf_cure_grace`, `cf_invoice_terms`, `cf_overdue_delay`, `cf_noncollected`, `cf_repay_ml`, `cf_sweep`, `cf_min_cash_m`, `cf_ml_cut_day` | Funding plan, ledger expander | 20, 5, 7.0, 8.0, 360, 1, 0, 2, 60, 15, [], True, True, 0, 1 |
| `save_alt_btn`, `clear_alt_btn` | Comparison | |
| `dl_config`, `config_upload`, `apply_config_btn` | Settings drawer | |

Advanced editors: `margin_editor_{nonce}` over `margin_df` and `basis_editor_{nonce}` over `basis_df` (latest
edits in `margin_edited_df` / `basis_edited_df`). They are drawn in both
modes; closing their tab commits the edits. Other advanced state: `compare_alt` (saved alternative ScenarioSpec JSON),
`active_spec_json`, `terms_base` (facility terms from a restored configuration that have no widget),
`config_error`, `config_message`. Every callback that bumps the nonce first calls `commit_pending_edits`.

Treasury upgrade keys (defaults in `ui/treasury_views.TREASURY_DEFAULTS`, all reset by `reset_btn`):
`tr_horizon` 30, `tr_paths` 500, `tr_method` gaussian, `tr_nu` 5, `tr_block` 5, `tr_lambda` 0.94, `tr_corr`
unconditional, `tr_window` "250 days", `tr_seed` 31, `tr_conf` 0.95, `tr_credit` scheduled, `tr_wrongway` 0,
`tr_dynamic` True, `tr_lender_pts` 0, `tr_margin_mode` fixed_per_contract, `tr_vol_mult` 1, `tr_min_cash_m` 0,
`tr_rev_rate` 0, `tr_delay` 1, `tr_redet` 1, `tr_turnover` 0, `tr_basis_vol` 0, `tr_extra_line_m` 0,
`tr_emergency_m` 0, `tr_validate` False, `cr_lgd` 0.6, `cr_insurance` 0, `hf_max_breach` 1.0, `cs_alt_line_m`
150, `cs_cash_m` 25, `cs_hedge` 1.0, `cs_loaded` False (set by the case study button), `cs_variant`.

Other session state: `editor_nonce` (incremented only by Reset, presets, a restored configuration and closing a tab with edits), `inventory_df`,
`receivables_df` (canonical editor baselines), `inventory_edited_df`, `receivables_edited_df` (latest edits;
a preset copies them into the baselines before bumping the nonce), `active_regime` (string, used by tests).

Editors: keys `inv_editor_{nonce}` and `ar_editor_{nonce}`. The inventory editor is keyed with
`num_rows="fixed"`, so Streamlit 1.67 keeps edits when calculated column values change; calculated columns
are recomputed from pending edits in `st.session_state[key]["edited_rows"]` each run (no two-click
reversion). Edited rows pass through `InventoryPosition.model_validate` / `ReceivableItem.model_validate`;
invalid rows fall back or are excluded with a warning.

### 7.3 Reporting currency

`ui/theme.py` holds a `ContextVar` with a `DisplayCurrency(code, symbol, usd_per_unit, source, as_of)`.
`fmt_millions`, `fmt_signed_millions`, `fmt_currency`, `money_divisor()` and `money_unit()` read it;
`localize_figure(fig)` swaps "$" and "USD M" text in figures, and `plotly_config()` gives Plotly the currency symbol as
a locale, so number formats put the sign before it. The model, inputs (labelled USD M), editors and
certificate exports always stay in USD. Explanations shown in the UI come from
`components.regime_explanation_text` (the core classifier's own text is in USD and is used only in exports).
Download-button callables run on another thread, so `build_report_html` receives the currency explicitly and
sets it with `using_currency`.

### 7.4 Credit committee report

`ui/report.py::build_report_html` returns one HTML file (about 5 MB because plotly.js is embedded once, so it
works offline): verdict table, borrowing base bridge and reconciliation, stress sweep, Monte Carlo chart and
table, runway fan, funding plan actions and triggers, footer with assumptions and author. Built lazily only
when the button is clicked (`st.download_button(data=callable)`).

### 7.5 Branding

`HOUSE_NAME = "Lademacher Commodities"` and `AUTHOR` (name, bio, GitHub, repo URLs) in `ui/theme.py`.
Certificates carry `"borrower": "Lademacher Commodities"` and `"currency": "USD"`. The author chose GitHub
only (no LinkedIn, no public email). Every place the house name appears says it is an illustrative book.

---

## 8. Design standards

Quiet editorial: white page, alignment, whitespace and 1px rules instead of boxes. Set natively in
`.streamlit/config.toml` and mirrored in `ui/theme.py` (change both together).

- Canvas and surfaces `#FFFFFF`, sidebar `#FAFAFB`; text `#1D1D1F` / `#424245` / `#6E6E73`; one accent `#0071E3`, small
  blue text `#0060C2`. One dominant figure per view. Radius 8 px. Shadows only on dialogs, menus and tooltips.
- No box inside a box. A `panel_*` container is a top rule and a heading; `panel_plain_*` has no rule. A figure row shows at
  most four figures (`MAX_FIGURES`), the rest open under "More figures".
- One sentence under a heading: `section_head` and `provenance_note` keep the first sentence visible and move the rest into
  the help tooltip or "Read more". Put the sentence that matters first; a colour that carries meaning is explained there.
- Charts: blue is the main series, slate the comparison and every outflow, red only a value below zero or an unfunded day.
  Regime tints come from `ZONE_TINT`, zone names stand above the plot. Volatility is one small panel per commodity.
- Semantic status colours (`STATUS`), used only for states the model defines: healthy `#166534` on
  `#ECFDF3`; caution `#9A3412` on `#FFF7ED` (margin trap, collateral shortfall, data fallback); breach `#991B1B` on
  `#FEF2F2` (out of cash, buffer below zero). Never invent thresholds to colour something.
- Commodity colours (`COMMODITY_COLORS`) are only for the few figures that name commodities by colour; reference lines dashed
  or dotted.
- Text sizes `FONT_SIZES` (12, 14, 17, 20, 26 px) plus one fluid headline size; never below 12 px in charts. One sans
  family everywhere (system font, Inter as web fallback) with tabular figures. Radii in `RADIUS`, shadows in `SHADOW`.
- Motion through `MOTION` tokens (bars 350 ms, count 400 ms, regime 250 ms, tab 200 ms, content 180 ms), all off
  under `prefers-reduced-motion: reduce`. No keyframe animations. Only elements that open something lift on hover.
- Numbers: `fmt_number` (true minus, sign before currency, no signed zero, n/a).
- Chart text never sits under a line: `polish_figure()` (called by `localize_figure`, or directly for
  figures that are not localized) adds a surface-coloured halo to annotations and outside labels, makes
  annotation chips opaque and anchors top legends to the figure frame so wrapped legend rows get room.
  The heatmap's $0 frontier is drawn along cell edges (`_sign_boundary`), never through cell values.
- Charts: one `apply_institutional_layout()`; titles live in the surrounding panel heading (`chart()` helper
  in `ui/views.py`), never inside the figure; `st.plotly_chart(..., width="stretch", theme=None,
  config=plotly_config())`; single y-axis per panel (use `make_subplots` rows, never dual axes); waterfall
  totals use `y=None`; add `add_vrect`/`add_hrect` to a subplot only after it has a trace (Plotly silently
  drops shapes on empty subplots).
- Analytical panels are keyed containers `st.container(key="panel_<name>")`, styled through the
  stable `st-key-panel_*` class.
- Tables: `show_table(df, [Col(field, label, kind)], details=[...])`; money kinds put the unit in the header; columns
  that do not fit at 1440 px sit behind "Show details". Long text goes in wrapped HTML rows (`render_action_list`,
  `render_trigger_list`, `render_audit_rows`).
- Copy: plain, factual, sentence case, no buzzwords, no em-dashes or en-dashes (a test scans `app.py`,
  `ui/*.py` and `README.md` for em-dashes). Units on every input label.
- Checked layouts: 1440 x 900 (primary), 1280 x 800, 1920 x 1080 (content capped at 1480 px), 390 x 844
  (every tab, 2026-12-24).

Library guardrails (also in `CLAUDE.md`): never `use_container_width`; no `applymap`, `inplace=True`,
chained assignment or `dtype == object`; never pass user edits through `model_copy(update=...)` (it skips
validation; use `model_validate`); Plotly title dicts, hex or 0-255 rgba colours, no `titlefont`; yfinance
`download(..., auto_adjust=True, progress=False, threads=False, timeout=...)`, no custom requests session.

---

## 9. Data sources and resilience

| Source | Use | Fallback |
| --- | --- | --- |
| `data/sample_prices.csv` | default; offline; deterministic seed 42 synthetic series | regenerated automatically if missing |
| Yahoo Finance via yfinance (no key) | live prices (`feed_mode` live), 1 year | a failed ticker is retried once alone (cocoa falls back to its listed contract); if one still fails, only that commodity uses sample prices and the header and inventory table say so; a full failure shows one sentence with a retry button and is cached for 60 s at most |
| Uploaded CSV | columns Date, GC=F, HG=F, LBR=F, CC=F, KC=F, SB=F in exchange quote units | rejected file -> bundled sample with message; under 20 returns -> reference vols |
| Yahoo FX `EURUSD=X`, `GBPUSD=X`, `CHFUSD=X` | reporting currency | bundled closes from 2026-11-20: EUR 1.096972, GBP 1.308644, CHF 1.184694 USD per unit |
| Yahoo history for four crisis windows | Replays tab | without internet the tab shows a notice; the rest of the app is unaffected |

Important honesty points already in the UI: bundled prices are labelled synthetic (not observed history);
sample correlations are near zero by construction (the MC tab says so); crisis replays list uncovered tickers;
the house is illustrative.

---

## 10. Testing

Run `.venv/bin/python -m pytest`. 365 tests, no warnings (counts below are for the files listed; the architecture
test is parametrized over every `core/*.py`):

| File | Tests | Guards |
| --- | ---: | --- |
| test_advanced_model.py | 40 | margin rounding and IM, no IM double counting, legacy reconciliation (neutral settings equal legacy on 100 random scenarios; steps sum to the total), cocoa example, margin line financeability, basis identity, presets, Pareto, calibration windows, PSD repair, simulation reproducibility, factor sample, percentile intervals, backtest, three-day ledger hand cases (flat, delayed funding, same-day funding, capacity exhausted, IM trigger, interest, cure grace, collections, reconciliation of cash and debt), cash-flow Monte Carlo, comparison, config round trip and bad files, sensitivities |
| test_advanced_app.py | 15 | AppTest: legacy default unchanged, switch to advanced, neutral advanced settings show the legacy buffer, settings change results, margin and basis presets, factor feed, save alternative, reset of all advanced state, configuration restore valid and invalid (nothing applied on error) |
| test_architecture_and_app.py | 37 | core import boundary, banned patterns, no em-dashes, no local paths, chart JSON serialization, Streamlit `AppTest` runs (load, regimes at +14 / 0 / -20, cap tier, presets, reset, editor edits, MC controls, per-commodity overrides, hedging scope, offline crisis replay, margin line, EUR currency, funding plan target), exact tab labels |
| test_data_feed.py | 29 | sample calibration, cents scaling, vol math, winsorization, cleaning, live loader fallbacks |
| test_borrowing_base.py | 19 | aging, advance rates, cap tiers, waterfall identity, solver edge cases, 1,000-portfolio fuzz test |
| test_stress_engine.py | 17 | legacy regimes, IM boundary symmetry, breakevens, mixed shocks, certificate export |
| test_new_analytics.py | 14 | hedge frontier, runway, crisis replay with faked Yahoo, margin line (exact and vectorized), contingency plan actions verified by re-running the engine, breaking moves |
| test_haircuts.py | 13 | haircut checkpoints, clamping, over-hedging, zero inventory |
| test_default_book.py | 10 | current six-commodity ground truth (section 6) |
| test_cache_helpers.py | 8 | cache wrappers equal direct engines, data status labels, live timeout |
| test_scenario_analytics.py | 8 | vectorized engine equals exact engine, grid, Monte Carlo, replay |
| test_treasury_engine.py | 30 | hand-calculated daily engine benchmarks: multi-day worked example, zero movement, delayed drawdown, unfunded shortfall, sweep, commitment fee, VM signs (long/short, up/down, zero), IM call and lagged release, no duplicate VM, vol-scaled IM, zero collateral, commitment cap, deficiency cure, haircut limits, redetermination, aging, cap solver vs legacy, sale and purchase collateral flows, invariants, invalid inputs |
| test_credit_basis_units.py | 21 | horizon PD, insurance and recovery split, ECL, zero and certain default, default-rate calibration with correlation and wrong-way loading, transition matrix, delay without loss, insured claim timing, partial recovery, downgrade ineligibility, disputes, units, currency, roll cash, maturity mismatch, EWMA and OU checks, calendar |
| test_simulation_and_frontier.py | 19 | seed reproducibility, Student t normalization and tails, correlation targets, synchronized bootstrap, matrix repair, GARCH recovery, data preparation, LaR / ELS / breach / path maximum on a constructed run, intervals, Kupiec and Christoffersen, backtest without look-ahead, moments, cross-check against the advanced ledger, default book day-3 breach, haircut sensitivity ordering, Monte Carlo reproducibility, Pareto and labels, case study on a test series, TTF fetch validation |
| test_presentation.py | 6 | currency context, `localize_figure`, FX fallback, certificate borrower, HTML report in USD and EUR |

No test touches the network (Yahoo calls are monkeypatched or faked). In `AppTest`, never call `.set_value()`
on a data editor; write `at.session_state["inv_editor_<nonce>"]` edit dicts instead.

Verification habit used for presentation-only changes: hash all core outputs before and after (borrowing base,
stress, sweep, tiers, grid, Monte Carlo samples, replay, certificate) and confirm they are identical; confirm
`git diff -- core/ data/` is empty.

---

## 11. Decision log (chronological, with reasons)

1. **Initial build** to a detailed specification: four commodities, exact audited checkpoints, `core/`/`ui/`
   split, Pydantic v2, CoW-safe pandas, 41-point sweep. Python 3.12 venv because system Python is 3.9.
2. **Dark visual pass, then replaced.** A first dark, gradient-heavy redesign was later replaced by the owner's
   request for a restrained light institutional design (section 8). Gauge, donut and regime ribbon were
   removed; the gauge's 85% / 95% bands were invented thresholds and violated the "model-defined states only"
   rule.
3. **Extended analytics:** vectorized engine (validated against the exact engine), 17 x 17 heatmap, Monte
   Carlo LaR, historical replay, Overview cockpit.
4. **Deployment readiness:** caching layer, live-feed timeout and fallback, data-status indicator,
   methodology expander, headless config, error details limited to type, bounded requirements, README brief.
5. **Moved from a temporary workspace** to a permanent local project folder; `.venv` rebuilt; git initialised; pushed to GitHub; deployed to Streamlit Cloud (Python 3.12, `app.py`, no secrets).
6. **Coffee and sugar added** (owner's request). Required a recalibrated facility (140M / 133M / 5.5M / 6.0M)
   so all four regimes still appear and +14% stays critical; the largest buyer raised to 28M so the concentration
   cap still binds. The original four-commodity book was pinned in tests as an engine regression.
7. **Hedge-ratio optimizer, liquidity runway, real crisis replays** (owner picked all three). Crisis replays
   apply relative moves to today's book rather than historical levels; uncovered tickers held flat and
   disclosed rather than proxied.
8. **Research-backed round** (FSB, FCA, LME Clear guidance on contingency funding plans and reverse stress
   tests; 2022 reporting on bank margin lines for traders). Owner chose: contingency funding plan, margin
   financing line, author panel and branding, credit committee report, reporting currency; audience =
   trading-house desk; bio "Commodity trade finance and risk analytics"; GitHub only; house name
   "Lademacher Commodities". The margin line defaults to 0 so ground truth stays unchanged.
9. **Advanced model** (branch `feature/advanced-liquidity-model`, owner's master prompt): exchange-style margin,
   physical basis, daily cash-flow ledger, calibrated simulation, scenario comparison, saved configurations,
   Overview hierarchy. Added as a second model mode so the audited legacy model and all ground truth stay
   untouched; neutral advanced settings reproduce legacy exactly. Default IM figures are illustrative (share of
   contract notional at the sample price), not exchange notices, because current requirements could not be
   verified and the prompt forbids invented figures. Kept on the feature branch until reviewed.

---

## 12. Known limitations

- **Bundled data is synthetic**, with independent draws per commodity, so correlations are near zero and
  Monte Carlo tails on the sample are mild (for example P(critical squeeze) 0% at 5 days). Live data gives
  realistic co-movement.
- **Advanced model limits:** see section 14.5. In advanced mode the sweep, heatmap and hedge frontier
  use the advanced engine; legacy Monte Carlo, runway, replays and funding plan always use the legacy engine.
- **Model simplifications (legacy mode):** quantities, receivables and drawn balance held fixed; price shocks do not change
  volatility (except in crisis replays, which use observed vol); IM step-up is a single fraction of baseline
  IM triggered by the largest move, not an exchange per-contract or SPAN-style model; no basis risk (futures
  and physical move together); margin settled in cash on the shock day; runway IM step-up is not
  path-dependent; no funding costs or interest.
- **Hedge optimizer** optimizes liquidity only and can recommend 0% for a single commodity; read it with the
  unprotected-loss panel.
- **Crisis replays need internet**; CME physical lumber (`LBR=F`) has no Yahoo history before August 2022, so it
  is held flat in the 2020, 2021 and 2022 episodes. No proxy exists on Yahoo (`LB=F` and `LBS=F` are delisted).
- **Reporting currency** converts outputs only; inputs and exports remain USD.
- **Visual coverage:** CHF and GBP are unit-tested but were not viewed in the browser.
- **Report size** is about 5 MB because plotly.js is embedded for offline use.
- **Streamlit-version-specific behaviour:** the inventory editor relies on Streamlit 1.67 keeping edits for
  keyed fixed-row editors when data values change; `requirements.txt` therefore requires
  Streamlit 1.67 or newer.

---

- **Treasury upgrade limits:** see `docs/METHODOLOGY.md` section 17 (simplified facility terms, illustrative
  parameters, proxy margin, synthetic basis and curve, illustrative credit model, memory of large runs).

## 13. Remaining tasks and backlog

Open items:
1. Done 2026-11-23: README screenshot (`docs/dashboard.png`) and live link.
2. Visual check of CHF and GBP modes at 1280 px (EUR was checked on 2026-12-24).
3. Done 2026-12-24: Streamlit floor raised to 1.67 (keyed tabs with `on_change`, right-hand dialog, v2 components).

4. Done 2026-11-23: `feature/advanced-liquidity-model` fast-forwarded into `main` and live at
   https://commodity-liquidity-workbench.streamlit.app (secret `WORKBENCH_DEFAULT_FEED = "live"`).
5. Advanced follow-ups (sweep, heatmap and hedge frontier done 2026-11-23): funding plan and runway through
   the advanced engine; volatility-dependent IM; replace illustrative IM defaults with dated exchange notices entered as user assumptions.

Done 2026-11-23: funding cost, carry and receivable dilution reserve as sidebar inputs (sidebar, "Funding cost,
carry and dilution"), all zero by default so calibrated figures are unchanged. Interest on the drawn balance
plus carry on physical inventory value, over a horizon in days (actual/360), is a cash outflow in every engine;
the dilution reserve is deducted from eligible receivables before the advance rate and shown as its own
bridge step. Example: 8% revolver rate, 30 days, lowers the +14% buffer by 0.89M to -2.68M. Also added that
day: first-visit guide, README screenshot, shareable scenario links (`?s=`), advanced sweep/grid/frontier.

Technical debt and next steps after the treasury upgrade (2026-11-23):
- Consolidate `core/cashflow_engine.run_cashflow_ledger` into `core/treasury_engine.run_treasury` (they agree
  where features overlap, tested in `test_new_engine_reproduces_existing_ledger_where_features_overlap`).
- Legacy Monte Carlo, runway, funding plan and the HTML report still use the legacy engine; the report does not
  yet include the Treasury, Credit or case study sections.
- `run_treasury` allocates every ledger field before trimming to the summary set; allocate only the summary
  fields in Monte Carlo runs to cut memory (about 150 MB transient at 2,000 paths x 90 days).
- Observed futures curves and physical price series, if a licensed source becomes available, would replace the
  synthetic curve and basis.

Ideas offered but not yet chosen by the owner (good next candidates):
- LinkedIn link in the author panel if the owner provides a URL.

How to work on this project (the owner's preferred workflow):
- The owner describes changes in plain words; for open-ended requests, offer options as a click-through
  question first, then build what they pick.
- Keep financial results unchanged unless the change is the point; if a request moves the calibrated figures,
  say so, update `tests/test_default_book.py`, `README.md`, `CLAUDE.md` and this file, and keep the legacy book
  tests passing.
- After changes: run the full test suite, check affected tabs in a browser at 1440 x 900 (restart the server
  after editing `ui/` or `core/`), commit with the attribution line, `git push`, then confirm the live app
  redeployed.

---

## 14. Advanced model (branch `feature/advanced-liquidity-model`)

Selected with the sidebar **Model mode** (default Legacy). Legacy mode is byte-for-byte the audited model; all
ground truth in section 6 is unchanged (fingerprint of every core output compared before and after).

### 14.1 Exchange-style margin (`core/margin_engine.py`)
- Hedges trade in whole contracts (`contract_policy`: nearest, floor, ceil, or continuous = legacy). The
  residual quantity stays unhedged and moves the borrowing base like unhedged inventory.
- VM = signed contracts x multiplier x (F1 - F0); shorts receive in a fall. VM nets across commodities.
- IM per commodity = |contracts| x IM per contract x stress multiplier + fixed add-on. Posted IM sits at the
  exchange and is never counted as liquidity; only the change moves cash (additional IM out, excess released
  in if `release_excess_im`). `apply_trigger_rule` multiplies a commodity's IM by (1 + step-up size) when its
  own move reaches the sidebar trigger (the per-commodity analogue of the legacy rule).
- Default IM per contract is **illustrative**: 10% gold, 8% copper, 12% lumber, 15% cocoa, 10% coffee, 8% sugar
  of contract notional at the bundled sample price on 2026-11-20, rounded to 100 USD (gold 27,100; copper
  8,700; lumber 1,900; cocoa 12,200; coffee 10,300; sugar 1,500). Edited rows become `user` assumptions.
- Margin line: capacity = limit x (1 - cut); it funds financeable VM payable and additional IM only, never a
  deficiency cure.
- Margin presets (illustrative, not exchange history): price shock only; IM x1.5 with no price move; +15%
  rally with IM x1.5; softs IM x1.75; cocoa +25% with IM x1.6; margin line cut 50%.

### 14.2 Basis (`core/basis_risk.py`)
Basis = physical minus futures as a percent of futures. Physical P1 = F1 x (1 + b0 + db); collateral uses
P1 x (1 - liquidation discount). Economic P&L identity: physical + futures = basis P&L + unhedged price P&L
(liquidation cost reported separately). Presets A to E are illustrative. The Hedging tab shows economic P&L
against cash and a Pareto view (worst-case buffer vs unhedged crash loss) with no weights; margin need at +20%
and basis exposure are reported per ratio.

### 14.3 Daily cash-flow ledger (`core/cashflow_engine.py`)
Daily order: price move and VM, IM change, collections, interest (ACT/360 or 365), borrowing base and
deficiency (cure after grace), funding arrivals, repayments (margin line from margin receipts, surplus swept to
revolver), new funding requests (revolver limited by permitted borrowing, margin line by capacity), shortfall =
cash below the minimum after same-day funding. Available liquidity = cash + funds in transit + unused revolver.
Collections rule (illustrative): current invoices at invoice terms, overdue at the overdue delay, ineligible or
listed buyers never. Scenario moves ramp linearly over `ramp_days`. Hand-checked three-day cases are in
`tests/test_advanced_model.py`.

### 14.4 Calibration and simulation (`core/market_calibration.py`)
Windows 60 / 125 / 250 days / maximum over joint returns; covariance repaired to the nearest PSD matrix if
needed; reference vols when fewer than 20 observations. Methods: Gaussian, block bootstrap (5 days), stressed
covariance (vol x1.5, correlation 0.6, 50% weight). Factor sample feed: synthetic, seed 7, market loading 0.35,
sector loading 0.35, same end prices as the seed-42 file (which is not modified). Counterfactual backtest of the
5-day hedge VM forecast (overlapping windows; indicative only; on synthetic feeds it checks consistency only).
LaR sampling intervals use order statistics.

### 14.5 Reference figures and discrepancies (default book, +14% parallel, advanced defaults)
- Advanced buffer -2.61M vs legacy -1.79M. Reconciliation: whole-contract rounding 0.00; per-contract IM model
  -0.82 (posted 10.11M vs legacy baseline 6.0M; additional 2.02M vs legacy step-up 1.20M); basis, liquidation
  and margin line steps 0.00 at defaults.
- Without the trigger rule the advanced buffer is -0.59M (no IM increase at +14%).
- Ledger: first unfunded day 3 with a one-day revolver delay; the 140M facility limit binds by day 5 and a 2.7M
  gap persists until overdue collections on day 15. At -20% VM receipts repay the revolver, so the ledger shows
  no deficiency cure, while the instantaneous legacy model shows a 6.83M cure: the two answer different
  questions (end-of-day snapshot vs path with receipts applied).
- Cash-flow Monte Carlo (2,000 paths, Gaussian, 250 days, seed 21): P(any unfunded day) about 23%.
- Sensitivities at +14%: IM x1.5 -6.06M; hedge 10 points lower +1.78M; margin line +10M +10.00M; cash +5M
  +5.00M; basis -5% and AR advance -10 points 0.00 (borrowing base above the facility limit, so collateral
  changes do not move availability).
- Advanced sweep, grid and frontier (`core/advanced_analytics.py`, added 2026-11-23): squeeze breakeven +11.21%
  (legacy +12.09%), deficiency breakeven -12.72%, sweep 13/11/8/9, grid 9.3% squeeze (27 of 289), worst -8.22M
  at metals and softs +20%; frontier optimum 50% (current 85%), worst-case buffer +0.30M. Neutral settings
  reproduce the legacy sweep, grid and frontier exactly (`tests/test_advanced_analytics.py`).
- Limits: legacy Monte Carlo, runway, replays and funding plan remain legacy engine; IM does not depend on simulated volatility; no intraday calls, cross-margining, fees or taxes;
  collections rule and all basis values are assumptions.

### 14.6 Saved configurations (`core/scenario_comparison.py`)
`WorkbenchConfig` JSON, `kind` = commodity-liquidity-workbench, `version` = 1: model mode, positions (exactly
six), receivables, facility terms, margin, basis, scenario extras, trigger rule, cash-flow settings, scenario
and simulation state, reporting currency. Market data is not included. Restore validates everything (size
limit 1 MB, UTF-8, JSON, kind, version, Pydantic, UI tier checks) before changing any state; nothing in the
file is executed.

---

## 15. Institutional upgrade: daily treasury engine (2026-11-23)

Owner's brief: upgrade the financial mathematics (dynamic treasury, dynamic collateral, tail risk, basis and
curve, counterparty credit, multi-objective hedging, a 2022 case study, validation, CI, documentation) without
changing audited figures. Implemented as new instrument-agnostic modules (section 3) and three tabs; the
legacy and advanced models are untouched and every pinned figure in section 6 is unchanged.

Calculation order on each simulated day, state variables, equations, conventions (LaR as a deterioration,
breach threshold, haircut versus advance rate), the worked example and limitations are in
`docs/METHODOLOGY.md`. Key design decisions:
- One engine (`run_treasury`) carries all path-dependent state; credit outcomes, market paths, haircut and IM
  policies are inputs. Negative cash is allowed only as an unpaid obligation and is reported as a shortfall.
- Cash reconciliation and the net-worth identity are computed every day and exposed as residuals.
- The adapter keeps day-0 eligible inventory equal to the legacy figure (same haircut parameters).
- The case study fetches observed `TTF=F` data on a button press (no network on normal reruns or in tests) and
  never substitutes synthetic prices. Case study money is EUR and is not converted to the reporting currency.
- Buyers are fictional and receive an illustrative rating bucket from the investment-grade flag.

Reference figures (bundled sample, defaults unless stated; Treasury settings as listed in section 7.2):
- Active scenario +14% over 5 days, 20 or 30 day horizon: first unfunded day 3 (2026-11-25, same as the
  advanced ledger), minimum available liquidity -2.61M, peak unfunded requirement 4.64M; borrowing base day 0
  144,942,532 (equal to legacy).
- Haircut sensitivity at +14%: static, dynamic, +5 points and weekly redetermination -2.61M (base above the
  commitment, so haircuts do not bind); +15 points -8.79M; +15 capped at +2 per redetermination -8.08M.
- Monte Carlo, Gaussian, 500 paths, seed 31, 30 days, staggered default book: out of liquidity 0.0%, cash timing gap
  6.4%, LaR 95% 5.12M, ELS 6.52M, funding p95 0.21M. Before 2026-12-24 every default invoice was overdue and
  collected on one day: P(breach) 35.2%, LaR 6.29M, ELS 7.69M, funding p95 1.71M.
- Stochastic frontier (all commodities, 20 days, Student t, 300 paths): unhedged and fully hedged both breach
  often (falls versus rallies); funding need is lowest around 30% to 50% hedged, economic downside lowest at 100%.
- Case study with observed 2022 TTF data (as fetched 2026-11-23; vendor revisions can move these): peak TTF
  339 EUR/MWh (26 August); static financing economic P&L -3.18M EUR, peak cumulative VM paid 258.78M EUR, peak
  funding need 127.34M EUR; combined adverse 147.33M EUR; combined with the EUR 150M alternative line 50.16M EUR
  (two-day delay). Volatility-scaled IM rises from about 12M to 63M EUR.

Performance (local, Python 3.12): app cold run 2.40 s before the upgrade, 3.19 s after; warm rerun 0.69 s
before, 0.94 s after. Deterministic 30-day run 0.02 s; Monte Carlo 500 x 30 days 0.04 s, 2,000 x 90 days 0.38 s;
GARCH calibration (six assets) 0.36 s; frontier 11 ratios x 300 paths 0.44 s.

---

## 16. Product redesign (2026-12-24, branch `feature/professional-product`, not pushed)

Owner's brief: make the workbench look and behave like a professional product. One commit per item:

1. One headline (static buffer); daily figures in their own block; probabilities name horizon and start; each action is
   checked against the static gap and the daily peak (`core/plan_check.py`).
2. "Out of liquidity" and "cash timing gap" replace one breach share; the old measure stays in the engine.
3. Sample prices are labelled synthetic; fictional buyers; a due date per invoice (14.7M of 83.0M overdue); whole contracts.
4. Live feed: per-ticker retry, listed cocoa contract, sources per commodity, plain message with retry, tabs keep their place.
5. Scenario bar and settings drawer; presets apply when picked.
6. One-line summary on every tab except Overview; content starts within 350 px at 1440 x 900.
7. Overview in three steps; comparison, collateral mix and risk drivers moved to their tabs.
8. Motion, change chip, progress line, playable case study; only the open tab is drawn.
9. Standard / Detailed names, one number style, readable headers.
10. Two-button chart menu, "Show details" in wide tables, six text sizes, named zones.

Slider response at 1440 px (medians, local, range by machine load): headline 630 to 800 ms before, 160 to 365 ms after; whole
Overview 1,180 to 1,750 ms before, 180 to 385 ms after. Pinned figures are unchanged. The decision to keep synthetic prices and relabel them, instead of rebuilding
the sample at market levels, was the default in the brief; rebuilding would move every pinned figure.

## 17. Quiet editorial redesign (2026-12-25, branch `feature/quiet-editorial`)

Owner's brief: too many boxes, too much text, crowded controls, uneven charts; audience recruiters and interviewers; keep
every feature. Presentation only: no file in `core/` and no figure changed.

1. White page without cards; sidebar closed by default; quiet header buttons; one-row scenario bar with the state at its end.
2. One name per state everywhere: Out of cash, Margin trap, Collateral shortfall, Healthy.
3. Overview: very large number on white, two bars on one scale, buffer chart, three action rows, three daily figures.
4. Actions are rows (action, amount, static gap, daily peak) that open for explanation and trade-off.
5. One chart style; rows without an amount are left out of the cash bridge; the haircut sensitivity greys what does not differ.
6. HTML report in the same style.

Tests that checked old wording or old elements were updated (state names, action checks, hint text, the state line on
Overview); `tests/ui_helpers.page_text` now also reads heading tooltips. No assertion on a figure was removed, except that
the regime count next to the breakeven is no longer matched as display text; `tests/test_default_book.py` still pins it.
