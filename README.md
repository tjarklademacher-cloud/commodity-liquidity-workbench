# Commodity Collateral, Borrowing Base & Liquidity Stress Workbench

> **Live app:** [commodity-liquidity-workbench.streamlit.app](https://commodity-liquidity-workbench.streamlit.app)
> (live Yahoo Finance prices, refreshed every 15 minutes; the first visit after a quiet spell takes about
> 30 seconds to wake the app)

![Workbench overview: scenario bar, the net liquidity buffer beside available cash and cash calls, and the first step of the buffer chart](docs/dashboard.png)

A Streamlit desk tool for the treasury, trading and risk team of a physical commodity merchant financed
by an asset-based revolving facility. The modelled book belongs to Lademacher Commodities, an illustrative
trading house. It
values a hedged Gold, Copper, Lumber, Cocoa, Coffee and Sugar book plus a trade receivables ledger, produces a borrowing
base certificate, and measures how much cash and revolver headroom remain when prices move.

*The image shows the bundled sample data, which a local copy opens on.*

## In one minute

**The question.** Can a merchant whose stock is fully hedged still run out of cash? Yes: futures losses are paid in cash
the same day, while the gain on the stock arrives only when the goods are sold.

**What the sample book shows**

- If every price rises by 14%, cash calls of $14.29M meet $12.50M of available liquidity: a shortfall of $1.79M.
- Cash runs out at a rise of 12.09%. At a fall of 12.72% the collateral no longer covers the loan.
- Raising $1.79M closes the gap if everything settles at once. Covering every single day takes $9.61M, because
  revolver draws arrive a day after the request and initial margin is posted on whole contracts.

**How it is built**

- The financial model is plain Python and never imports the user interface; tests enforce this.
- 365 automated tests, including multi-day examples calculated by hand, run on every push.
- Prices come from Yahoo Finance, a CSV upload or a labelled synthetic sample.

**Where to start.** Move the price shock on the Overview, then open Stress, Case study 2022, which runs observed 2022
Dutch gas prices through a hypothetical hedged merchant.

## Commercial problem

A merchant that hedges physical inventory with short futures is protected on price but not on cash.
When prices rally, the futures lose money that must be paid in variation margin the same day, and
exchanges raise initial margin as volatility rises, while the matching gain on the physical stock
only turns into cash when the goods are sold or the lender advances against them. That advance is
capped by haircuts, single-buyer concentration limits and the committed facility size, so a solvent,
fully hedged book can still run out of liquidity in a spike. In a sell-off the borrowing base shrinks
below the drawn balance and the lender can require a deficiency paydown.

## Architecture & modules

```
core/   pure Python models (no Streamlit or Plotly imports, enforced by tests)
ui/     design system (theme.py), Plotly charts, Streamlit components, cache wrappers
app.py  Streamlit entry point
data/   bundled price history used offline and as the live-feed fallback
tests/  pytest suite, including Streamlit AppTest end-to-end runs
```

The app has five sections: **Overview**, **Collateral** (borrowing base, inventory, receivables), **Stress** (sweep,
heatmap, comparison, Monte Carlo, replays, case study), **Treasury** (daily cash, credit) and **Plan** (funding plan, hedging).

<details>
<summary><b>What each tab answers, and how</b></summary>

| Module | What it answers | Logic in plain terms |
| --- | --- | --- |
| **Overview** | Can we pay, when does it break, what fixes it? | Three steps. The static stress result is the single headline, beside two bars (available cash against cash calls). The buffer chart names its zones and marks both breakevens. The three best actions follow, each checked against the static gap and against the daily peak. A separate block, "And day by day?", shows the daily-engine figures and says why they differ (timing of draws, whole-contract initial margin). |
| **Borrowing base** | What can we borrow today? | Eligible inventory plus eligible receivables, bridged step by step from gross values, with CSV and JSON certificate export. |
| **Inventory** | Why is each advance rate what it is? | Haircut = base rate + volatility add-on above a reference vol + penalty for the unhedged share, clamped to 10% to 65%. |
| **Receivables** | How much does buyer concentration cost? | Receivables over 90 days past due are excluded; investment-grade buyers advance at 85%, others at 75%. No single buyer may exceed a cap percentage of the borrowing base, which is solved as a fixed point because the cap depends on the base it helps set. |
| **Stress sweep** | At what price move do we run out of cash? | Parallel shocks from -20% to +20% in 1% steps. Net liquidity buffer = cash + headroom + margin inflows, minus margin calls, initial margin step-up and deficiency cure. Breakevens are interpolated between grid points. |
| **Scenario heatmap** | Which mixed moves are dangerous? | Metals (Gold, Copper) and softs/lumber (Lumber, Cocoa, Coffee, Sugar) shocked independently on a 17 × 17 grid, with the zero-buffer contour drawn. |
| **Comparison** | How does this scenario compare? | Baseline, active scenario and a saved alternative side by side, plus risk drivers changed one at a time. |
| **Monte Carlo** | How bad is a bad week, and how long can we last? | Thousands of correlated price paths over 1, 5, 10 or 20 trading days, drawn from the recent return covariance via Cholesky decomposition. Reports the 5th and 1st percentile buffer (levels), expected shortfall and regime probabilities, each labelled with its horizon and starting point. The liquidity runway follows daily paths for 20 trading days: a percentile fan of the buffer and the share of paths that have run short by each day. |
| **Hedging** | How much should we hedge? | Sweeps the hedge ratio of one commodity, or all at once, from 0% to 100%. Each ratio is re-valued (the unhedged haircut penalty changes) and run through the 41 parallel shocks. The liquidity-optimal ratio keeps the buffer at or above zero in the most shocks; it is shown next to the inventory value left unprotected in a 20% fall. A stochastic frontier below runs every ratio through the same simulated paths and the daily engine, and plots economic downside against the 95th percentile funding need with Pareto-efficient, dominated and infeasible ratios marked; no ratio is presented as universally optimal. |
| **Funding plan** | What breaks us, and what fixes it? | A contingency funding plan as regulators ask of commodity traders: single-commodity reverse stress test (smallest rally that exhausts liquidity, smallest fall that opens a deficiency), early-warning triggers read off the sweep, and the size of each remedial action (cash, margin financing line, revolver accordion, pro rata hedge cut) that restores a zero buffer. Each action gets two checks: does it cover the static gap, and does it cover the daily peak? |
| **Daily cash** | Day by day, when does the cash run out, and why? | A path-dependent daily engine: each day inherits the previous day's state (cash, restricted margin, inventory, receivables, payables, debt). Variation margin, initial margin, collections, supplier payments, interest, fees, borrowing base redetermination, deficiency cure and a funding waterfall with delays. Exact cash reconciliation and a net-worth identity every day. Haircut sensitivity, a cash flow waterfall, an exportable ledger, and a Monte Carlo over the same engine with five return models (Gaussian, Student t, block bootstrap, EWMA, GARCH) reporting two separate measures, out of liquidity (cash plus undrawn credit below zero) and cash timing gap (cash below the minimum while credit is still available, with tested remedies), Liquidity-at-Risk as a deterioration, expected liquidity shortfall, funding percentiles and a survival curve. Optional out-of-sample validation. |
| **Credit** | What do late payers and defaults do to liquidity? | Counterparty exposure, concentration, insured share and expected credit loss (PD × LGD × uninsured exposure, illustrative PDs). Deterministic stresses (largest buyer late, downgraded, defaulting) through the daily engine, against simulated correlated defaults with optional wrong-way loading. |
| **Replays** | How would today's book have fared in real stress? | Either the loaded price history (borrowing base, daily margin, 5-day stressed buffer), or observed Yahoo Finance futures prices for four real episodes: Covid-19 crash 2020, Brazil coffee frost 2021, Russia-Ukraine shock 2022, cocoa squeeze 2024. Each day's cumulative move is applied to today's spot prices, with that day's observed 30-day volatility in the haircuts. Commodities without history in a window (CME physical lumber before August 2022) are held at today's price and flagged. |
| **Case study 2022** | Why can a hedged merchant run out of cash? | Observed 2022 TTF gas futures prices (Yahoo Finance, fetched on request) applied to a clearly hypothetical gas storage merchant that is short futures against its stock. Variants add one mechanism at a time: operations and payment timing, dynamic haircuts and volatility-scaled margin, synthetic location basis, customer delay and default, and an alternative committed line. Economic P&L stays small while the cash requirement peaks far above it. A Play button walks through the year with price, cumulative margin and cash moving together. |

</details>

**How the page works**

- The scenario bar under the title (price shock, preset, per-commodity shocks, state) stays visible while you
  scroll. A preset applies as soon as it is picked.
- The sidebar holds facility terms only. Market data, model, simulation, configuration and the share link are in
  Settings; the method is in Guide.
- A slider move updates the headline in well under half a second. Bars glide, the headline counts and a line
  below it names the change. All motion stops under the system's reduced-motion setting.

**Desk features**

- **Margin financing line.** An optional bank line (sidebar, default none) that funds variation and
  initial margin calls but not a borrowing base deficiency cure, as banks provided to traders in 2022.
- **Reporting currency.** Outputs in USD, EUR, CHF or GBP at a live Yahoo Finance rate, with a bundled
  2026-11-20 rate as fallback. Inputs, the model and certificate exports stay in USD.
- **Credit committee report.** One-click self-contained HTML report (verdict, borrowing base, stress
  sweep, percentile buffers, runway, funding plan) that opens without the app.

**Standard and Detailed model**

**Model mode** in Settings switches between the Standard model (default) and the Detailed model. The code and saved
configurations call them `legacy` and `advanced`. With neutral detailed settings (fractional contracts, baseline-plus-step-up IM, zero basis) both give the same
buffer, and a reconciliation table shows how each detailed assumption moves the result.

- **Exchange-style margin.** Whole futures contracts with the residual left unhedged; variation margin and
  initial margin kept separate; initial margin per contract per commodity, stress multipliers, a per-commodity
  step-up trigger, and margin stress presets. Posted initial margin is never counted as liquidity. Default
  per-contract figures are illustrative (a share of contract notional), not current exchange requirements.
- **Basis risk.** Physical price = futures × (1 + basis); opening basis, basis shocks and liquidation discounts
  per commodity, with presets. Economic P&L (physical, futures, combined) is shown against cash, and hedge
  ratios are shown on a Pareto chart without hidden weights.
- **Daily cash-flow ledger.** Day-by-day margin, collections, interest, borrowing base cure with grace, and
  funding with delays; first unfunded day, peak gap and a downloadable ledger. A cash-flow Monte Carlo runs the
  same ledger over simulated paths.
- **Calibration.** 60 / 125 / 250 day or full windows, PSD repair, Gaussian, block bootstrap or stressed
  covariance, a synthetic factor sample with explicit correlations, a provenance panel and a counterfactual
  backtest of the margin forecast.
- **Saved configurations.** Download every input as versioned JSON and restore it later; uploads are validated
  field by field and never executed.

**Daily treasury engine and institutional upgrade**

The Daily cash, Credit and Case study tabs, the Overview projection panel and the stochastic hedge frontier run
on one instrument-agnostic daily engine (`core/treasury_engine.py`). Its defaults leave every published figure
unchanged (zero rates, no minimum cash, no physical turnover, scheduled collections), and a test shows it
reproduces the Detailed model's daily ledger where their features overlap. Full specification, equations, the worked
example and limitations: [docs/METHODOLOGY.md](docs/METHODOLOGY.md). Implementation log:
[docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md).

- Separate economic P&L, realized cash, restricted collateral, debt and undrawn capacity; initial margin is
  restricted cash, never an expense; variation margin is counted once.
- Dynamic haircuts from path volatility, lender tightening and contractual limits; haircut-only and
  haircut-plus-advance-rate conventions with a double-deduction warning.
- Futures curve with rolls (no cash beyond costs at the roll), mean-reverting synthetic basis, unit and
  currency conversion with dimension checks.
- Counterparty payment delays, disputes, downgrades below eligibility, defaults with insurance claims and
  recoveries paid later, and a one-factor correlated default model whose default rates match their targets.

**Key assumptions (Standard model)**

- Quantities, the receivables ledger and the drawn balance are held fixed across scenarios.
- Haircuts use the current 30-day realized volatility; a price shock does not change volatility.
- Variation margin is settled in cash on the shock day; initial margin steps up by a set fraction once
  any commodity moves by more than the trigger (default 10%).
- Liquidity states are assigned in priority order: Out of cash (buffer below zero), Margin trap
  (margin calls exceed new headroom), Collateral shortfall (base below drawn balance), Healthy.

**Default book (bundled data, valuation date 2026-11-20)**

Six commodities: Gold (COMEX), Copper (COMEX), Lumber (CME), Cocoa (ICE), Coffee (ICE arabica, 37,500 lbs
per contract) and Sugar No. 11 (ICE, 112,000 lbs per contract). Coffee and sugar are quoted in US cents
per pound and converted to USD per pound on load.

| Metric | Value |
| --- | --- |
| Borrowing base at 15% buyer cap | $144.94M (one buyer capped, $2.06M cutback) |
| Facility limit / drawn | $140.0M / $133.0M |
| No shock | Net buffer +$12.50M, Healthy |
| +1% parallel shock | Margin trap: the base already exceeds the limit, so a rally adds margin calls but no availability |
| +14% parallel shock | Net buffer −$1.79M, Out of cash |
| Breakevens | Out of cash above +12.09%, collateral shortfall below −12.72% |

The original four-commodity book and its audited figures ($114.12M base, −$1.22M at +14%) remain pinned
in the test suite as a regression check on the engines.

## Data & resilience

- **Bundled sample (default).** `data/sample_prices.csv` holds 260 business days of front-month prices
  for `GC=F`, `HG=F`, `LBR=F`, `CC=F`, `KC=F` and `SB=F`, generated deterministically (`seed=42`) with stated
  30-day volatilities. The levels are not market prices, so the app labels them "Synthetic sample prices" and shows no
  price date for them. The app opens on this data with no network access, keys or
  uploads required.
- **Live feed (optional).** Yahoo Finance via `yfinance`, no API key. The response is checked for empty
  frames (how rate limits surface), missing tickers, short history and non-positive prices. A ticker that
  fails is retried once on its own; cocoa (`CC=F`) has no usable continuous history on Yahoo, so the listed
  contract is used. If one commodity still fails, the others stay live and the header and inventory table name
  the source of each commodity. If all fail, the app says so in one sentence and offers a retry; failed loads are
  cached for a minute at most, not 15.
- **Factor sample (optional).** A second synthetic series with stated factor loadings, generated in memory,
  for realistic co-movement offline. It is labelled synthetic wherever it is used.
- **Custom CSV (optional).** Columns `Date, GC=F, HG=F, LBR=F, CC=F, KC=F, SB=F`, in exchange quote units. Invalid files fall back to the
  bundled data with a message. Short files use reference volatilities when 30-day vol cannot be computed.
- **Caching.** Live loads are cached for 15 minutes; the stress sweep, heatmap, replay and Monte Carlo
  runs are cached on their full inputs, so slider moves and tab switches do not recompute unchanged work.
  The cache is shared across visitors, so a hosted copy queries Yahoo at most once per 15 minutes.
- **Funding cost, carry and dilution (optional).** Revolver interest, inventory carry over a chosen horizon
  and a receivable dilution reserve can be entered in the sidebar. They default to zero, so the published
  figures assume none; no rates are assumed for you.
- **Shareable links.** Settings, "Share a link to this scenario" gives a URL that carries
  every input (compressed into `?s=`). Opening it validates the whole configuration before applying it;
  price data is not included, so the recipient sees the scenario on their own market data.
- **Auto-refresh.** With the live feed selected, an open page reruns itself once the 15-minute cache has
  expired and picks up the new prices. Yahoo quotes are delayed, and the model uses daily closes, so a
  shorter interval would not add accuracy.
- **Crisis episodes.** Fetched from Yahoo Finance on first use and cached for a day. Without internet
  the Replays tab shows a short notice and every other view keeps working.
- **2022 TTF case study.** Yahoo Finance `TTF=F` (continuous front-month Dutch TTF gas futures, EUR/MWh),
  2022 daily closes, fetched only when the case study is opened and cached for a day. A vendor-assembled
  continuous series with roll jumps. Without internet the tab shows a notice; no synthetic prices are
  substituted for it.
- **Secrets.** None are required. No credentials are read or stored.

## Testing and validation

The suite (`.venv/bin/python -m pytest`) covers the audited Standard figures, the Detailed model, Streamlit
`AppTest` runs of the whole interface and the new engines. The new tests use expected values calculated by
hand in the test file (not produced by the code under test): a multi-day worked example, variation margin signs
for long and short positions, initial margin calls and releases, delayed drawdowns, deficiency cures, the
commitment cap, dynamic haircut limits, receivable aging, insurance claims, recoveries, partial payments, unit
conversions, rolls and maturity mismatch, plus accounting invariants (cash reconciliation, net-worth identity,
no cash from inventory appreciation, zero P&L for zero exposure). Monte Carlo tests cover seed reproducibility,
Student t covariance normalization, synchronized bootstrap rows, correlation targets, GARCH parameter recovery,
default-rate calibration and path-maximum funding. GitHub Actions (`.github/workflows/ci.yml`) runs static
checks, the financial benchmarks, the full suite with coverage and a headless server health check. A passing
test count is not a substitute for financial review; see the validation notes in the methodology.

## Reproducibility

Every simulation takes an explicit seed (shown in the interface and recorded in the Monte Carlo JSON export
with the method, horizon, paths and settings). The bundled price file is regenerated deterministically with
`python -m core.data_feed --generate-sample`. The daily ledger, sensitivity tables, credit tables, frontier and
case study results can be downloaded as CSV.

## Model limitations

This is a research and educational financial modelling project, not a validated production trading,
treasury or credit decision system. Financing agreements are simplified; haircut, margin, basis, curve and
credit parameters are illustrative assumptions, not lender, exchange or rating agency data; the
volatility-scaled initial margin is a proxy, not an exchange margin model; physical prices are futures plus a
synthetic basis; the bundled sample is synthetic. Full list in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Author

Built by **Tjark Lademacher**, commodity trade finance and risk analytics.
GitHub: [tjarklademacher-cloud](https://github.com/tjarklademacher-cloud).
Lademacher Commodities is an illustrative book; positions, receivables and facility terms are not real.

## Local setup & testing

Requires Python 3.11 or later.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python -m streamlit run app.py
```

```bash
.venv/bin/python -m pytest
```

Development tools used by CI (static checks and coverage):

```bash
.venv/bin/pip install -r requirements-dev.txt
```

To rebuild the bundled price file:

```bash
.venv/bin/python -m core.data_feed --generate-sample
```

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), create an app from the repository with main
   file `app.py`, and pick Python 3.12 under Advanced settings.
3. To open the hosted copy on live prices, add `WORKBENCH_DEFAULT_FEED = "live"` under the app's
   Settings > Secrets. Without it the app opens on the bundled sample. No other secrets are needed.
4. Free apps sleep after a period without visitors; the next visitor wakes them in about 30 seconds.
