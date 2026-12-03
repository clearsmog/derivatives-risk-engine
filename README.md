<h1 align="center">derivatives-risk-engine</h1>

<p align="center">
  Price a 27-trade book, revalue it over 500 days, and report VaR, P&amp;L attribution and the FRTB SBM charge.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
  <a href="https://github.com/clearsmog/derivatives-risk-engine/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/clearsmog/derivatives-risk-engine/tests.yml?branch=main&style=flat-square&label=tests" alt="tests workflow status"></a>
  <img src="https://img.shields.io/badge/FRTB-MAR21%20%C2%B7%20MAR32-2563eb?style=flat-square" alt="FRTB MAR21 and MAR32">
  <img src="https://img.shields.io/badge/cubes-Atoti-1f2937?style=flat-square" alt="Atoti">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-64748b?style=flat-square" alt="MIT license"></a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pnl-distribution-dark.png">
  <img src="docs/images/pnl-distribution-light.png" alt="Histogram of firm daily P&L over 500 synthetic days with VaR 99% at 55.0m and ES 97.5% at 57.0m" width="100%">
</picture>

| 27 trades, 5 desks | Firm VaR 99% | Sum of desk VaRs | FRTB SBM charge | PLA test |
|:-:|:-:|:-:|:-:|:-:|
| commodities, equity, rates, FX, credit | **55.0m** | 91.3m | **1,038m** | rates desk fails both proxy models |

A daily market-risk batch for a multi-asset derivatives book: pricing, Greeks,
historical VaR and ES by full revaluation, stress tests, P&L explain, the FRTB
P&L attribution test, and the FRTB sensitivities-based method (SBM) charge
across GIRR, credit spread, equity, FX and commodity risk. Results load into two
[Atoti](https://www.atoti.io) cubes: one for VaR and stress by desk, book,
counterparty or asset class, one for sensitivities by risk factor and tenor.

The SBM charge is standardised-approach capital without the default risk
charge (DRC) and the residual risk add-on (RRAO); neither is computed here.
The DRC would be material for this book: the credit desk has sold 2.5bn of
index protection, bought single-name protection of matching CS01 and bought
400m of high-yield protection.

The book and the market history are synthetic. Every name, size and price is
invented.

## How the batch fits together

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/pipeline.dark.png">
  <img src="docs/diagrams/pipeline.light.png" alt="Pipeline: market, portfolio and scenarios feed pricing; pricing feeds sensitivities and full-revaluation P&L vectors; these feed VaR/ES, P&L explain and PLA, FRTB SBM and two Atoti cubes" width="100%">
</picture>

## Quick start

```
uv sync
uv run pytest                              # 61 tests; without Atoti the cube test skips (60 run)
uv run python scripts/run_demo.py          # risk pack -> outputs/risk_pack.md
uv sync --extra cube
uv run --extra cube python -m derivatives_risk_engine.cube   # cubes + web UI
uv run --group docs python scripts/export_gallery.py         # README charts -> docs/images/
```

## The book

| Desk | Positions |
|---|---|
| COMMODITIES | Brent-indexed LNG supply contracts resold at JKM / TTF; a zero-cost collar, capped swap and fixed swap sold to downstream buyers; partial bank hedges (swaps, Asian calls, Brent options) |
| EQUITY | SPX 3m puts paid for by selling 1y calls (zero premium); a Euro Stoxx put (EUR, so it carries FX); an NWT down-and-out call; forwards sized to hedge SPX and NWT delta |
| RATES | A PV01-neutral USD 2s10s steepener, a 1y x 10y payer swaption, a EUR 5y receiver |
| FX | A long EUR forward, a short 3m EUR call, a long 1y EUR put |
| CREDIT | ACME 5y protection bought against CDX IG protection sold, CS01-neutral; ZETA 3y (high yield) protection bought |

## What it computes

| Module | Does |
|---|---|
| `market.py` | Every input is a named risk factor (price, rate, spread or vol) with pillars, so bumps, scenarios and FRTB mapping work the same way for every asset class |
| `pricing.py` | Black-76; arithmetic Asians by lognormal moment matching (checked against Monte Carlo); a down-and-out call by the reflection formula (checked against Monte Carlo with the Broadie-Glasserman-Kou shift); Bachelier swaptions; CDS on a hazard curve bootstrapped to reprice every quote |
| `instruments/` | Commodity swaps, Asians and futures options; equity options, forwards and a barrier; FX forwards and Garman-Kohlhagen options; OIS swaps and swaptions; CDS. Each leg declares the risk-factor pillars it depends on |
| `sensitivities.py` | Bump-and-reprice first and second derivatives per leg and pillar: cash delta and gamma, PV01, CS01, vega, volga, theta; plus the MAR21 FRTB sensitivities |
| `scenarios.py` | A 500-day correlated multi-asset history (Student-t days, volatility clustering, curve factors, a 60-day stress window) and six named stresses |
| `var.py` | Full-revaluation VaR 99% and ES 97.5%, and Greeks-based proxies to compare against |
| `pnl_explain.py` | HPL against RTPL split into delta, gamma, vega, theta and unexplained; the MAR32 PLA test per desk against three risk models |
| `frtb.py` | MAR21 sensitivities-based method for GIRR, CSR non-securitisation, equity, FX and commodity: delta, vega and curvature, three correlation scenarios, per desk and firm-wide. Parameters with paragraph references in [`docs/mar21-parameters.md`](docs/mar21-parameters.md) |
| `cube.py` | Two Atoti cubes. VaR and ES are taken on summed P&L vectors, so they aggregate correctly at any level and match Python to the cent |

## Results on the sample book (USD)

**VaR and diversification.**

| Desk | VaR 99% 1d | ES 97.5% 1d |
|---|--:|--:|
| COMMODITIES | 53.1m | 57.8m |
| CREDIT | 12.8m | 11.5m |
| FX | 11.1m | 11.2m |
| RATES | 9.0m | 10.8m |
| EQUITY | 5.3m | 5.7m |
| **Firm** | **55.0m** | **57.0m** |
| Sum of desks | 91.3m | 96.9m |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/var-diversification-dark.png">
  <img src="docs/images/var-diversification-light.png" alt="Desk VaRs sum to 91.3m against a firm VaR of 55.0m, a 36.3m (40%) diversification benefit" width="100%">
</picture>

**Greeks against full revaluation.** At firm level the book is dominated by
linear commodity and FX delta, and a Greeks proxy lands within 1.5% of full
revaluation (delta only 55.8m, adding gamma 54.8m, adding vega 55.2m, full
55.0m). The equity desk is different: once its delta is hedged, vega explains
more of its daily P&L than delta does (standard deviation 1.8m against 1.0m
over 250 days), and cross terms such as spot-vol leave 0.13m a day
unexplained.

**Stress.** The firm gains in a 2022-style gas squeeze (+955m, from the
supply contracts' long-gas, short-oil shape) and loses in an oil spike with
gas flat (-182m). In a 2020-style crash the equity desk's puts and
long-vega position gain 195m and the credit desk's net protection gains 112m.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/stress-dark.png">
  <img src="docs/images/stress-light.png" alt="Heatmap of stress P&L by desk and scenario in USD m" width="100%">
</picture>

**P&L attribution (Spearman / KS, 250 out-of-sample days).**

| Desk | Full risk factors | One factor per curve, fitted betas | Anchor copied onto the curve |
|---|---|---|---|
| COMMODITIES | 1.000 / 0.012 green | 0.936 / 0.056 green | 0.927 / 0.160 red |
| CREDIT | 1.000 / 0.012 green | 1.000 / 0.012 green | 0.999 / 0.024 green |
| EQUITY | 0.999 / 0.020 green | 0.982 / 0.036 green | 0.976 / 0.076 green |
| FX | 1.000 / 0.012 green | 0.977 / 0.028 green | 0.956 / 0.060 green |
| RATES | 1.000 / 0.012 green | 0.422 / 0.196 red | 0.432 / 0.192 red |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pla-zones-dark.png">
  <img src="docs/images/pla-zones-light.png" alt="PLA zones: all desks green under full risk factors; rates red under both proxies; commodities red under the naive proxy" width="100%">
</picture>

- The full model uses the same pricer and risk factors as HPL, so it only
  measures Taylor truncation and passes trivially.
- The naive proxy fails the commodity desk on KS alone: it ranks days almost
  as well as the fitted model but copies front-month volatility onto back
  months that move less, so its P&L distribution is too wide.
- The rates desk fails both proxies because its main position is a
  PV01-neutral steepener: a one-factor model sees the level of the curve and
  the steepener has no level risk. In the synthetic history the slope factor pivots at 5y, which is also
  the proxy's anchor pillar, so this failure is built in; it shows the
  mechanism rather than a finding about real markets.

**FRTB SBM charge.** 1,038m firm-wide, binding in the low correlation
scenario. This is SA capital excluding the DRC and RRAO.

| Risk class | Delta | Vega | Curvature | Total |
|---|--:|--:|--:|--:|
| Commodity | 368.3m | 12.3m | 0 | 380.6m |
| CSR non-sec | 321.8m | 0 | 0 | 321.8m |
| GIRR | 133.6m | 31.8m | 0 | 165.5m |
| FX | 95.2m | 10.8m | 25.8m | 131.9m |
| Equity | 9.9m | 28.0m | 0 | 37.9m |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/frtb-capital-dark.png">
  <img src="docs/images/frtb-capital-light.png" alt="FRTB SBM charge by risk class split into delta, vega and curvature" width="100%">
</picture>

- **Credit basis gets little relief.** The ACME vs CDX position is
  CS01-neutral, but it is only half-hedged after risk weights: the single
  name (bucket 4) carries 3.0% and the index (bucket 17) 1.5%, so the
  weighted sensitivities are 336.7m against -168.4m. The two buckets then
  offset at the 45% cross-bucket correlation, which removes most of the
  index leg's benefit. With ZETA (59.5m weighted) the credit spread charge is
  321.8m, close to the ACME leg on its own.
- **FX curvature** (25.8m) comes from the short ATM EUR call.
- **TTF and JKM** are distinct commodities (MAR21.83) and correlate at the
  bucket-6 65%. Treated as one commodity at two delivery locations (99.9%),
  the firm figure is 1,066m: the book is long both hubs, so a higher
  correlation gives less diversification.
- **Scale.** Risk weights are calibrated to stressed ES over liquidity
  horizons of 10 to 120 days, not to a daily move, so an SBM charge well
  above 1-day ES is expected.

## Conventions and choices worth knowing

- **Sensitivities.** For each leg and pillar the engine stores d1 and d2 in
  the units the scenarios move: simple return for prices (cash delta, cash
  gamma), absolute change for rates, spreads and vols. The Taylor P&L is then
  one formula for every asset class. FRTB sensitivities follow MAR21.19-25:
  one-sided 1bp for PV01 and CS01, one-sided 1% for equity, FX and commodity,
  vega times implied vol (normal vol for swaptions, which MAR21.28 allows).
- **Rates** are single-curve OIS: the zero curve both discounts and projects,
  floating legs compound the overnight rate, fixed legs pay annually on plain
  year fractions.
- **Credit.** Hazard rates are piecewise constant and bootstrapped so each
  pillar CDS prices at its quote; premium accrued to default is included.
  Simplified against the ISDA standard model (no day-count or step-in
  conventions).
- **Vol** is an ATM term structure with no smile, interpolated in total
  variance and flat beyond the last pillar; the barrier option is therefore
  priced without skew.
- **FRTB choices** the text leaves open are listed at the top of `frtb.py`.
  One reading worth knowing: MAR21.57 sets gamma_rating to 50% only between
  buckets 1 to 15 of different rating, so an HY name against the IG index
  bucket takes the full 45% sector gamma.
- **VaR quantile.** The loss at rank `floor((n - 1) * 1%)` in ascending order
  (numpy `lower`, Atoti `mode="inc", interpolation="lower"`). ES averages the
  worst `floor(n * 2.5%)` days. The two are different estimators: on 500 days
  VaR 99% is the 5th-worst loss and ES 97.5% is the mean of the 12 worst, so
  ES comes out below VaR when losses fall away quickly after the 5th, as
  they do for the credit desk.
- **Theta** is the change in value over one business day with the market
  unchanged. Swaps include the overnight accrual. CDS theta is clean: the
  premium accrued over the day is excluded, so it shows pull-to-par and
  roll-down but not carry. HPL and RTPL both use it, so the PLA test is
  unaffected.
- **P&L explain does not age the book** along the test path: each day's move
  is applied to today's positions.

## Limitations

- Synthetic market data; `synthetic_history` returns the same shape a real
  history would.
- No smile or skew anywhere; the down-and-out call would be worth less under
  equity skew.
- FX forwards use covered interest parity with no cross-currency basis.
- Oil indexation uses same-month Brent (real contracts lag, e.g. 3-0-1), and
  commodity Asians average one contract's forward over its own delivery month.
- Out of scope: CSR securitisation, equity repo, inflation and cross-currency
  basis risk factors, the default risk charge, the residual risk add-on (the
  barrier and Asian options would likely attract it), the internal models
  approach beyond PLA, and CVA.
- The Atoti community edition is free for non-commercial use, and each release
  stops working 100 days after it comes out. Upgrade the package if the cube
  refuses to start.

## References

- BCBS Basel Framework: MAR21 (sensitivities-based method, version in force
  from 1 Jan 2023) and MAR32 (backtesting and P&L attribution).
- Black, F. (1976). The pricing of commodity contracts. *Journal of Financial
  Economics* 3(1-2), 167-179. [doi:10.1016/0304-405X(76)90024-6](https://doi.org/10.1016/0304-405X(76)90024-6)
- Levy, E. (1992). Pricing European average rate currency options. *Journal of
  International Money and Finance* 11(5), 474-491. [doi:10.1016/0261-5606(92)90013-N](https://doi.org/10.1016/0261-5606(92)90013-N)
- Reiner, E. and Rubinstein, M. (1991). Breaking down the barriers. *Risk*,
  September 1991. No DOI; listed in [Rubinstein's vita](https://web.archive.org/web/20010304140048/http://in-the-money.com/pages/vita.htm).
- Broadie, M., Glasserman, P. and Kou, S. (1997). A continuity correction for
  discrete barrier options. *Mathematical Finance* 7(4), 325-349. [doi:10.1111/1467-9965.00035](https://doi.org/10.1111/1467-9965.00035)
- Garman, M. B. and Kohlhagen, S. W. (1983). Foreign currency option values.
  *Journal of International Money and Finance* 2(3), 231-237. [doi:10.1016/S0261-5606(83)80001-1](https://doi.org/10.1016/S0261-5606(83)80001-1)
- Bachelier, L. (1900). Théorie de la spéculation. *Annales scientifiques de
  l'École normale supérieure* 17, 21-86. [doi:10.24033/asens.476](https://doi.org/10.24033/asens.476)
- O'Kane, D. and Turnbull, S. M. (2003). Valuation of credit default swaps.
  *Quantitative Credit Research Quarterly* (April 2003), Lehman Brothers, 28-44.
  No DOI; listed in [Turnbull's CV](https://www.bauer.uh.edu/sturnbull/documents/CV-SMTurnbull-Aug_05_2018.pdf).
