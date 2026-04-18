# MiroFish Multi-Agent Market Simulation
**Version:** Realistic Engine v3 + Confidence Engine v4  
**Built:** April 2026

---

## What's Included

```
engines/
  realistic_engine_v3.py   — Main simulation engine (502 S&P 500 stocks × 60 months)
  confidence_engine.py     — Confidence Engine v4 (5-component scoring system)
  thesis_engine.py         — Investment thesis generator (500-path Monte Carlo)

data/
  realistic_simulation_v3.json   — Latest simulation output (502 stocks, all confidence scores)
  sp500_stock_universe.json      — 502 S&P 500 stock definitions + betas
  sp500_fundamentals.json        — Financial ratios for 498 stocks (ROE, FCF, P/E, etc.)
  sp500_current_prices.json      — Snapshot prices (510 tickers)
  representative_agents_500.json — 500 MiroFish institutional agent profiles
  all_theses.json                — Pre-generated investment theses for all 502 stocks
  agent_personas/
    persona_cache_full.json      — 517 LLM-generated agent personas

dashboard/
  market-sim-dashboard/          — React + Express dashboard (run with npm install && npm run dev)

agent-workflow/
  index.html                     — D3.js agent workflow diagram (open directly in browser)

cohr_thesis.html                 — COHR investment thesis (highest-confidence stock, open in browser)
```

---

## Quick Start

### Run the simulation
```bash
cd engines/
pip install numpy scipy
python realistic_engine_v3.py
# Output: ../data/realistic_simulation_v3.json
```

### Generate a thesis for any stock
```bash
cd engines/
python thesis_engine.py AAPL    # replace with any S&P 500 ticker
```

### Run the dashboard
```bash
cd dashboard/market-sim-dashboard/
npm install
npm run dev
# Opens at http://localhost:5000
```

---

## Architecture Summary

**Agent Layer**
- 5,000 retail community agents (6 Census-derived archetypes, regional sector preferences)
- 500 MiroFish institutional agents (7 behavioral parameters: risk tolerance, momentum sensitivity, herd susceptibility, loss aversion, reaction speed, contrarian factor, sector affinity)

**Macro Environment**
- 3-state Markov chain (bull / neutral / bear) with true stochastic seeding (os.urandom)
- Sector rotation: 30+15 month harmonic cycles across 11 GICS sectors
- GARCH-like vol regime clustering (capped at 1.50× in bear state)

**Price Formation**
```
R_i = β_i × M_t × 0.88 + sector_factor + demand_signal + ε_it + quality_drift_i
```
- Returns: Student-t(4)/√2 distribution, 1.4× left-tail amplification, +0.1433 mean correction
- Skewness target: −0.5 to −1.0

**Confidence Engine v4** (5 components, 0–100 scale)
| Component          | Weight | What It Measures                                      |
|--------------------|--------|-------------------------------------------------------|
| Consensus Strength | 25 pts | abs(mean_stance × β × sector_mult) / 1.50 × 25       |
| Persistence        | 20 pts | Direction-aligned months × (1 − flip_penalty) × 20   |
| Alpha Generation   | 20 pts | Years beating 11.5% CAGR annual hurdle × 20          |
| Regime Resilience  | 15 pts | clamp(1 − unfav_months/60 × β_difficulty, 0.2, 1) × 15|
| Archetype Support  | 20 pts | Weighted archetype alignment / dynamic_true_max × 20  |

**Tiers:** Very High ≥85 | High ≥70 | Medium ≥50 | Low <50

---

## Dependencies

```
Python:   numpy, scipy
Node.js:  see dashboard/market-sim-dashboard/package.json
```

Note: The 30,791 community agents file is excluded from this export (21MB).  
The simulation samples 5,000 agents from `representative_agents_500.json` at runtime.

---

## Live Deployments
- Forward Simulation Dashboard: https://www.perplexity.ai/computer/a/multi-agent-market-simulation-NhrJ61NVR1CQF4VbvyeW1g
- COHR Investment Thesis: https://www.perplexity.ai/computer/a/cohr-investment-thesis-mirofis-QwhluGXfQU6.UsFO0HpE8g
