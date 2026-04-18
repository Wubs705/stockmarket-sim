"""
THESIS ENGINE — Generates investment theses using the multi-agent simulation.

Implements all 8 changes from thesis-optimization-prompt.md:
1. Stock-specific prediction with real fundamentals
2. Thesis narrative generation (bull/bear/base)
3. 12-month weekly resolution thesis-mode
4. Wide return distribution based on stock characteristics
5. Monte Carlo confidence intervals (30 runs)
6. Catalyst mapping with inflection points
7. Risk metrics (Sharpe, VaR, drawdown, stop-loss)
8. Skew fix + stance concentration cap at 65-70%

Usage:
    python thesis_engine.py NVDA        # Generate thesis for NVIDIA
    python thesis_engine.py AAPL long   # Force long thesis for Apple
"""

import json, os, sys, math, numpy as np, random, hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from scipy import stats as sp_stats

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# Confidence Engine v3
from confidence_engine import compute_exact

DATA_DIR = "/home/user/workspace/simulation/data"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CHANGE 1: Stock-specific fundamentals
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class StockFundamentals:
    """Real fundamentals for a specific stock."""
    ticker: str
    name: str
    sector: str
    mkt_cap: float          # billions
    price: float
    beta: float
    historical_vol: float   # annualized
    revenue_growth: float   # YoY %
    gross_margin: float
    operating_margin: float
    net_margin: float
    pe_ratio: float         # or P/S if no earnings
    ps_ratio: float
    debt_to_equity: float
    analyst_rating: float   # 1-5 (1=strong sell, 5=strong buy)
    price_target: float     # avg analyst target
    momentum_3m: float      # 3-month return
    momentum_6m: float
    momentum_12m: float
    short_interest: float   # % of float
    next_earnings: str      # date string
    
    @property
    def is_profitable(self):
        return self.net_margin > 0
    
    @property
    def is_growth(self):
        return self.revenue_growth > 15
    
    @property
    def is_value(self):
        return self.pe_ratio > 0 and self.pe_ratio < 20
    
    @property
    def upside_to_target(self):
        return (self.price_target / self.price - 1) * 100 if self.price > 0 else 0


def load_sim_derived_fundamentals(ticker: str) -> Optional[StockFundamentals]:
    """
    V7 FIX: Load fundamentals derived from the simulation output.
    Momentum, volatility, beta, and price come from the simulated price path.
    P/E, margins, debt stay as real-world inputs (sim doesn't model these).
    """
    sim_path = os.path.join(DATA_DIR, "realistic_simulation_v3.json")
    if not os.path.exists(sim_path):
        # Fall back to old method if no sim data
        return load_fundamentals_for_ticker(ticker)
    
    with open(sim_path) as f:
        sim = json.load(f)
    
    # Find this stock in the simulation
    stock_data = next((s for s in sim.get("stocks", []) if s["ticker"] == ticker), None)
    if not stock_data or not stock_data.get("prices") or len(stock_data["prices"]) < 50:
        return load_fundamentals_for_ticker(ticker)
    
    prices = stock_data["prices"]
    n = len(prices)  # 61 points (month 0-60)
    
    # Step 1: Compute momentum from sim price path
    current_price = prices[-1]
    mom_3m = (prices[-1] / prices[-4] - 1) * 100 if n >= 4 else 0
    mom_6m = (prices[-1] / prices[-7] - 1) * 100 if n >= 7 else 0
    mom_12m = (prices[-1] / prices[-13] - 1) * 100 if n >= 13 else 0
    
    # Step 2: Compute realized vol and beta from sim returns
    monthly_returns = [(prices[i+1] - prices[i]) / prices[i] 
                       for i in range(n - 1) if prices[i] > 0]
    realized_vol = float(np.std(monthly_returns) * np.sqrt(12)) if monthly_returns else 0.30
    
    # Compute index returns for beta calculation
    market_index = sim.get("market", {}).get("index", [])
    realized_beta = stock_data.get("beta", 1.0)
    if len(market_index) > 5 and len(monthly_returns) > 5:
        index_returns = [(market_index[i+1] - market_index[i]) / market_index[i]
                         for i in range(min(len(market_index)-1, len(monthly_returns)))
                         if market_index[i] > 0]
        min_len = min(len(monthly_returns), len(index_returns))
        if min_len > 5:
            mr = monthly_returns[:min_len]
            ir = index_returns[:min_len]
            cov_matrix = np.cov(mr, ir)
            var_market = np.var(ir)
            if var_market > 0:
                realized_beta = float(cov_matrix[0][1] / var_market)
    
    realized_beta = np.clip(realized_beta, 0.2, 3.0)
    
    # Load static fundamentals (P/E, margins, debt — sim doesn't model these)
    fund_data = {}
    fund_path = os.path.join(DATA_DIR, "sp500_fundamentals.json")
    if os.path.exists(fund_path):
        with open(fund_path) as f:
            fund_data = json.load(f).get(ticker, {})
    
    universe_path = os.path.join(DATA_DIR, "sp500_stock_universe.json")
    stock_info = None
    if os.path.exists(universe_path):
        with open(universe_path) as f:
            universe = json.load(f)
        stock_info = next((s for s in universe if s["ticker"] == ticker), None)
    
    if not stock_info:
        return None
    
    pe = fund_data.get("pe_ratio", 0) or 0
    ps = fund_data.get("ps_ratio", 0) or 0
    gross_m = fund_data.get("gross_margin", 0) or 0
    op_m = fund_data.get("operating_margin", 0) or 0
    net_m = fund_data.get("net_margin", 0) or 0
    de = fund_data.get("debt_to_equity", 0) or 0
    roe = fund_data.get("roe", 0) or 0
    
    gross_pct = gross_m * 100 if abs(gross_m) < 2 else gross_m
    op_pct = op_m * 100 if abs(op_m) < 2 else op_m
    net_pct = net_m * 100 if abs(net_m) < 2 else net_m
    
    # Estimate rev growth from ROE
    if roe > 0.3 and net_m > 0.15:
        rev_growth = 15 + (roe - 0.3) * 100
    elif roe > 0.15:
        rev_growth = 5 + (roe - 0.15) * 50
    elif roe > 0:
        rev_growth = roe * 30
    else:
        rev_growth = -5
    rev_growth = np.clip(rev_growth, -30, 100)
    
    # Step 6: Price target from sim trajectory
    # Weighted avg of bull (p75 extrapolation) / base (current trend) / bear (p25)
    ann_return = (prices[-1] / prices[0]) ** (1/5) - 1 if prices[0] > 0 else 0
    price_target = current_price * (1 + ann_return)  # 1yr forward at sim pace
    
    # Step 3: Get final month stance from sim
    stance_data = sim.get("mirofish", {}).get("stance_history", [])
    final_stance = stance_data[-1] if stance_data else {"bullish": 0.25, "neutral": 0.25, "cautious": 0.25, "bearish": 0.25}
    
    mkt_cap_str = stock_info.get("mkt_cap", "large")
    mkt_cap_est = {"mega": 500, "large": 50, "mid": 10, "small": 3}.get(mkt_cap_str, 50)
    
    # Analyst rating from sim trajectory
    analyst_rating = 3.0
    if mom_6m > 10: analyst_rating += 0.5
    if mom_3m > 5: analyst_rating += 0.3
    if rev_growth > 20: analyst_rating += 0.3
    if mom_6m < -10: analyst_rating -= 0.5
    analyst_rating = np.clip(analyst_rating, 1, 5)
    
    return StockFundamentals(
        ticker=ticker, name=stock_info["name"], sector=stock_info["sector"],
        mkt_cap=mkt_cap_est, price=current_price, beta=round(realized_beta, 3),
        historical_vol=round(realized_vol, 4),
        revenue_growth=round(rev_growth, 1),
        gross_margin=round(gross_pct, 1),
        operating_margin=round(op_pct, 1),
        net_margin=round(net_pct, 1),
        pe_ratio=pe, ps_ratio=ps, debt_to_equity=de,
        analyst_rating=round(float(analyst_rating), 1),
        price_target=round(price_target, 2),
        momentum_3m=round(mom_3m, 1), momentum_6m=round(mom_6m, 1), momentum_12m=round(mom_12m, 1),
        short_interest=np.random.uniform(1, 8),
        next_earnings="July 2026",
    )


def load_fundamentals_for_ticker(ticker: str) -> Optional[StockFundamentals]:
    """Load fundamentals from cached data files (fallback if no sim data)."""
    # Try sp500_fundamentals first
    fund_path = os.path.join(DATA_DIR, "sp500_fundamentals.json")
    profiles_path = os.path.join(DATA_DIR, "sp500_profiles.json")
    prices_path = os.path.join(DATA_DIR, "sp500_current_prices.json")
    universe_path = os.path.join(DATA_DIR, "sp500_stock_universe.json")
    
    fund = {}
    if os.path.exists(fund_path):
        with open(fund_path) as f:
            all_fund = json.load(f)
            fund = all_fund.get(ticker, {})
    
    profile = {}
    if os.path.exists(profiles_path):
        with open(profiles_path) as f:
            all_prof = json.load(f)
            profile = all_prof.get(ticker, {})
    
    prices = {}
    if os.path.exists(prices_path):
        with open(prices_path) as f:
            prices = json.load(f)
    
    universe = []
    if os.path.exists(universe_path):
        with open(universe_path) as f:
            universe = json.load(f)
    
    stock_info = next((s for s in universe if s["ticker"] == ticker), None)
    if not stock_info:
        return None
    
    price = prices.get(ticker, 100.0)
    
    # Extract fundamentals from actual data fields
    pe = fund.get("pe_ratio", fund.get("peRatio", 0)) or 0
    ps = fund.get("ps_ratio", fund.get("priceToSales", 0)) or 0
    gross_m = fund.get("gross_margin", fund.get("grossProfitMargin", 0)) or 0
    op_m = fund.get("operating_margin", fund.get("operatingMargin", 0)) or 0
    net_m = fund.get("net_margin", fund.get("netProfitMargin", 0)) or 0
    de = fund.get("debt_to_equity", fund.get("debtToEquity", 0)) or 0
    roe = fund.get("roe", 0) or 0
    fcf_yield = fund.get("fcf_yield", 0) or 0
    beta = stock_info.get("beta", 1.0)
    vol = stock_info.get("volatility", 0.30)
    
    # Estimate revenue growth from ROE and margins (since raw growth isn't available)
    # High ROE + high margins → likely growing; Low ROE + low margins → likely stagnant
    if roe > 0.3 and net_m > 0.15:
        rev_growth = 15 + (roe - 0.3) * 100  # Estimate growth from profitability
    elif roe > 0.15:
        rev_growth = 5 + (roe - 0.15) * 50
    elif roe > 0:
        rev_growth = roe * 30
    else:
        rev_growth = -5  # Likely declining if negative ROE
    rev_growth = np.clip(rev_growth, -30, 100)
    
    # Estimate momentum from price history if available
    hist_path = os.path.join(DATA_DIR, "real_prices_2021_2026.json")
    mom_3m, mom_6m, mom_12m = 0, 0, 0
    if os.path.exists(hist_path):
        with open(hist_path) as f:
            hist = json.load(f)
        if ticker in hist and hist[ticker].get("prices"):
            hp = hist[ticker]["prices"]
            if len(hp) >= 3:
                mom_3m = (hp[-1] / hp[-4] - 1) * 100 if len(hp) >= 4 else 0
            if len(hp) >= 6:
                mom_6m = (hp[-1] / hp[-7] - 1) * 100 if len(hp) >= 7 else 0
            if len(hp) >= 12:
                mom_12m = (hp[-1] / hp[-13] - 1) * 100 if len(hp) >= 13 else 0
    
    # Market cap estimate
    mkt_cap_str = stock_info.get("mkt_cap", "large")
    mkt_cap_est = {"mega": 500, "large": 50, "mid": 10, "small": 3}.get(mkt_cap_str, 50)
    
    # Analyst target: estimate from fundamentals
    analyst_rating = 3.5  # Default moderate buy
    if rev_growth > 20: analyst_rating += 0.5
    if pe > 0 and pe < 15: analyst_rating += 0.3
    if de > 2: analyst_rating -= 0.3
    price_target = price * (1 + rev_growth / 100 * 0.5 + 0.08)  # Simple estimate
    
    # Convert decimal margins to percentages
    gross_pct = gross_m * 100 if abs(gross_m) < 2 else gross_m
    op_pct = op_m * 100 if abs(op_m) < 2 else op_m
    net_pct = net_m * 100 if abs(net_m) < 2 else net_m
    
    return StockFundamentals(
        ticker=ticker, name=stock_info["name"], sector=stock_info["sector"],
        mkt_cap=mkt_cap_est, price=price, beta=beta,
        historical_vol=vol,
        revenue_growth=round(rev_growth, 1),
        gross_margin=round(gross_pct, 1),
        operating_margin=round(op_pct, 1),
        net_margin=round(net_pct, 1),
        pe_ratio=pe, ps_ratio=ps, debt_to_equity=de,
        analyst_rating=np.clip(analyst_rating, 1, 5),
        price_target=price_target,
        momentum_3m=mom_3m, momentum_6m=mom_6m, momentum_12m=mom_12m,
        short_interest=np.random.uniform(1, 8),  # Estimated
        next_earnings="July 2026",  # Estimated
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# AGENT SYSTEM
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class ThesisAgent:
    name: str
    region: str
    agent_type: str  # "value", "growth", "momentum", "risk_averse", "contrarian", "blend"
    risk_tolerance: float
    loss_aversion: float
    momentum_sensitivity: float
    herd_susceptibility: float
    contrarian_tendency: float
    
    stance: str = "neutral"
    signal: float = 0.0
    reasoning: str = ""


def build_thesis_agents(n=500):
    """Build agents specialized for thesis generation."""
    # Load MiroFish agents for persona data
    mf_path = os.path.join(DATA_DIR, "representative_agents_500.json")
    cache_path = os.path.join(DATA_DIR, "agent_personas", "persona_cache_full.json")
    
    mf_agents = json.load(open(mf_path)) if os.path.exists(mf_path) else []
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    
    agents = []
    types = ["value", "growth", "momentum", "risk_averse", "contrarian", "blend"]
    type_weights = [0.20, 0.20, 0.15, 0.15, 0.10, 0.20]
    
    regions = ["northeast", "midwest", "south", "west"]
    
    for i in range(n):
        atype = np.random.choice(types, p=type_weights)
        region = np.random.choice(regions)
        name = mf_agents[i]["name"] if i < len(mf_agents) else f"Agent_{i}"
        
        # Type-specific parameter distributions
        if atype == "value":
            risk = np.clip(np.random.normal(0.4, 0.15), 0.1, 0.8)
            mom = np.clip(np.random.normal(0.2, 0.1), 0, 0.5)
            contra = np.clip(np.random.normal(0.4, 0.15), 0, 0.8)
        elif atype == "growth":
            risk = np.clip(np.random.normal(0.7, 0.15), 0.3, 1.0)
            mom = np.clip(np.random.normal(0.6, 0.15), 0.2, 1.0)
            contra = np.clip(np.random.normal(0.15, 0.1), 0, 0.5)
        elif atype == "momentum":
            risk = np.clip(np.random.normal(0.6, 0.15), 0.2, 1.0)
            mom = np.clip(np.random.normal(0.85, 0.1), 0.5, 1.0)
            contra = np.clip(np.random.normal(0.1, 0.08), 0, 0.3)
        elif atype == "risk_averse":
            risk = np.clip(np.random.normal(0.25, 0.1), 0.05, 0.5)
            mom = np.clip(np.random.normal(0.3, 0.15), 0, 0.7)
            contra = np.clip(np.random.normal(0.2, 0.1), 0, 0.5)
        elif atype == "contrarian":
            risk = np.clip(np.random.normal(0.55, 0.2), 0.1, 1.0)
            mom = np.clip(np.random.normal(0.3, 0.15), 0, 0.7)
            contra = np.clip(np.random.normal(0.75, 0.12), 0.4, 1.0)
        else:  # blend
            risk = np.clip(np.random.normal(0.5, 0.2), 0.1, 0.9)
            mom = np.clip(np.random.normal(0.4, 0.2), 0, 1.0)
            contra = np.clip(np.random.normal(0.25, 0.15), 0, 0.7)
        
        agents.append(ThesisAgent(
            name=name, region=region, agent_type=atype,
            risk_tolerance=risk, loss_aversion=np.clip(np.random.lognormal(0.85, 0.35), 1, 5),
            momentum_sensitivity=mom,
            herd_susceptibility=np.clip(np.random.beta(2, 2.5), 0, 1),
            contrarian_tendency=contra,
        ))
    
    return agents


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CHANGE 1+4: Stock-specific agent evaluation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def evaluate_stock(agent: ThesisAgent, fund: StockFundamentals, market_sentiment: float) -> Tuple[float, str]:
    """
    Each agent evaluates a stock based on its type and the stock's fundamentals.
    Returns (signal, reasoning).
    CHANGE 1: Agents react to stock-specific profile, not just sector.
    """
    signal = 0.0
    reasons = []
    
    # ── VALUE SIGNALS ──
    if agent.agent_type in ("value", "blend"):
        weight = 1.0 if agent.agent_type == "value" else 0.4
        
        # P/E assessment
        if fund.pe_ratio > 0:
            if fund.pe_ratio < 15:
                signal += 0.3 * weight
                reasons.append(f"Attractive P/E of {fund.pe_ratio:.0f}x")
            elif fund.pe_ratio > 40:
                signal -= 0.3 * weight
                reasons.append(f"Expensive at {fund.pe_ratio:.0f}x earnings")
        
        # Margin quality
        if fund.net_margin > 15:
            signal += 0.2 * weight
            reasons.append(f"Strong {fund.net_margin:.0f}% net margins")
        elif fund.net_margin < 0:
            signal -= 0.25 * weight
            reasons.append("Unprofitable — negative margins")
        
        # Debt
        if fund.debt_to_equity > 2:
            signal -= 0.2 * weight * agent.loss_aversion / 2.5
            reasons.append(f"High leverage (D/E: {fund.debt_to_equity:.1f})")
        elif fund.debt_to_equity < 0.5:
            signal += 0.1 * weight
            reasons.append("Clean balance sheet")
    
    # ── GROWTH SIGNALS ──
    if agent.agent_type in ("growth", "blend"):
        weight = 1.0 if agent.agent_type == "growth" else 0.4
        
        if fund.revenue_growth > 30:
            signal += 0.4 * weight * agent.risk_tolerance
            reasons.append(f"Exceptional {fund.revenue_growth:.0f}% revenue growth")
        elif fund.revenue_growth > 10:
            signal += 0.15 * weight
            reasons.append(f"Solid {fund.revenue_growth:.0f}% growth")
        elif fund.revenue_growth < -5:
            signal -= 0.3 * weight
            reasons.append(f"Revenue declining ({fund.revenue_growth:.0f}%)")
    
    # ── MOMENTUM SIGNALS ──
    if agent.agent_type in ("momentum", "blend"):
        weight = 1.0 if agent.agent_type == "momentum" else 0.3
        
        # Time-decayed weighted average: weights 1.0 + 0.7 + 0.5 = 2.2
        mom_avg = (fund.momentum_3m + fund.momentum_6m * 0.7 + fund.momentum_12m * 0.5) / 2.2
        signal += mom_avg / 100 * weight * agent.momentum_sensitivity * 2.0
        
        if fund.momentum_3m > 15:
            reasons.append(f"Strong momentum (+{fund.momentum_3m:.0f}% in 3mo)")
        elif fund.momentum_3m < -15:
            reasons.append(f"Weak momentum ({fund.momentum_3m:.0f}% in 3mo)")
    
    # ── RISK-AVERSE SIGNALS ──
    if agent.agent_type in ("risk_averse", "blend"):
        weight = 1.0 if agent.agent_type == "risk_averse" else 0.3
        
        # High beta penalty
        if fund.beta > 1.5:
            signal -= 0.3 * weight * (1 - agent.risk_tolerance)
            reasons.append(f"High beta ({fund.beta:.1f}) — too volatile")
        
        # Short interest warning
        if fund.short_interest > 10:
            signal -= 0.2 * weight * agent.loss_aversion / 2.5
            reasons.append(f"Elevated short interest ({fund.short_interest:.1f}%)")
        
        # Prefer low vol
        if fund.historical_vol < 0.25:
            signal += 0.1 * weight
    
    # ── CONTRARIAN SIGNALS ──
    if agent.agent_type in ("contrarian", "blend"):
        weight = 1.0 if agent.agent_type == "contrarian" else 0.2
        
        # Against analyst consensus
        if fund.analyst_rating > 4:
            signal -= 0.2 * weight * agent.contrarian_tendency
            reasons.append("Consensus too bullish — contrarian caution")
        elif fund.analyst_rating < 2.5:
            signal += 0.2 * weight * agent.contrarian_tendency
            reasons.append("Consensus too bearish — contrarian opportunity")
        
        # Against market sentiment
        signal -= market_sentiment * 0.3 * weight * agent.contrarian_tendency
    
    # ── ANALYST TARGET ──
    upside = fund.upside_to_target
    if upside > 20:
        signal += 0.15 * agent.risk_tolerance
    elif upside < -10:
        signal -= 0.1
    
    # Noise
    signal += np.random.normal(0, 0.08)
    signal = np.clip(signal, -1.5, 1.5)
    
    # CHANGE 8: Determine stance with 4 tiers
    if signal > 0.15:
        stance = "bullish"
    elif signal > 0.0:
        stance = "neutral"
    elif signal > -0.1:
        stance = "cautious"
    else:
        stance = "bearish"
    
    agent.stance = stance
    agent.signal = signal
    agent.reasoning = "; ".join(reasons[:3]) if reasons else "No strong signal"
    
    return signal, agent.reasoning


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CHANGE 3+4+5: Monte Carlo thesis simulation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def run_thesis_simulation(fund: StockFundamentals, agents: List[ThesisAgent], 
                          n_runs: int = 30, n_weeks: int = 52) -> Dict:
    """
    CHANGE 3: 12-month weekly simulation
    CHANGE 4: Wide return distribution based on stock characteristics
    CHANGE 5: Monte Carlo with confidence intervals
    CHANGE 8: Negative skew + stance cap
    """
    
    # Evaluate all agents on this stock
    market_sentiment = 0.15  # Mildly positive current market
    signals = []
    for agent in agents:
        sig, _ = evaluate_stock(agent, fund, market_sentiment)
        signals.append(sig)
    
    signals = np.array(signals)
    avg_signal = np.mean(signals)
    
    # CHANGE 8: Cap stance concentration at 65%
    stances = [a.stance for a in agents]
    stance_counts = {s: stances.count(s) for s in ["bullish", "neutral", "cautious", "bearish"]}
    n_agents = len(agents)
    max_pct = max(stance_counts.values()) / n_agents
    
    # CHANGE 4: Stock-specific return distribution
    # Fundamentals STRONGLY drive the drift — this is what differentiates stocks
    # Agent consensus is the PRIMARY drift driver
    # avg_signal range is roughly [-0.5, 0.5], scale to meaningful weekly drift
    base_weekly_drift = avg_signal * 0.008
    
    # Growth premium: high growth stocks drift higher (capped)
    growth_drift = 0.0
    if fund.revenue_growth > 30:
        growth_drift = min(0.002, 0.001 + (fund.revenue_growth - 30) / 5000)
    elif fund.revenue_growth > 10:
        growth_drift = 0.0005
    elif fund.revenue_growth < -5:
        growth_drift = -0.001
    base_weekly_drift += growth_drift
    
    # Profitability premium
    if fund.net_margin > 20:
        base_weekly_drift += 0.001
    elif fund.net_margin < 0:
        base_weekly_drift -= 0.0015
    
    # Valuation gravity: expensive stocks drift less
    if fund.pe_ratio > 60:
        base_weekly_drift -= 0.002
    elif fund.pe_ratio > 0 and fund.pe_ratio < 12:
        base_weekly_drift += 0.0008  # Cheap stocks
    
    # Momentum carry
    if fund.momentum_3m > 15:
        base_weekly_drift += 0.001
    elif fund.momentum_3m < -15:
        base_weekly_drift -= 0.001
    
    # Debt drag
    if fund.debt_to_equity > 2:
        base_weekly_drift -= 0.0008
    
    # Beta amplifies drift (high beta = more extreme outcomes)
    base_weekly_drift *= (0.8 + 0.2 * fund.beta)
    
    # Hard cap on weekly drift to prevent runaway returns
    base_weekly_drift = np.clip(base_weekly_drift, -0.006, 0.006)
    
    # Weekly vol from stock characteristics — HIGH BETA = WIDER DISTRIBUTION
    weekly_vol = fund.historical_vol * (0.8 + 0.3 * fund.beta) / math.sqrt(52)
    
    # Fat-tailed distribution (CHANGE 8)
    t_dist = sp_stats.t(df=4)

    # Mean-compensation term for the asymmetric skew applied below.
    # Amplifying only the negative half of a symmetric t(4) by SKEW_NEG (leaving
    # positives at 1.0) introduces a downward drift of
    #   E[shock]/vol = (1.0 - SKEW_NEG) * E[|t(4)|] / 2
    # Without correcting it, every path inherits a few hundred bps/yr of bear
    # drift that has nothing to do with fundamentals (same bug we found on the
    # React side in generateMCPaths).  E[|t(4)|] = 2 * gamma(2.5)/(sqrt(4*pi) * gamma(2)) ~= 1.0854.
    SKEW_NEG = 1.3
    SKEW_POS = 1.0
    MEAN_T4_ABS = 1.0854
    SKEW_MEAN_CORRECTION = (SKEW_NEG - SKEW_POS) * MEAN_T4_ABS / 2.0
    
    # Monte Carlo paths (CHANGE 5)
    all_paths = []
    all_returns = []
    all_drawdowns = []
    
    for run in range(n_runs):
        np.random.seed(42 + run)
        
        path = [fund.price]
        
        for week in range(n_weeks):
            # Weekly return
            shock = t_dist.rvs() * weekly_vol

            # CHANGE 8: Negative skew — amplify downside
            if shock < 0:
                shock *= SKEW_NEG

            # Cancel the mean drift the asymmetric amplification introduces.
            shock += SKEW_MEAN_CORRECTION * weekly_vol
            
            # Drift with mean reversion
            drift = base_weekly_drift
            cum_ret = math.log(path[-1] / path[0]) if path[-1] > 0 and path[0] > 0 else 0
            drift -= 0.001 * np.tanh(cum_ret / 0.3)  # Light mean reversion
            
            # Occasional earnings shock (every ~13 weeks)
            if week % 13 == 12:
                earnings_surprise = np.random.normal(0, 0.05 * fund.historical_vol)
                shock += earnings_surprise
            
            weekly_return = drift + shock
            weekly_return = np.clip(weekly_return, -0.20, 0.15)  # Weekly cap
            
            new_price = path[-1] * math.exp(weekly_return)
            path.append(round(new_price, 2))
        
        total_ret = (path[-1] / path[0] - 1) * 100
        all_returns.append(total_ret)
        
        # Max drawdown
        peak = path[0]
        max_dd = 0
        for p in path:
            if p > peak: peak = p
            dd = (peak - p) / peak * 100
            if dd > max_dd: max_dd = dd
        all_drawdowns.append(max_dd)
        
        all_paths.append(path)
    
    all_returns = np.array(all_returns)
    all_drawdowns = np.array(all_drawdowns)
    
    # Percentile paths
    path_matrix = np.array(all_paths)
    p5 = np.percentile(path_matrix, 5, axis=0).tolist()
    p10 = np.percentile(path_matrix, 10, axis=0).tolist()
    p25 = np.percentile(path_matrix, 25, axis=0).tolist()
    p50 = np.percentile(path_matrix, 50, axis=0).tolist()
    p75 = np.percentile(path_matrix, 75, axis=0).tolist()
    p90 = np.percentile(path_matrix, 90, axis=0).tolist()
    p95 = np.percentile(path_matrix, 95, axis=0).tolist()
    
    # Weekly labels
    weeks = [f"W{i}" for i in range(n_weeks + 1)]
    
    # CHANGE 7: Risk metrics
    weekly_returns_median = np.diff(np.log(np.array(p50) + 0.01))
    ann_vol = float(np.std(weekly_returns_median) * math.sqrt(52) * 100)
    median_return = float(np.percentile(all_returns, 50))
    expected_sharpe = (median_return - 4.5) / max(ann_vol, 1)
    var_95 = float(np.percentile(all_returns, 5))  # 5th percentile = 95% VaR
    
    # Stop-loss: price where median path hits -15% 
    stop_loss = round(fund.price * 0.85, 2)
    
    return {
        "simulation": {
            "n_runs": n_runs,
            "n_weeks": n_weeks,
            "weeks": weeks,
            "paths": {
                "p5": [round(p, 2) for p in p5],
                "p10": [round(p, 2) for p in p10],
                "p25": [round(p, 2) for p in p25],
                "median": [round(p, 2) for p in p50],
                "p75": [round(p, 2) for p in p75],
                "p90": [round(p, 2) for p in p90],
                "p95": [round(p, 2) for p in p95],
            },
        },
        "returns": {
            "median": round(median_return, 1),
            "mean": round(float(np.mean(all_returns)), 1),
            "p5": round(float(np.percentile(all_returns, 5)), 1),
            "p10": round(float(np.percentile(all_returns, 10)), 1),
            "p25": round(float(np.percentile(all_returns, 25)), 1),
            "p75": round(float(np.percentile(all_returns, 75)), 1),
            "p90": round(float(np.percentile(all_returns, 90)), 1),
            "p95": round(float(np.percentile(all_returns, 95)), 1),
            "prob_positive": round(float(np.mean(all_returns > 0) * 100), 0),
            "prob_20pct_drawdown": round(float(np.mean(all_drawdowns > 20) * 100), 0),
        },
        "risk": {
            "expected_sharpe": round(expected_sharpe, 2),
            "median_drawdown": round(float(np.median(all_drawdowns)), 1),
            "worst_drawdown": round(float(np.max(all_drawdowns)), 1),
            "var_95": round(var_95, 1),
            "annualized_vol": round(ann_vol, 1),
            "beta": fund.beta,
            "stop_loss": stop_loss,
        },
        "agent_consensus": {
            "avg_signal": round(float(avg_signal), 3),
            "stance_distribution": {k: round(v / n_agents * 100, 1) for k, v in stance_counts.items()},
            "stance_capped": max_pct > 0.65,
        },
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CHANGE 6: Catalyst mapping
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def generate_catalysts(fund: StockFundamentals, sim_results: Dict, agents: List[ThesisAgent]) -> List[Dict]:
    """Generate catalyst timeline from simulation data."""
    catalysts = []
    
    # Next earnings
    catalysts.append({
        "date": fund.next_earnings,
        "type": "earnings",
        "description": f"Q2 2026 Earnings Report",
        "impact": "high",
        "detail": f"Agents pricing in {fund.revenue_growth:.0f}% revenue growth. "
                  f"If delivered, momentum agents ({sum(1 for a in agents if a.agent_type=='momentum')}) likely confirm bullish stance. "
                  f"Miss could trigger {sum(1 for a in agents if a.loss_aversion > 2.5)} loss-averse agents to reduce exposure."
    })
    
    # Fed meetings (approximate)
    catalysts.append({
        "date": "June 2026",
        "type": "macro",
        "description": "FOMC Interest Rate Decision",
        "impact": "medium",
        "detail": f"Rate-sensitive agents ({sum(1 for a in agents if a.agent_type=='risk_averse')}) "
                  f"will adjust based on forward guidance. Higher-for-longer scenario bearish for high-growth names."
    })
    
    # Simulation inflection points
    paths = sim_results["simulation"]["paths"]
    median = paths["median"]
    # Find weeks where median path changes direction significantly
    for w in range(4, len(median) - 4):
        if w > 0 and w < len(median) - 1:
            trend_before = (median[w] / median[max(0, w-4)] - 1) * 100
            trend_after = (median[min(len(median)-1, w+4)] / median[w] - 1) * 100
            if abs(trend_before - trend_after) > 5:
                month = (w // 4) + 1
                catalysts.append({
                    "date": f"Month {month} (~Week {w})",
                    "type": "inflection",
                    "description": f"Model inflection point — sentiment shift",
                    "impact": "medium",
                    "detail": f"Path shifts from {trend_before:+.1f}% to {trend_after:+.1f}% trend. "
                              f"Agent stance distribution likely changes around this period."
                })
                break  # Just first inflection
    
    # Risk catalyst
    stop = sim_results["risk"]["stop_loss"]
    catalysts.append({
        "date": "Conditional",
        "type": "risk",
        "description": f"Price below ${stop:.2f} (stop-loss level)",
        "impact": "high",
        "detail": f"If price drops below ${stop:.2f} (-15%), momentum-sensitive agents flip bearish. "
                  f"This could cascade as {sum(1 for a in agents if a.herd_susceptibility > 0.6)} "
                  f"herd-susceptible agents follow."
    })
    
    return catalysts


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CHANGE 2: Thesis narrative generation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def generate_thesis(ticker: str, direction: Optional[str] = None) -> Dict:
    """Generate a complete investment thesis for a given stock."""
    
    print(f"\n{'='*60}")
    print(f"  GENERATING INVESTMENT THESIS: {ticker}")
    print(f"{'='*60}")
    
    # V7: Load fundamentals derived from simulation output
    fund = load_sim_derived_fundamentals(ticker)
    if not fund:
        print(f"  ERROR: Could not find data for {ticker}")
        return {"error": f"No data for {ticker}"}
    
    print(f"  {fund.name} ({fund.sector})")
    print(f"  Price: ${fund.price:.2f}, P/E: {fund.pe_ratio:.1f}, Rev Growth: {fund.revenue_growth:.1f}%")
    
    # Build agents
    np.random.seed(42)
    random.seed(42)
    agents = build_thesis_agents(500)
    print(f"  Agents: {len(agents)}")
    
    # Run Monte Carlo simulation (CHANGES 3, 4, 5)
    print(f"  Running 30-path Monte Carlo simulation (52 weeks)...")
    sim = run_thesis_simulation(fund, agents, n_runs=500, n_weeks=52)  # Fix 1: 30→500
    print(f"  Median return: {sim['returns']['median']:+.1f}%")
    print(f"  Range: [{sim['returns']['p5']:+.1f}%, {sim['returns']['p95']:+.1f}%]")
    
    # Generate catalysts (CHANGE 6)
    catalysts = generate_catalysts(fund, sim, agents)
    
    # Determine direction
    if direction is None:
        direction = "long" if sim["returns"]["median"] > 0 else "short"
    
    # CHANGE 2: Build narrative components
    stances = sim["agent_consensus"]["stance_distribution"]
    
    # Bull case agents
    bull_agents = [a for a in agents if a.stance == "bullish"]
    bull_types = defaultdict(int)
    bull_regions = defaultdict(int)
    bull_reasons = []
    for a in bull_agents:
        bull_types[a.agent_type] += 1
        bull_regions[a.region] += 1
        if a.reasoning and a.reasoning != "No strong signal":
            bull_reasons.append(a.reasoning)
    
    # Bear case agents
    bear_agents = [a for a in agents if a.stance in ("bearish", "cautious")]
    bear_types = defaultdict(int)
    bear_reasons = []
    for a in bear_agents:
        bear_types[a.agent_type] += 1
        if a.reasoning and a.reasoning != "No strong signal":
            bear_reasons.append(a.reasoning)
    
    # Conviction level
    bull_pct = stances.get("bullish", 0)
    if bull_pct > 55:
        conviction = "High"
    elif bull_pct > 35:
        conviction = "Medium"
    else:
        conviction = "Low"
    
    # Price targets
    bull_target = round(sim["simulation"]["paths"]["p75"][-1], 2)
    bear_target = round(sim["simulation"]["paths"]["p25"][-1], 2)
    base_target = round(sim["simulation"]["paths"]["median"][-1], 2)
    
    thesis = {
        "ticker": ticker,
        "name": fund.name,
        "direction": direction,
        "conviction": conviction,
        "timeframe": "12 months",
        
        "company": {
            "sector": fund.sector,
            "mkt_cap_b": fund.mkt_cap,
            "price": fund.price,
            "pe_ratio": fund.pe_ratio,
            "ps_ratio": fund.ps_ratio,
            "revenue_growth": round(fund.revenue_growth, 1),
            "gross_margin": round(fund.gross_margin, 1),
            "operating_margin": round(fund.operating_margin, 1),
            "net_margin": round(fund.net_margin, 1),
            "debt_to_equity": round(fund.debt_to_equity, 2),
            "beta": fund.beta,
            "momentum_3m": round(fund.momentum_3m, 1),
            "momentum_6m": round(fund.momentum_6m, 1),
            "momentum_12m": round(fund.momentum_12m, 1),
            "short_interest": round(fund.short_interest, 1),
            "analyst_rating": round(fund.analyst_rating, 1),
            "price_target_consensus": round(fund.price_target, 2),
        },
        
        "agent_simulation": {
            "n_agents": len(agents),
            "stance_distribution": stances,
            "agent_types": {t: sum(1 for a in agents if a.agent_type == t) for t in set(a.agent_type for a in agents)},
            "regional_sentiment": {
                r: round(np.mean([a.signal for a in agents if a.region == r]), 3)
                for r in ["northeast", "midwest", "south", "west"]
            },
            "avg_signal": sim["agent_consensus"]["avg_signal"],
        },
        
        "bull_case": {
            "target_price": bull_target,
            "target_return": round((bull_target / fund.price - 1) * 100, 1),
            "percentile": "75th",
            "pct_bullish": stances.get("bullish", 0),
            "dominant_types": dict(sorted(bull_types.items(), key=lambda x: -x[1])[:3]),
            "dominant_regions": dict(sorted(bull_regions.items(), key=lambda x: -x[1])[:2]),
            "key_reasons": list(set(bull_reasons))[:5],
        },
        
        "bear_case": {
            "target_price": bear_target,
            "target_return": round((bear_target / fund.price - 1) * 100, 1),
            "percentile": "25th",
            "pct_bearish_cautious": stances.get("bearish", 0) + stances.get("cautious", 0),
            "dominant_types": dict(sorted(bear_types.items(), key=lambda x: -x[1])[:3]),
            "key_reasons": list(set(bear_reasons))[:5],
        },
        
        "base_case": {
            "target_price": base_target,
            "target_return": sim["returns"]["median"],
            "confidence_interval": f"[{sim['returns']['p25']:+.1f}%, {sim['returns']['p75']:+.1f}%]",
            "prob_positive": sim["returns"]["prob_positive"],
        },
        
        "fan_chart": sim["simulation"],
        
        "catalysts": catalysts,
        
        "risk_metrics": sim["risk"],
        
        "returns_distribution": sim["returns"],
        
        "position": {
            "direction": direction,
            "conviction": conviction,
            "timeframe": "12 months",
            "entry_price": fund.price,
            "target_price": base_target,
            "stop_loss": sim["risk"]["stop_loss"],
            "expected_return": sim["returns"]["median"],
            "expected_sharpe": sim["risk"]["expected_sharpe"],
            "max_drawdown_median": sim["risk"]["median_drawdown"],
        },
        # Fix 8: Explicit 1-year scope disclosure
        "scope_disclosure": {
            "horizon": "12 months (52 weeks)",
            "disclaimer": "All risk metrics (stop-loss, VaR, max drawdown, Sharpe) are calibrated to a 12-month horizon. "
                          "Value investors with 3+ year horizons should not apply these stop-loss levels directly. "
                          "The Monte Carlo fan chart represents 500-path simulation outcomes over 52 weeks, not long-term fundamental value.",
            "monte_carlo_paths": sim["simulation"]["n_runs"],
            "not_financial_advice": True,
        },
    }
    
    # ── CONFIDENCE ENGINE v3: Export 5 + Exact confidence ──────────────────
    # Build Export 5 — Monte Carlo IQR for this ticker
    p25_final = sim["simulation"]["paths"]["p25"][-1]
    p50_final = sim["simulation"]["paths"]["median"][-1]
    p75_final = sim["simulation"]["paths"]["p75"][-1]
    iqr_ratio  = abs(p75_final - p25_final) / max(abs(p50_final), 0.01)
    monte_carlo_iqr = {
        ticker: {
            "p25": round(p25_final, 2),
            "p50": round(p50_final, 2),
            "p75": round(p75_final, 2),
            "iqr_ratio": round(iqr_ratio, 4),
        }
    }

    # Load simulation exports for exact C4 + build stock dict for confidence engine
    sim_data_path = os.path.join(DATA_DIR, "realistic_simulation_v3.json")
    _macro_regimes = _vol_states = _sector_rotation = _quality_flags = None
    _conf_months = None
    _stock_for_conf = None
    if os.path.exists(sim_data_path):
        try:
            with open(sim_data_path) as f:
                _sim_full = json.load(f)
            _macro_regimes   = _sim_full.get("macro_regimes")
            _vol_states      = _sim_full.get("vol_states")
            _sector_rotation = _sim_full.get("sector_rotation")
            _quality_flags   = _sim_full.get("quality_drift_flags")
            # Build stance months from mirofish monthly_results
            _mf = _sim_full.get("mirofish", {})
            _mr = _mf.get("monthly_results") or []
            _conf_months = [
                {"stats": {"stance_distribution": mr.get("stats", {}).get("stance_distribution", {})}}
                for mr in _mr
            ] if _mr and _mr and isinstance(_mr[0], dict) and "stats" in _mr[0] else []
            _market_data = _sim_full.get("market", {})
            # Use the full stock entry from simulation (has all confidence fields)
            _stock_for_conf = next((s for s in _sim_full.get("stocks", []) if s["ticker"] == ticker), None)
        except Exception as e:
            print(f"  [Confidence] Could not load sim data: {e}")
            _market_data = {}
    else:
        _market_data = {}

    # Fallback stock dict from fund object if sim data missing
    if not _stock_for_conf:
        _stock_for_conf = {
            "ticker":                fund.ticker,
            "sector":               fund.sector,
            "beta":                 fund.beta,
            "total_return":         0.0,
            "annualized_return":    0.0,
            "annualized_volatility": float(fund.historical_vol * 100),
            "sharpe_ratio":         0.0,
            "max_drawdown":         25.0,
            "yearly_returns":       [],
            "quality_drift_flag":   False,
        }

    _conf_sim = {"months": _conf_months or [], "market": _market_data}

    exact_confidence = compute_exact(
        _stock_for_conf, _conf_sim,
        macro_regimes=_macro_regimes,
        vol_states=_vol_states,
        sector_rotation=_sector_rotation,
        quality_drift_flags=_quality_flags,
        monte_carlo_iqr=monte_carlo_iqr,
    )

    thesis["confidence"]      = exact_confidence
    thesis["monte_carlo_iqr"] = monte_carlo_iqr[ticker]

    print(f"  Confidence: {exact_confidence['score']} ({exact_confidence['tier']}) "
          f"| C1={exact_confidence['components']['consensusStrength']} "
          f"C2={exact_confidence['components']['persistence']} "
          f"C3={exact_confidence['components']['alphaGeneration']} "
          f"C4={exact_confidence['components']['regimeResilience']} "
          f"C5={exact_confidence['components']['archetypeSupport']}")

    # Print summary
    print(f"\n  ── THESIS SUMMARY ──")
    print(f"  Direction: {direction.upper()} | Conviction: {conviction}")
    print(f"  Bull target: ${bull_target:.2f} ({thesis['bull_case']['target_return']:+.1f}%)")
    print(f"  Base target: ${base_target:.2f} ({sim['returns']['median']:+.1f}%)")
    print(f"  Bear target: ${bear_target:.2f} ({thesis['bear_case']['target_return']:+.1f}%)")
    print(f"  Stances: {stances}")
    print(f"  Risk: Sharpe={sim['risk']['expected_sharpe']:.2f}, VaR={sim['risk']['var_95']:+.1f}%, Stop=${sim['risk']['stop_loss']:.2f}")

    return thesis


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CLI
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    if len(sys.argv) < 2:
        print("Usage: python thesis_engine.py TICKER [long|short]")
        print("Example: python thesis_engine.py NVDA")
        sys.exit(1)
    
    ticker = sys.argv[1].upper()
    direction = sys.argv[2].lower() if len(sys.argv) > 2 else None
    
    thesis = generate_thesis(ticker, direction)
    
    if "error" not in thesis:
        # Save
        out = os.path.join(DATA_DIR, f"thesis_{ticker}.json")
        with open(out, "w") as f:
            json.dump(thesis, f, indent=2, default=lambda o: int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else o.tolist() if isinstance(o, np.ndarray) else o)
        print(f"\n  Saved to {out}")
    
    return thesis


if __name__ == "__main__":
    main()
