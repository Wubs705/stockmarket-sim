"""
MiroFish Confidence Engine v4
==============================
Direction-agnostic. Math-corrected. Smooth decay. Dynamic normalization.

Key v4 changes vs v3:
  C1 — abs(sentiment), ceiling 1.50          (was directional, ceiling 1.2)
  C2 — direction-aware aligned months        (was always counting bullish months)
  C3 — fixed 11.5% CAGR annual hurdle        (was beta-implied return)
  C4 — smooth decay formula, 15 pts          (was 5-sub-model vote, 10 pts)
  C5 — dynamic true_max per risk class        (was flat 1.50, 25 pts → 20 pts)

Tier thresholds: 85 / 70 / 50 (raised from 75 / 60 / 45)

Two tiers:
  approximate — runs immediately after simulation (proxy for C4 unfavourable months)
  exact       — runs after thesis MC paths complete (uses actual macro_regimes)
"""

import math
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS  (unchanged from v3 unless noted)
# ─────────────────────────────────────────────────────────────────────────────

ARCHETYPE_DUAL_WEIGHTS = {
    'value/swing':          0.1011,
    'value/position':       0.0978,
    'blend/swing':          0.0830,
    'income/buy_and_hold':  0.0813,
    'blend/buy_and_hold':   0.0788,
    'growth/position':      0.0777,
    'growth/swing':         0.0755,
    'blend/position':       0.0618,
    'value/buy_and_hold':   0.0612,
    'income/position':      0.0475,
    'income/swing':         0.0432,
    'growth/buy_and_hold':  0.0322,
    'growth/active_day':    0.0297,
    'value/active_day':     0.0271,
    'value/passive':        0.0262,
    'income/passive':       0.0216,
    'blend/passive':        0.0178,
    'blend/active_day':     0.0153,
    'income/active_day':    0.0136,
    'growth/passive':       0.0076,
}  # sum = 1.0000

CONVICTION_TIERS = {
    'high':   ['value/position', 'value/buy_and_hold', 'income/buy_and_hold',
               'blend/buy_and_hold', 'growth/position'],
    'medium': ['value/swing', 'blend/swing', 'growth/swing', 'blend/position',
               'income/position', 'income/swing', 'growth/buy_and_hold', 'value/passive'],
    'low':    ['growth/active_day', 'value/active_day', 'blend/active_day',
               'income/active_day', 'growth/passive', 'blend/passive', 'income/passive'],
}

SECTOR_MULTIPLIERS = {
    'Technology':             1.15,
    'Communication Services': 1.12,
    'Industrials':            1.10,
    'Materials':              1.05,
    'Financials':             1.00,
    'Consumer Discretionary': 1.00,
    'Health Care':            0.98,
    'Real Estate':            0.95,
    'Energy':                 0.90,
    'Consumer Staples':       0.88,
    'Utilities':              0.75,
}

ARCHETYPE_DEMO_PROFILE = {
    'growth/buy_and_hold':  'aggressive_young',
    'growth/position':      'aggressive_young',
    'growth/swing':         'aggressive_young',
    'growth/active_day':    'aggressive_young',
    'growth/passive':       'aggressive_young',
    'value/swing':          'moderate_mid',
    'value/active_day':     'moderate_mid',
    'value/passive':        'moderate_mid',
    'blend/buy_and_hold':   'moderate_mid',
    'blend/position':       'moderate_mid',
    'blend/swing':          'moderate_mid',
    'blend/active_day':     'moderate_mid',
    'blend/passive':        'moderate_mid',
    'value/buy_and_hold':   'conservative_mid',
    'value/position':       'conservative_mid',
    'income/buy_and_hold':  'defensive_senior',
    'income/position':      'defensive_senior',
    'income/swing':         'defensive_senior',
    'income/active_day':    'defensive_senior',
    'income/passive':       'defensive_senior',
}

DEMOGRAPHIC_MULTIPLIERS = {
    'aggressive_young': {'aggressive': 1.15, 'moderate': 1.00, 'defensive': 0.80},
    'moderate_mid':     {'aggressive': 1.00, 'moderate': 1.10, 'defensive': 0.95},
    'conservative_mid': {'aggressive': 0.85, 'moderate': 1.00, 'defensive': 1.20},
    'defensive_senior': {'aggressive': 0.70, 'moderate': 0.95, 'defensive': 1.25},
}

# v4 constants
MARKET_CAGR_HURDLE = 11.5       # % per year — correct annualized market return
REGIME_DIFFICULTY  = 1.5        # controls steepness of C4 smooth decay
C1_CEILING         = 1.50       # normalisation ceiling for consensus magnitude

# v4 tier thresholds (raised vs v3)
TIER_THRESHOLDS = {
    'Very High': 85,
    'High':      70,
    'Medium':    50,
}


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _stance_scores(months_data):
    """60-element list of monthly net sentiment scores from stance_distribution."""
    scores = []
    for m in months_data:
        sd = m.get('stats', {}).get('stance_distribution', {})
        b  = sd.get('bullish',  0) or 0
        n  = sd.get('neutral',  0) or 0
        c  = sd.get('cautious', 0) or 0
        br = sd.get('bearish',  0) or 0
        total = b + n + c + br
        if total > 0:
            scores.append((b * 1.0 + n * 0.0 + c * -0.5 + br * -1.0) / total)
        else:
            scores.append(0.0)
    return scores


def _stock_risk_class(stock):
    beta    = stock.get('beta', 1.0) or 1.0
    ann_vol = stock.get('annualized_volatility', 25.0) or 25.0
    if beta > 1.3 and ann_vol > 30:
        return 'aggressive'
    if beta < 0.8 and ann_vol < 22:
        return 'defensive'
    return 'moderate'


def _tier(score):
    if score >= TIER_THRESHOLDS['Very High']: return 'Very High'
    if score >= TIER_THRESHOLDS['High']:      return 'High'
    if score >= TIER_THRESHOLDS['Medium']:    return 'Medium'
    return 'Low'


def _direction(stock):
    return 'LONG' if (stock.get('total_return', 0.0) or 0.0) >= 0 else 'SHORT'


# ─────────────────────────────────────────────────────────────────────────────
# COMPONENT 1 — Consensus Strength  (25 pts)
# v4: direction-agnostic — uses abs(adjusted_sentiment), ceiling 1.50
# ─────────────────────────────────────────────────────────────────────────────

def _c1(stock, stance_scores):
    """C1: magnitude of agent consensus, direction-agnostic."""
    mean_stance  = sum(stance_scores) / max(len(stance_scores), 1)
    beta         = clamp(stock.get('beta', 1.0) or 1.0, 0.1, 5.0)
    sector_mult  = SECTOR_MULTIPLIERS.get(stock.get('sector', ''), 1.00)

    adjusted     = mean_stance * beta * sector_mult
    magnitude    = abs(adjusted)
    ratio        = clamp(magnitude / C1_CEILING, 0.0, 1.0)
    score        = ratio * 25.0  # [0, 25]
    return score, mean_stance


def _c1_rationale(score_pct):
    """score_pct = C1/25 × 100 — 0-100 display value."""
    if score_pct >= 75: return "Strong agent consensus — the crowd agreed decisively on this prediction"
    if score_pct >= 50: return "Moderate agent consensus supported this call"
    if score_pct >= 25: return "Mixed agent signals with limited consensus magnitude"
    return "Agent pool produced near-zero net consensus on this stock"


# ─────────────────────────────────────────────────────────────────────────────
# COMPONENT 2 — Persistence  (20 pts)
# v4: direction-aware; bounded flip penalty prevents negatives
# ─────────────────────────────────────────────────────────────────────────────

def _c2(stock, stance_scores):
    """C2: directional persistence — aligned months × (1 − bounded flip penalty)."""
    direction = _direction(stock)
    n = max(len(stance_scores), 1)

    if direction == 'LONG':
        aligned = sum(1 for s in stance_scores if s > 0)
    else:
        aligned = sum(1 for s in stance_scores if s < 0)

    direction_rate = aligned / n

    flips = sum(
        1 for i in range(1, len(stance_scores))
        if (stance_scores[i] > 0) != (stance_scores[i-1] > 0)
    )
    flip_penalty = clamp(flips / 10.0, 0.0, 1.0)

    score = direction_rate * (1.0 - flip_penalty) * 20.0  # [0, 20]
    return score, direction, aligned, flips


def _c2_rationale(score_pct, direction):
    if score_pct >= 75: return f"agents held a steady {direction} stance across the simulation with minimal reversals"
    if score_pct >= 50: return f"consensus was broadly consistent for the {direction} call with some divergence"
    if score_pct >= 25: return f"frequent stance flips and misaligned months reduced {direction} persistence"
    return f"agent signals were rarely aligned with the {direction} prediction"


# ─────────────────────────────────────────────────────────────────────────────
# COMPONENT 3 — Alpha Generation  (20 pts)
# v4: fixed 11.5% CAGR annual hurdle, directional alpha
# ─────────────────────────────────────────────────────────────────────────────

def _c3(stock):
    """C3: count years where stock beats 11.5% CAGR hurdle (directionally)."""
    direction      = _direction(stock)
    yearly_returns = stock.get('yearly_returns', []) or []

    winning_years = 0
    for yr in yearly_returns:
        if direction == 'LONG':
            if yr - MARKET_CAGR_HURDLE > 0:
                winning_years += 1
        else:  # SHORT — profit when stock falls below the hurdle (yr < 11.5% means the SHORT beat the market)
            if MARKET_CAGR_HURDLE - yr > 0:
                winning_years += 1

    n = max(len(yearly_returns), 1)
    score = (winning_years / n) * 20.0  # [0, 20]
    return score, winning_years, n


def _c3_rationale(score_pct, direction):
    if score_pct >= 80: return f"the stock beat the 11.5% market hurdle in most simulated years ({direction})"
    if score_pct >= 60: return f"the stock outperformed the market hurdle in a majority of years"
    if score_pct >= 40: return f"the stock cleared the 11.5% annual hurdle in fewer than half of simulated years"
    return f"the prediction failed to generate alpha above the 11.5% CAGR benchmark"


# ─────────────────────────────────────────────────────────────────────────────
# COMPONENT 4 — Regime Resilience  (15 pts)
# v4: smooth decay formula, no hard cliffs; leading bonus for anticipating rotation
# ─────────────────────────────────────────────────────────────────────────────

def _c4_approximate(stock, market_data, sector_rotation=None, stance_scores=None):
    """
    C4 approximate: proxy for unfavourable months using market index declines > 2%.
    regime_difficulty scales with stock beta so high-beta stocks are penalized more.
    """
    beta         = clamp(stock.get('beta', 1.0) or 1.0, 0.3, 3.0)
    sector       = stock.get('sector', '')
    market_index = market_data.get('index', [100.0])

    # Proxy for unfavourable months: market monthly return < -2%
    index_declines = sum(
        1 for i in range(1, len(market_index))
        if market_index[i-1] > 0 and
           (market_index[i] - market_index[i-1]) / market_index[i-1] < -0.02
    )
    unfavourable_months = index_declines
    n_months = max(len(market_index) - 1, 1)

    # Beta-scaled regime difficulty (high-beta = more macro-sensitive)
    regime_diff = clamp(REGIME_DIFFICULTY * (0.7 + 0.3 * beta), 0.5, 3.0)

    resilience_ratio = clamp(
        1.0 - ((unfavourable_months / n_months) * regime_diff),
        0.20, 1.0
    )

    # Leading bonus: did market stance turn positive before sector rotation recovered?
    leading_bonus = 1.0
    if stance_scores and sector_rotation:
        sector_signals = sector_rotation.get(sector, [])
        leading_months = sum(
            1 for t in range(1, min(len(stance_scores), len(sector_signals)))
            if stance_scores[t] > 0.05 and sector_signals[t] < 0.0
        )
        if leading_months >= 5:
            leading_bonus = 1.15

    c4_raw = resilience_ratio * leading_bonus
    score  = clamp(c4_raw, 0.0, 1.0) * 15.0  # [0, 15]
    return score, unfavourable_months, resilience_ratio


def _c4_exact(stock, market_data, macro_regimes=None, sector_rotation=None, stance_scores=None):
    """
    C4 exact: uses true macro_regimes export.
    unfavourable_months = months in 'correction' or 'bottom' regime states.
    """
    beta   = clamp(stock.get('beta', 1.0) or 1.0, 0.3, 3.0)
    sector = stock.get('sector', '')

    if macro_regimes:
        unfavourable_months = sum(
            1 for mr in macro_regimes
            if mr.get('regime', '') in ('correction', 'bottom')
        )
        n_months = max(len(macro_regimes), 1)
    else:
        # Fallback to index proxy
        return _c4_approximate(stock, market_data, sector_rotation, stance_scores)

    regime_diff = clamp(REGIME_DIFFICULTY * (0.7 + 0.3 * beta), 0.5, 3.0)

    resilience_ratio = clamp(
        1.0 - ((unfavourable_months / n_months) * regime_diff),
        0.20, 1.0
    )

    # Leading bonus: sector rotation anticipation
    leading_bonus = 1.0
    sector_signals = (sector_rotation or {}).get(sector, [])
    if stance_scores and sector_signals:
        leading_months = sum(
            1 for t in range(1, min(len(stance_scores), len(sector_signals)))
            if stance_scores[t] > 0.05 and sector_signals[t] < 0.0
        )
        if leading_months >= 5:
            leading_bonus = 1.15

    c4_raw = resilience_ratio * leading_bonus
    score  = clamp(c4_raw, 0.0, 1.0) * 15.0  # [0, 15]
    return score, unfavourable_months, resilience_ratio


def _c4_rationale(score_pct, n_unfav):
    if score_pct >= 80: return f"strong macro resilience — prediction held through {n_unfav} unfavourable regime months"
    if score_pct >= 55: return f"prediction showed moderate resilience during difficult macro periods"
    if score_pct >= 30: return f"macro headwinds ({n_unfav} unfavourable months) weighed on prediction reliability"
    return f"the macro environment was consistently hostile, undermining signal credibility"


# ─────────────────────────────────────────────────────────────────────────────
# COMPONENT 5 — Archetype Support  (20 pts)
# v4: direction-aware flag rules + dynamic true_max per risk class
# ─────────────────────────────────────────────────────────────────────────────

def _bullish_flag_long(archetype, stock):
    """Return True if archetype would go LONG on this stock (standard bullish rules)."""
    beta    = stock.get('beta', 1.0) or 1.0
    tr      = stock.get('total_return', 0.0) or 0.0
    sharpe  = stock.get('sharpe_ratio', 0.0) or 0.0
    vol     = stock.get('annualized_volatility', 25.0) or 25.0
    dd      = abs(stock.get('max_drawdown', 0.0) or 0.0)
    sector  = stock.get('sector', '')

    value_sectors  = {'Financials', 'Consumer Staples', 'Industrials', 'Health Care', 'Utilities'}
    growth_sectors = {'Technology', 'Communication Services', 'Consumer Discretionary', 'Health Care'}
    growth_sec2    = {'Technology', 'Communication Services', 'Consumer Discretionary'}
    tech_com       = {'Technology', 'Communication Services'}

    rules = {
        'value/buy_and_hold':  sharpe > 0.6 and beta < 1.2 and sector in value_sectors,
        'value/position':      sharpe > 0.4 and beta < 1.3 and tr > 30,
        'value/swing':         sharpe > 0.3 and tr > 20 and dd < 45,
        'value/active_day':    tr > 50 and vol < 40,
        'value/passive':       tr > 0 and beta > 0.7,
        'growth/buy_and_hold': tr > 100 and sector in growth_sectors,
        'growth/position':     tr > 80 and beta > 1.0 and sector in growth_sec2,
        'growth/swing':        tr > 60 and beta > 0.9,
        'growth/active_day':   tr > 80 and beta > 1.1,
        'growth/passive':      tr > 0 and sector in tech_com,
        'blend/buy_and_hold':  sharpe > 0.5 and tr > 40,
        'blend/position':      sharpe > 0.3 and tr > 30 and dd < 50,
        'blend/swing':         sharpe > 0.2 and tr > 15,
        'blend/active_day':    tr > 40 and vol < 45,
        'blend/passive':       tr > 0,
        'income/buy_and_hold': vol < 22 and dd < 25 and sharpe > 0.4,
        'income/position':     vol < 28 and dd < 35 and tr > 20,
        'income/swing':        vol < 32 and tr > 10,
        'income/active_day':   tr > 30 and vol < 38,
        'income/passive':      tr > 0 and vol < 30,
    }
    return bool(rules.get(archetype, False))


def _bullish_flag_short(archetype, stock):
    """
    Return True if archetype would support a SHORT prediction on this stock.
    Criteria: would this archetype correctly flag the stock as a bad / declining asset?
    """
    tr     = stock.get('total_return', 0.0) or 0.0
    sharpe = stock.get('sharpe_ratio', 0.0) or 0.0
    vol    = stock.get('annualized_volatility', 25.0) or 25.0
    dd     = abs(stock.get('max_drawdown', 0.0) or 0.0)
    beta   = stock.get('beta', 1.0) or 1.0

    rules = {
        # Value — conservative and quick to identify deteriorating fundamentals
        'value/buy_and_hold':  tr < -15 and dd > 30 and sharpe < -0.1,
        'value/position':      tr < -20 and sharpe < -0.2,
        'value/swing':         tr < -20 and dd > 25,
        'value/active_day':    tr < -30 and vol > 25,
        'value/passive':       tr < 0,

        # Growth — reluctant to short, only flag extreme declines
        'growth/buy_and_hold': tr < -45,
        'growth/position':     tr < -35 and beta > 1.0,
        'growth/swing':        tr < -30,
        'growth/active_day':   tr < -25 and vol > 30,
        'growth/passive':      tr < 0,

        # Blend — moderate short criteria
        'blend/buy_and_hold':  tr < -20 and dd > 30,
        'blend/position':      tr < -20 and sharpe < -0.2,
        'blend/swing':         tr < -20,
        'blend/active_day':    tr < -25,
        'blend/passive':       tr < 0,

        # Income — most sensitive to downside; flag at lower thresholds
        'income/buy_and_hold': tr < -10 and dd > 20,
        'income/position':     tr < -15 and dd > 25,
        'income/swing':        tr < -15,
        'income/active_day':   tr < -20,
        'income/passive':      tr < 0,
    }
    return bool(rules.get(archetype, False))


def _c5(stock):
    """
    C5 v4: dynamic true_max per risk class, direction-aware flag rules.
    """
    direction  = _direction(stock)
    risk_class = _stock_risk_class(stock)

    raw_score = 0.0
    true_max  = 0.0

    # Compute the demographic multiplier for this specific risk class for each archetype
    for archetype, base_weight in ARCHETYPE_DUAL_WEIGHTS.items():
        demo_profile  = ARCHETYPE_DEMO_PROFILE.get(archetype, 'moderate_mid')
        demo_mult     = DEMOGRAPHIC_MULTIPLIERS.get(demo_profile, {}).get(risk_class, 1.00)

        # True max = sum of all possible scores if every archetype fired
        true_max += base_weight * demo_mult

        # Flag check — direction-aware
        if direction == 'LONG':
            flag = _bullish_flag_long(archetype, stock)
        else:
            flag = _bullish_flag_short(archetype, stock)

        if flag:
            raw_score += base_weight * demo_mult

    # Dynamic normalization against true possible max for this risk class
    true_max   = max(true_max, 0.001)
    ratio      = clamp(raw_score / true_max, 0.0, 1.0)
    score      = ratio * 20.0  # [0, 20]

    # Collect tier-3 bullish archetypes for rationale
    high_conv_bullish = []
    for arch in CONVICTION_TIERS['high']:
        flag = _bullish_flag_long(arch, stock) if direction == 'LONG' else _bullish_flag_short(arch, stock)
        if flag:
            high_conv_bullish.append(arch)

    return score, ratio, high_conv_bullish, direction


def _c5_rationale(score_pct, high_conv_bullish, direction, n_bullish):
    if score_pct >= 80 and high_conv_bullish:
        labels = ', '.join(high_conv_bullish[:3])
        return f"high-conviction archetypes ({labels}) aligned on the {direction} call"
    if score_pct >= 55:
        return f"{n_bullish} of 20 archetypes supported the {direction} prediction"
    if score_pct >= 30:
        return f"only momentum-focused archetypes backed this {direction} call"
    return f"few archetypes structurally supported this prediction"


# ─────────────────────────────────────────────────────────────────────────────
# RATIONALE ASSEMBLY
# ─────────────────────────────────────────────────────────────────────────────

def _assemble_rationale(c1_pct, c2_pct, c3_pct, c4_pct, c5_pct,
                        direction, n_unfav, n_aligned, high_conv, n_bullish, flips):
    parts = [
        _c1_rationale(c1_pct),
        _c2_rationale(c2_pct, direction),
        _c3_rationale(c3_pct, direction),
    ]
    # C4 only appended when macro conditions were notably good or bad
    if c4_pct < 40 or c4_pct > 75:
        parts.append(_c4_rationale(c4_pct, n_unfav))
    parts.append(_c5_rationale(c5_pct, high_conv, direction, n_bullish))
    return '; '.join(parts) + '.'


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def _build_result(c1, c2, c3, c4, c4_meta, c5, c5_meta, stance_scores, direction, approximate):
    """Build the standardised confidence result dict."""
    total = round(c1 + c2 + c3 + c4 + c5)
    total = max(0, min(100, total))

    # Normalised 0-100 display values for each component
    c1_pct = round(c1 / 25.0 * 100)
    c2_pct = round(c2 / 20.0 * 100)
    c3_pct = round(c3 / 20.0 * 100)
    c4_pct = round(c4 / 15.0 * 100)
    c5_pct = round(c5 / 20.0 * 100)

    n_unfav     = c4_meta[0]
    high_conv   = c5_meta[0]
    n_bullish   = c5_meta[1]

    # Count flips from stance_scores for rationale
    flips = sum(
        1 for i in range(1, len(stance_scores))
        if (stance_scores[i] > 0) != (stance_scores[i-1] > 0)
    ) if stance_scores else 0

    n_aligned = 0
    if stance_scores:
        if direction == 'LONG':
            n_aligned = sum(1 for s in stance_scores if s > 0)
        else:
            n_aligned = sum(1 for s in stance_scores if s < 0)

    rationale = _assemble_rationale(
        c1_pct, c2_pct, c3_pct, c4_pct, c5_pct,
        direction, n_unfav, n_aligned, high_conv, n_bullish, flips
    )

    return {
        'score':       total,
        'tier':        _tier(total),
        'approximate': approximate,
        'direction':   direction,
        'components': {
            'consensusStrength':  c1_pct,
            'persistence':        c2_pct,
            'alphaGeneration':    c3_pct,
            'regimeResilience':   c4_pct,
            'archetypeSupport':   c5_pct,
        },
        'rationale': rationale,
    }


def compute_approximate(stock: dict, sim_data: dict) -> dict:
    """
    Stage 2 (approximate): runs immediately after simulation.
    Uses market index proxy for C4 unfavourable months.
    """
    months_data  = sim_data.get('months', [])
    market_data  = sim_data.get('market', {})
    sector_rot   = sim_data.get('sector_rotation')  # may be None in approximate mode

    stance_scores = _stance_scores(months_data)
    direction     = _direction(stock)

    c1, mean_stance          = _c1(stock, stance_scores)
    c2, direction, n_aligned, flips = _c2(stock, stance_scores)
    c3, win_yrs, n_yrs       = _c3(stock)
    c4_tuple                  = _c4_approximate(stock, market_data, sector_rot, stance_scores)
    c4, n_unfav, resil        = c4_tuple
    c5, ratio, high_conv, dir = _c5(stock)

    n_bullish = sum(
        1 for a in ARCHETYPE_DUAL_WEIGHTS
        if (_bullish_flag_long(a, stock) if direction == 'LONG' else _bullish_flag_short(a, stock))
    )

    return _build_result(
        c1, c2, c3, c4, (n_unfav,), c5, (high_conv, n_bullish),
        stance_scores, direction, approximate=True
    )


def compute_exact(
    stock: dict,
    sim_data: dict,
    macro_regimes: Optional[list] = None,
    vol_states: Optional[list] = None,
    sector_rotation: Optional[dict] = None,
    quality_drift_flags: Optional[dict] = None,
    monte_carlo_iqr: Optional[dict] = None,
) -> dict:
    """
    Stage 4 (exact): runs after thesis MC paths fire.
    Uses true macro_regimes for C4.
    """
    months_data  = sim_data.get('months', [])
    market_data  = sim_data.get('market', {})

    stance_scores = _stance_scores(months_data)
    direction     = _direction(stock)

    c1, mean_stance          = _c1(stock, stance_scores)
    c2, direction, n_aligned, flips = _c2(stock, stance_scores)
    c3, win_yrs, n_yrs       = _c3(stock)

    c4_tuple = _c4_exact(stock, market_data, macro_regimes, sector_rotation, stance_scores)
    c4, n_unfav, resil = c4_tuple

    c5, ratio, high_conv, dir = _c5(stock)

    n_bullish = sum(
        1 for a in ARCHETYPE_DUAL_WEIGHTS
        if (_bullish_flag_long(a, stock) if direction == 'LONG' else _bullish_flag_short(a, stock))
    )

    return _build_result(
        c1, c2, c3, c4, (n_unfav,), c5, (high_conv, n_bullish),
        stance_scores, direction, approximate=False
    )


def compute_all_approximate(sim_data: dict) -> dict:
    """
    Compute approximate confidence for all stocks in one pass.
    Returns dict: ticker -> confidence_result
    """
    results = {}
    # Pass sector_rotation through so approximate C4 can use it
    for stock in sim_data.get('stocks', []):
        ticker = stock.get('ticker', '')
        if ticker:
            results[ticker] = compute_approximate(stock, sim_data)
    return results
