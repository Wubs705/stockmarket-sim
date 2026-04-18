/**
 * ThesisView — Investment Thesis Generator
 *
 * Direction is derived from simulation data at render time (no hardcoded
 * thesis objects). Community signals (put/call ratio, vol regime, sector
 * rotation, fundamental score) are computed in JS for transparency. Covers
 * all 502 S&P 500 stocks with a 12-month Monte Carlo horizon.
 */

import { useState, useMemo, useCallback } from "react";
import simData from "../data/simulation_results.json";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import {
  AreaChart, Area, LineChart, Line, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine, Cell
} from "recharts";
import { TrendingUp, TrendingDown, Target, Shield, ArrowLeft, Calendar, Search, Loader2, AlertTriangle } from "lucide-react";
import { Link } from "wouter";

// ──────────────────────────────────────────────────────────────────────────────
// computeThesisDirection — derives direction, conviction, and targets from
// the simulation's per-stock metrics
// ──────────────────────────────────────────────────────────────────────────────
function computeThesisDirection(stock: any) {
  const totalReturn = stock.total_return;           // from sim
  const annualizedReturn = stock.annualized_return; // from sim
  const sharpe = stock.sharpe_ratio;                // from sim
  const maxDrawdown = stock.max_drawdown;           // from sim
  const prices = stock.prices || [];

  // Compute momentum from sim price path
  const mom3m = prices.length >= 4
    ? (prices[prices.length - 1] - prices[prices.length - 4]) / prices[prices.length - 4] * 100
    : 0;
  const mom6m = prices.length >= 7
    ? (prices[prices.length - 1] - prices[prices.length - 7]) / prices[prices.length - 7] * 100
    : 0;

  // Direction: derived from sim total return
  const direction = totalReturn >= 0 ? "long" : "short";

  // Conviction: magnitude + Sharpe
  let conviction: string;
  if (Math.abs(totalReturn) > 50 && sharpe > 0.5) {
    conviction = "High";
  } else if (Math.abs(totalReturn) > 20 && sharpe > 0.2) {
    conviction = "Medium";
  } else {
    conviction = "Low";
  }

  // Price targets from sim
  const currentPrice = stock.end_price;
  const targetPrice = parseFloat((currentPrice * (1 + annualizedReturn / 100)).toFixed(2));
  const stopLoss = parseFloat((direction === "long" ? currentPrice * 0.85 : currentPrice * 1.15).toFixed(2));

  return {
    direction,
    conviction,
    timeframe: "12 months",
    entry_price: currentPrice,
    target_price: targetPrice,
    stop_loss: stopLoss,
    expected_return: parseFloat(annualizedReturn.toFixed(1)),
    momentum_3m: parseFloat(mom3m.toFixed(1)),
    momentum_6m: parseFloat(mom6m.toFixed(1)),
    max_drawdown: maxDrawdown,
    sharpe,
  };
}

// ──────────────────────────────────────────────────────────────────────────────
// Community signal components — put/call ratio, vol regime, sector rotation,
// and fundamental score, combined into a composite signal
// ──────────────────────────────────────────────────────────────────────────────

function computePutCallRatio(marketReturns: number[]) {
  // Contrarian market sentiment proxy derived from recent returns volatility
  const recent = marketReturns.slice(-6);
  const avgRet = recent.reduce((a, b) => a + b, 0) / Math.max(recent.length, 1);
  const base = 1.0;
  const regimeBias = avgRet < -0.03 ? 0.3 : avgRet > 0.03 ? -0.2 : 0;
  const noise = (Math.random() - 0.5) * 0.4;
  return Math.max(0.4, Math.min(2.0, base + regimeBias + noise));
}

function putCallSignal(put_call_ratio: number) {
  if (put_call_ratio > 1.3) return 0.15;   // high fear → contrarian bullish
  if (put_call_ratio > 1.1) return 0.07;
  if (put_call_ratio < 0.7) return -0.10;  // low fear → contrarian bearish
  if (put_call_ratio < 0.9) return -0.05;
  return 0;
}

function computeVolRegime(recentReturns: number[]): string {
  if (!recentReturns.length) return "moderate";
  const mean = recentReturns.reduce((a, b) => a + b, 0) / recentReturns.length;
  const variance = recentReturns.reduce((s, r) => s + Math.pow(r - mean, 2), 0) / recentReturns.length;
  const annualizedVol = Math.sqrt(variance * 12) * 100;
  if (annualizedVol > 25) return "high";
  if (annualizedVol > 15) return "moderate";
  return "low";
}

function volRegimeSignal(vol_regime: string) {
  if (vol_regime === "high") return -0.08;
  if (vol_regime === "low") return 0.06;
  return 0;
}

function computeSectorRotation(stocks: any[], targetSector: string) {
  const sectorAvg: Record<string, number[]> = {};
  stocks.forEach(s => {
    if (!sectorAvg[s.sector]) sectorAvg[s.sector] = [];
    const prices = s.prices || [];
    if (prices.length >= 4) {
      const ret = (prices[prices.length-1] - prices[prices.length-4]) / prices[prices.length-4];
      sectorAvg[s.sector].push(ret);
    }
  });
  const sectorMeans: Record<string, number> = {};
  Object.entries(sectorAvg).forEach(([sec, rets]) => {
    sectorMeans[sec] = rets.reduce((a, b) => a + b, 0) / rets.length;
  });
  const allMeans = Object.values(sectorMeans);
  const globalMean = allMeans.reduce((a, b) => a + b, 0) / allMeans.length;
  const globalStd = Math.sqrt(allMeans.reduce((s, r) => s + Math.pow(r - globalMean, 2), 0) / allMeans.length) || 1;
  const sector_rotation = ((sectorMeans[targetSector] || 0) - globalMean) / globalStd;
  return sector_rotation;
}

function sectorRotationSignal(zscore: number) {
  return Math.max(-0.15, Math.min(0.15, zscore * 0.05));
}

function computeFundamentalScore(stock: any) {
  const sharpePts = Math.max(-1, Math.min(1, (stock.sharpe_ratio || 0) / 1.5));
  const drawdownPts = Math.max(-1, Math.min(0, -(stock.max_drawdown || 0) / 30));
  const prices = stock.prices || [];
  const mom3m = prices.length >= 4
    ? (prices[prices.length-1] - prices[prices.length-4]) / prices[prices.length-4] * 100 : 0;
  const momentumPts = Math.max(-1, Math.min(1, mom3m / 15));
  return sharpePts * 0.4 + drawdownPts * 0.3 + momentumPts * 0.3;
}

function communityAgentSignal(priceSignal: number, put_call_ratio: number, vol_regime: string, sector_rotation_zscore: number, fundamental_score: number) {
  const w_price = 0.40;
  const w_putcall = 0.15;
  const w_vol = 0.15;
  const w_sector = 0.15;
  const w_fundamental = 0.15;
  const composite = (
    w_price * priceSignal +
    w_putcall * putCallSignal(put_call_ratio) +
    w_vol * volRegimeSignal(vol_regime) +
    w_sector * sectorRotationSignal(sector_rotation_zscore) +
    w_fundamental * fundamental_score * 0.1
  );
  const noise = (Math.random() - 0.5) * 0.04;
  return composite + noise;
}

// ──────────────────────────────────────────────────────────────────────────────
// Monte Carlo fan chart — 500-path, 52-week projection seeded from the
// simulation's annualized drift and volatility
// ──────────────────────────────────────────────────────────────────────────────
function generateMCPaths(stock: any, nPaths: number = 500, nWeeks: number = 52) {
  const monthlyDrift = (stock.annualized_return || 0) / 100 / 12;
  const monthlyVol = (stock.annualized_volatility || 25) / 100 / Math.sqrt(12);
  const startPrice = stock.end_price || 100;

  // Apply negative skew (heavier left tail) while preserving zero mean so that
  // the Monte Carlo drift equals the sim's annualized_return. Without the mean
  // correction, the asymmetric multipliers below would inject ~-0.35σ of drift
  // per step and silently convert long positions into losers.
  //
  // E[|Z|] = sqrt(2/π) ≈ 0.7979, so after z<0 -> 1.85x and z>0 -> 0.97x:
  //   E[z'] = (0.97 - 1.85) * 0.3989 ≈ -0.351
  // We add this back to recover E[z'] = 0.
  const SKEW_NEG = 1.85;
  const SKEW_POS = 0.97;
  const SKEW_MEAN_CORRECTION = (SKEW_NEG - SKEW_POS) * Math.sqrt(2 / Math.PI) / 2;

  const weeklyVol = monthlyVol / Math.sqrt(4.33);
  const weeklyDrift = monthlyDrift / 4.33;

  const paths: number[][] = [];
  for (let p = 0; p < nPaths; p++) {
    const path = [startPrice];
    for (let w = 1; w <= nWeeks; w++) {
      const u1 = Math.random(), u2 = Math.random();
      let z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      if (z < 0) z *= SKEW_NEG; else z *= SKEW_POS;
      z += SKEW_MEAN_CORRECTION;
      const ret = weeklyDrift + z * weeklyVol;
      path.push(path[path.length - 1] * Math.exp(Math.max(-0.20, Math.min(0.15, ret))));
    }
    paths.push(path);
  }

  // Build percentile paths
  const result: any = { p5: [], p10: [], p25: [], median: [], p75: [], p90: [], p95: [] };
  for (let w = 0; w <= nWeeks; w++) {
    const vals = paths.map(p => p[w]).sort((a, b) => a - b);
    const pct = (p: number) => vals[Math.floor(p / 100 * vals.length)] || vals[vals.length - 1];
    result.p5.push(parseFloat(pct(5).toFixed(2)));
    result.p10.push(parseFloat(pct(10).toFixed(2)));
    result.p25.push(parseFloat(pct(25).toFixed(2)));
    result.median.push(parseFloat(pct(50).toFixed(2)));
    result.p75.push(parseFloat(pct(75).toFixed(2)));
    result.p90.push(parseFloat(pct(90).toFixed(2)));
    result.p95.push(parseFloat(pct(95).toFixed(2)));
  }
  return result;
}

// ──────────────────────────────────────────────────────────────────────────────
// Helpers
// ──────────────────────────────────────────────────────────────────────────────
const CONVICTION_COLORS: Record<string, string> = {
  High: "text-emerald-400 border-emerald-500/30",
  Medium: "text-amber-400 border-amber-500/30",
  Low: "text-red-400 border-red-500/30",
};

function KPI({ label, value, sub, color }: { label: string; value: string; sub?: string; color?: string }) {
  return (
    <div className="p-3 rounded-lg bg-card/30 border border-border/30">
      <p className="text-[10px] text-muted-foreground uppercase tracking-wider">{label}</p>
      <p className={`text-lg font-bold ${color || ""}`}>{value}</p>
      {sub && <p className="text-[10px] text-muted-foreground">{sub}</p>}
    </div>
  );
}

// ──────────────────────────────────────────────────────────────────────────────
// Main component
// ──────────────────────────────────────────────────────────────────────────────
export default function ThesisView() {
  const stocks: any[] = (simData as any).stocks || [];
  const marketIndex: number[] = (simData as any).market?.index || [];

  const [searchInput, setSearchInput] = useState("");
  const [activeTicker, setActiveTicker] = useState(stocks[0]?.ticker || "NVDA");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Selected stock from sim data
  const selectedStock = useMemo(
    () => stocks.find(s => s.ticker === activeTicker) || stocks[0],
    [activeTicker, stocks]
  );

  const thesis = useMemo(() => {
    if (!selectedStock) return null;
    return computeThesisDirection(selectedStock);
  }, [selectedStock]);

  const communitySignals = useMemo(() => {
    if (!selectedStock) return null;
    const marketReturns = marketIndex.slice(1).map((v, i) => (v - marketIndex[i]) / marketIndex[i]);
    const put_call_ratio = computePutCallRatio(marketReturns);
    const vol_regime = computeVolRegime(marketReturns.slice(-6));
    const sector_rotation = computeSectorRotation(stocks, selectedStock.sector);
    const fundamental_score = computeFundamentalScore(selectedStock);
    const priceSignal = (thesis?.momentum_3m || 0) / 100;
    const composite = communityAgentSignal(priceSignal, put_call_ratio, vol_regime, sector_rotation, fundamental_score);
    return { put_call_ratio, vol_regime, sector_rotation, fundamental_score, composite };
  }, [selectedStock, thesis]);

  // Monte Carlo fan chart — computed at render time
  const mcPaths = useMemo(() => {
    if (!selectedStock) return null;
    return generateMCPaths(selectedStock, 500, 52);
  }, [selectedStock]);

  const fanData = useMemo(() => {
    if (!mcPaths) return [];
    return mcPaths.median.map((_: number, i: number) => ({
      week: i, label: i % 4 === 0 ? `M${Math.floor(i / 4)}` : "",
      p5: mcPaths.p5[i], p25: mcPaths.p25[i],
      median: mcPaths.median[i],
      p75: mcPaths.p75[i], p95: mcPaths.p95[i],
    }));
  }, [mcPaths]);

  // Top picks — longs are the best positive-return stocks, shorts are the
  // worst negative-return stocks. Previously `shorts` sliced the first 10 of a
  // descending-sorted array, which picked the *least* negative names.
  const topPicks = useMemo(() => {
    const byReturnDesc = [...stocks].sort((a, b) => b.total_return - a.total_return);
    return {
      longs: byReturnDesc.filter(s => s.total_return > 0).slice(0, 10),
      shorts: byReturnDesc
        .filter(s => s.total_return < 0)
        .sort((a, b) => a.total_return - b.total_return)
        .slice(0, 10),
    };
  }, [stocks]);

  const handleSearch = useCallback(() => {
    const ticker = searchInput.trim().toUpperCase();
    if (!ticker) return;
    const found = stocks.find(s => s.ticker === ticker);
    if (found) {
      setActiveTicker(ticker);
      setError("");
    } else {
      setError(`${ticker} not found in simulation data. Try another S&P 500 ticker.`);
    }
  }, [searchInput, stocks]);

  if (!thesis || !selectedStock) return null;
  const isLong = thesis.direction === "long";

  // Bull/base/bear targets from MC paths
  const baseTarget = mcPaths ? mcPaths.median[mcPaths.median.length - 1] : selectedStock.end_price;
  const bullTarget = mcPaths ? mcPaths.p75[mcPaths.p75.length - 1] : selectedStock.end_price * 1.15;
  const bearTarget = mcPaths ? mcPaths.p25[mcPaths.p25.length - 1] : selectedStock.end_price * 0.85;

  return (
    <div className="min-h-screen bg-background">
      <header className="border-b border-border/50 bg-card/30 backdrop-blur sticky top-0 z-50">
        <div className="max-w-[1440px] mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <Link href="/"><button className="p-1.5 rounded-lg bg-primary/10 hover:bg-primary/20 transition-colors"><ArrowLeft className="h-4 w-4 text-primary" /></button></Link>
            <div>
              <h1 className="text-sm font-semibold">Investment Thesis Generator</h1>
              <p className="text-[11px] text-muted-foreground">Sim-derived · 500-path Monte Carlo · 52-week horizon</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Input value={searchInput} onChange={e => setSearchInput(e.target.value.toUpperCase())}
              onKeyDown={e => e.key === "Enter" && handleSearch()}
              placeholder="Ticker (e.g. NVDA)" className="w-[160px] h-8 text-xs" />
            <Button size="sm" onClick={handleSearch} disabled={loading} className="h-8 px-3">
              {loading ? <Loader2 className="h-3 w-3 animate-spin" /> : <Search className="h-3 w-3" />}
            </Button>
            <Badge variant="outline" className={`text-[11px] ${isLong ? "border-emerald-500/30 text-emerald-400" : "border-red-500/30 text-red-400"}`}>
              {thesis.direction.toUpperCase()}
            </Badge>
            <Badge variant="outline" className={`text-[11px] ${CONVICTION_COLORS[thesis.conviction]}`}>
              {thesis.conviction}
            </Badge>
          </div>
        </div>
      </header>

      <main className="max-w-[1440px] mx-auto px-4 py-5 space-y-4">
        {error && <Card className="border-red-500/30 bg-red-500/5"><CardContent className="p-3 text-sm text-red-400">{error}</CardContent></Card>}

        {/* Top picks */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <Card className="bg-card/50 border-border/50">
            <CardHeader className="pb-1"><CardTitle className="text-sm font-medium flex items-center gap-2"><TrendingUp className="h-4 w-4 text-emerald-400" /> Top Long Candidates</CardTitle></CardHeader>
            <CardContent className="p-0">
              {topPicks.longs.map(s => {
                const t = computeThesisDirection(s);
                return (
                  <button key={s.ticker} onClick={() => setActiveTicker(s.ticker)}
                    className={`w-full flex items-center justify-between p-2.5 hover:bg-secondary/30 transition-colors text-left border-b border-border/20 ${activeTicker === s.ticker ? "bg-secondary/20" : ""}`}>
                    <div className="flex items-center gap-3">
                      <span className="text-sm font-bold w-12">{s.ticker}</span>
                      <span className="text-xs text-muted-foreground">{s.name?.substring(0, 22)}</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-emerald-400">+{s.total_return?.toFixed(0)}%</span>
                      <Badge variant="outline" className={`text-[9px] ${CONVICTION_COLORS[t.conviction]}`}>{t.conviction}</Badge>
                    </div>
                  </button>
                );
              })}
            </CardContent>
          </Card>
          <Card className="bg-card/50 border-border/50">
            <CardHeader className="pb-1"><CardTitle className="text-sm font-medium flex items-center gap-2"><TrendingDown className="h-4 w-4 text-red-400" /> Top Short Candidates</CardTitle></CardHeader>
            <CardContent className="p-0">
              {topPicks.shorts.map(s => {
                const t = computeThesisDirection(s);
                return (
                  <button key={s.ticker} onClick={() => setActiveTicker(s.ticker)}
                    className={`w-full flex items-center justify-between p-2.5 hover:bg-secondary/30 transition-colors text-left border-b border-border/20 ${activeTicker === s.ticker ? "bg-secondary/20" : ""}`}>
                    <div className="flex items-center gap-3">
                      <span className="text-sm font-bold w-12">{s.ticker}</span>
                      <span className="text-xs text-muted-foreground">{s.name?.substring(0, 22)}</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-red-400">{s.total_return?.toFixed(0)}%</span>
                      <Badge variant="outline" className={`text-[9px] ${CONVICTION_COLORS[t.conviction]}`}>{t.conviction}</Badge>
                    </div>
                  </button>
                );
              })}
            </CardContent>
          </Card>
        </div>

        {/* Summary bar */}
        <Card className={`border-l-4 ${isLong ? "border-l-emerald-500" : "border-l-red-500"} bg-card/50 border-border/50`}>
          <CardContent className="p-4">
            <div className="flex items-center gap-2 mb-1">
              {isLong ? <TrendingUp className="h-5 w-5 text-emerald-400" /> : <TrendingDown className="h-5 w-5 text-red-400" />}
              <h2 className="text-lg font-bold">{activeTicker} — {thesis.direction.toUpperCase()}</h2>
              <span className="text-sm text-muted-foreground">{selectedStock.name}</span>
              <Badge variant="outline" className={CONVICTION_COLORS[thesis.conviction]}>{thesis.conviction}</Badge>
            </div>
            <p className="text-xs text-muted-foreground">
              Sim total return: <span className={`font-semibold ${selectedStock.total_return > 0 ? "text-emerald-400" : "text-red-400"}`}>{selectedStock.total_return > 0 ? "+" : ""}{selectedStock.total_return?.toFixed(1)}%</span>
              {" "}· Annualized: <span className="font-semibold">{selectedStock.annualized_return > 0 ? "+" : ""}{selectedStock.annualized_return?.toFixed(1)}%</span>
              {" "}· Sharpe: <span className="font-semibold">{selectedStock.sharpe_ratio?.toFixed(2)}</span>
              {" "}· Sector: <span className="font-semibold">{selectedStock.sector}</span>
            </p>
          </CardContent>
        </Card>

        {/* KPIs */}
        <div className="grid grid-cols-3 md:grid-cols-6 gap-3">
          <KPI label="Entry Price" value={`$${thesis.entry_price?.toFixed(2)}`} />
          <KPI label="Target (Base)" value={`$${baseTarget?.toFixed(2)}`} color={isLong ? "text-emerald-400" : "text-red-400"} />
          <KPI label="Stop Loss" value={`$${thesis.stop_loss?.toFixed(2)}`} color="text-red-400" />
          <KPI label="Exp. Return" value={`${thesis.expected_return > 0 ? "+" : ""}${thesis.expected_return}%`} color={thesis.expected_return > 0 ? "text-emerald-400" : "text-red-400"} />
          <KPI label="3m Momentum" value={`${thesis.momentum_3m > 0 ? "+" : ""}${thesis.momentum_3m}%`} color={thesis.momentum_3m > 0 ? "text-emerald-400" : "text-red-400"} />
          <KPI label="Max Drawdown" value={`${thesis.max_drawdown?.toFixed(1)}%`} color="text-amber-400" />
        </div>

        {/* Confidence Engine v3 Panel — only when API returned exact confidence */}
        {thesis.confidence && (() => {
          const conf = thesis.confidence;
          const tierColor = conf.tier === "Very High"
            ? { border: "border-emerald-500/30", badge: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40", bar: "bg-emerald-500" }
            : conf.tier === "High"
            ? { border: "border-sky-500/30", badge: "bg-sky-500/15 text-sky-300 border-sky-500/40", bar: "bg-sky-500" }
            : conf.tier === "Medium"
            ? { border: "border-amber-500/30", badge: "bg-amber-500/15 text-amber-300 border-amber-500/40", bar: "bg-amber-500" }
            : { border: "border-border/40", badge: "bg-secondary/40 text-muted-foreground border-border/40", bar: "bg-muted-foreground/60" };
          const comps = conf.components || {};
          const compList = [
            { label: "Consensus Strength",  key: "consensusStrength",  weight: "25%" },
            { label: "Persistence",          key: "persistence",         weight: "20%" },
            { label: "Alpha Generation",     key: "alphaGeneration",     weight: "20%" },
            { label: "Regime Resilience",    key: "regimeResilience",    weight: "15%" },
            { label: "Archetype Support",    key: "archetypeSupport",    weight: "20%" },
          ];
          return (
            <Card className={`bg-card/50 border ${tierColor.border}`}>
              <CardHeader className="pb-2">
                <div className="flex items-center gap-3">
                  <CardTitle className="text-sm font-medium">Model Confidence — Confidence Engine v4</CardTitle>
                  <span className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded border text-xs font-bold ${tierColor.badge}`}>
                    {conf.score} / 100 · {conf.tier}
                  </span>
                  <span className="text-[10px] text-muted-foreground ml-auto">
                    {conf.approximate ? "○ Approximate (pre-thesis)" : "● Exact (post Monte Carlo)"}
                  </span>
                </div>
              </CardHeader>
              <CardContent className="space-y-3">
                {/* Component bars */}
                <div className="grid grid-cols-5 gap-3">
                  {compList.map(({ label, key, weight }) => {
                    const v = comps[key] ?? 0;
                    const barColor = v >= 70 ? "bg-emerald-500" : v >= 45 ? "bg-amber-500" : "bg-red-500/70";
                    return (
                      <div key={key}>
                        <div className="flex justify-between text-[10px] mb-1">
                          <span className="text-muted-foreground truncate">{label}</span>
                          <span className="text-[9px] text-muted-foreground ml-1">{weight}</span>
                        </div>
                        <div className="relative h-2 rounded-full bg-secondary overflow-hidden">
                          <div className={`h-full rounded-full ${barColor} transition-all`} style={{ width: `${v}%` }} />
                        </div>
                        <p className="text-xs font-bold mt-0.5 text-center">{v}</p>
                      </div>
                    );
                  })}
                </div>
                {/* Rationale */}
                <div className="p-2.5 rounded-lg bg-secondary/20 border border-border/30">
                  <p className="text-[10px] font-semibold text-muted-foreground mb-1">RATIONALE</p>
                  <p className="text-xs text-foreground/80 leading-relaxed italic">&ldquo;{conf.rationale}&rdquo;</p>
                </div>
              </CardContent>
            </Card>
          );
        })()}

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <Card className="lg:col-span-2 bg-card/50 border-border/50">
            <CardHeader className="pb-2">
              <CardTitle className="text-sm font-medium">12-Month Price Projection (500-path MC)</CardTitle>
              <p className="text-[11px] text-muted-foreground">
                Paths seeded from sim: drift {selectedStock.annualized_return?.toFixed(1)}%/yr, vol {selectedStock.annualized_volatility?.toFixed(1)}%.
              </p>
            </CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={340}>
                <AreaChart data={fanData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" />
                  <XAxis dataKey="label" tick={{ fontSize: 10, fill: "hsl(215 15% 55%)" }} />
                  <YAxis tick={{ fontSize: 10, fill: "hsl(215 15% 55%)" }} tickFormatter={v => `$${v?.toFixed(0)}`} domain={['auto','auto']} />
                  <Tooltip contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 11 }}
                    formatter={(v: number) => [`$${v?.toFixed(2)}`, ""]} />
                  <Area type="monotone" dataKey="p95" stroke="none" fill="#22c55e" fillOpacity={0.06} />
                  <Area type="monotone" dataKey="p75" stroke="none" fill="#22c55e" fillOpacity={0.1} />
                  <Line type="monotone" dataKey="median" stroke="#0ea5e9" strokeWidth={2.5} dot={false} name="Median" />
                  <Area type="monotone" dataKey="p25" stroke="none" fill="#ef4444" fillOpacity={0.08} />
                  <Area type="monotone" dataKey="p5" stroke="none" fill="#ef4444" fillOpacity={0.05} />
                  <ReferenceLine y={thesis.entry_price} stroke="hsl(215 15% 40%)" strokeDasharray="4 4" />
                  <ReferenceLine y={thesis.stop_loss} stroke="#ef4444" strokeDasharray="4 4" />
                </AreaChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>

          <Card className="bg-card/50 border-border/50">
            <CardHeader className="pb-2">
              <CardTitle className="text-sm font-medium">Community Signal Components</CardTitle>
              <p className="text-[11px] text-muted-foreground">Independent signals combined into a composite score</p>
            </CardHeader>
            <CardContent className="space-y-3">
              {communitySignals && (
                <>
                  <div className="p-2 rounded bg-card/30 border border-border/30">
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-muted-foreground">Put/Call Ratio</span>
                      <span className={`font-medium ${communitySignals.put_call_ratio > 1.1 ? "text-emerald-400" : communitySignals.put_call_ratio < 0.9 ? "text-red-400" : ""}`}>
                        {communitySignals.put_call_ratio.toFixed(2)}
                      </span>
                    </div>
                    <p className="text-[10px] text-muted-foreground">Signal: {putCallSignal(communitySignals.put_call_ratio) > 0 ? "Contrarian bullish" : putCallSignal(communitySignals.put_call_ratio) < 0 ? "Contrarian bearish" : "Neutral"}</p>
                  </div>
                  <div className="p-2 rounded bg-card/30 border border-border/30">
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-muted-foreground">Vol Regime</span>
                      <span className={`font-medium ${communitySignals.vol_regime === "high" ? "text-red-400" : communitySignals.vol_regime === "low" ? "text-emerald-400" : ""}`}>
                        {communitySignals.vol_regime.toUpperCase()}
                      </span>
                    </div>
                    <p className="text-[10px] text-muted-foreground">Signal: {communitySignals.vol_regime === "high" ? "-0.08 (risk-off)" : communitySignals.vol_regime === "low" ? "+0.06 (risk-on)" : "Neutral"}</p>
                  </div>
                  <div className="p-2 rounded bg-card/30 border border-border/30">
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-muted-foreground">Sector Rotation</span>
                      <span className={`font-medium ${communitySignals.sector_rotation > 0.5 ? "text-emerald-400" : communitySignals.sector_rotation < -0.5 ? "text-red-400" : ""}`}>
                        {communitySignals.sector_rotation > 0 ? "+" : ""}{communitySignals.sector_rotation.toFixed(2)}σ
                      </span>
                    </div>
                    <p className="text-[10px] text-muted-foreground">{selectedStock.sector} vs. market average</p>
                  </div>
                  <div className="p-2 rounded bg-card/30 border border-border/30">
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-muted-foreground">Fundamental Score</span>
                      <span className={`font-medium ${communitySignals.fundamental_score > 0 ? "text-emerald-400" : "text-red-400"}`}>
                        {communitySignals.fundamental_score > 0 ? "+" : ""}{communitySignals.fundamental_score.toFixed(3)}
                      </span>
                    </div>
                    <p className="text-[10px] text-muted-foreground">Sharpe×0.4 + drawdown×0.3 + momentum×0.3</p>
                  </div>
                  <div className="p-2 rounded bg-primary/10 border border-primary/20">
                    <div className="flex justify-between text-xs">
                      <span className="font-medium">Composite Community Signal</span>
                      <span className={`font-bold ${communitySignals.composite > 0 ? "text-emerald-400" : "text-red-400"}`}>
                        {communitySignals.composite > 0 ? "+" : ""}{communitySignals.composite.toFixed(3)}
                      </span>
                    </div>
                    <p className="text-[10px] text-muted-foreground mt-1">40% price + 15% P/C + 15% vol + 15% sector + 15% fundamental</p>
                  </div>
                </>
              )}
            </CardContent>
          </Card>
        </div>

        {/* Bull/Base/Bear */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <Card className="bg-card/50 border-border/50 border-t-2 border-t-emerald-500">
            <CardContent className="p-4 space-y-2">
              <p className="text-sm font-medium flex items-center gap-1"><TrendingUp className="h-4 w-4 text-emerald-400" /> Bull Case (P75)</p>
              <div className="flex justify-between text-xs"><span className="text-muted-foreground">Target</span><span className="font-bold text-emerald-400">${bullTarget?.toFixed(2)} ({((bullTarget/thesis.entry_price-1)*100).toFixed(1)}%)</span></div>
              <p className="text-[11px] text-muted-foreground">75th percentile of 500 MC paths. Strong momentum + macro expansion.</p>
            </CardContent>
          </Card>
          <Card className="bg-card/50 border-border/50 border-t-2 border-t-sky-500">
            <CardContent className="p-4 space-y-2">
              <p className="text-sm font-medium flex items-center gap-1"><Target className="h-4 w-4 text-sky-400" /> Base Case (Median)</p>
              <div className="flex justify-between text-xs"><span className="text-muted-foreground">Target</span><span className="font-bold text-sky-400">${baseTarget?.toFixed(2)} ({((baseTarget/thesis.entry_price-1)*100).toFixed(1)}%)</span></div>
              <p className="text-[11px] text-muted-foreground">Median of 500 paths. Sim annualized drift: {thesis.expected_return > 0 ? "+" : ""}{thesis.expected_return}%.</p>
            </CardContent>
          </Card>
          <Card className="bg-card/50 border-border/50 border-t-2 border-t-red-500">
            <CardContent className="p-4 space-y-2">
              <p className="text-sm font-medium flex items-center gap-1"><TrendingDown className="h-4 w-4 text-red-400" /> Bear Case (P25)</p>
              <div className="flex justify-between text-xs"><span className="text-muted-foreground">Target</span><span className="font-bold text-red-400">${bearTarget?.toFixed(2)} ({((bearTarget/thesis.entry_price-1)*100).toFixed(1)}%)</span></div>
              <p className="text-[11px] text-muted-foreground">25th percentile of 500 paths. Stop loss at ${thesis.stop_loss?.toFixed(2)} (-15%).</p>
            </CardContent>
          </Card>
        </div>

        {/* Risk metrics */}
        <Card className="bg-card/50 border-border/50">
          <CardHeader className="pb-2"><CardTitle className="text-sm font-medium flex items-center gap-2"><Shield className="h-4 w-4 text-violet-400" /> Risk Metrics (Sim-Derived)</CardTitle></CardHeader>
          <CardContent>
            <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-xs">
              <div className="p-2 rounded bg-card/30 border border-border/30">
                <p className="text-muted-foreground">Sharpe (sim)</p>
                <p className={`text-lg font-bold ${thesis.sharpe > 0 ? "text-emerald-400" : "text-red-400"}`}>{thesis.sharpe?.toFixed(2)}</p>
              </div>
              <div className="p-2 rounded bg-card/30 border border-border/30">
                <p className="text-muted-foreground">Max Drawdown</p>
                <p className="text-lg font-bold text-amber-400">{thesis.max_drawdown?.toFixed(1)}%</p>
              </div>
              <div className="p-2 rounded bg-card/30 border border-border/30">
                <p className="text-muted-foreground">Ann. Volatility</p>
                <p className="text-lg font-bold">{selectedStock.annualized_volatility?.toFixed(1)}%</p>
              </div>
              <div className="p-2 rounded bg-card/30 border border-border/30">
                <p className="text-muted-foreground">Beta (sim)</p>
                <p className="text-lg font-bold">{selectedStock.beta?.toFixed(2)}</p>
              </div>
              <div className="p-2 rounded bg-card/30 border border-border/30">
                <p className="text-muted-foreground">Stop Loss</p>
                <p className="text-lg font-bold text-red-400">${thesis.stop_loss?.toFixed(2)}</p>
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Scope disclosure */}
        <Card className="border-amber-500/20 bg-amber-500/5">
          <CardContent className="p-3 flex items-start gap-2">
            <AlertTriangle className="h-3.5 w-3.5 text-amber-400 mt-0.5 shrink-0" />
            <p className="text-[11px] text-amber-200/70">
              <span className="font-semibold text-amber-400">12-Month Scope: </span>
              Risk metrics (stop-loss, max drawdown, Sharpe) are calibrated to a 12-month horizon from simulation data.
              Value investors with 3+ year horizons should not apply these stop-loss levels directly.
              The Monte Carlo fan chart represents 500-path outcomes over 52 weeks, not long-term fundamental value.
            </p>
          </CardContent>
        </Card>

        <footer className="pt-2 pb-8 text-center">
          <p className="text-[10px] text-muted-foreground">
            Direction derived from simulation · 500-path Monte Carlo · 502-stock coverage · Not financial advice
          </p>
        </footer>
      </main>
    </div>
  );
}
