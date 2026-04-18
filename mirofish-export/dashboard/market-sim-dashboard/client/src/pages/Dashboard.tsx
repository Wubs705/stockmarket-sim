import { useState, useMemo } from "react";
import simData from "../data/simulation_results.json";
import mirofishData from "../data/mirofish_results.json";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import {
  LineChart, Line, AreaChart, Area, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, ResponsiveContainer, Legend, ScatterChart,
  Scatter, Cell, RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
  ComposedChart, ReferenceLine
} from "recharts";
import { TrendingUp, TrendingDown, Activity, Users, BarChart3, Zap, Globe, Brain, Sparkles, MessageSquare, ArrowRight } from "lucide-react";
import { Link } from "wouter";

const SECTOR_COLORS: Record<string, string> = {
  "Technology": "#0ea5e9",
  "Financials": "#22c55e",
  "Health Care": "#f43f5e",
  "Consumer Discretionary": "#f59e0b",
  "Industrials": "#8b5cf6",
  "Energy": "#ef4444",
  "Consumer Staples": "#06b6d4",
  "Utilities": "#64748b",
  "Real Estate": "#d946ef",
  "Materials": "#f97316",
  "Communication Services": "#14b8a6"
};

const REGION_COLORS: Record<string, string> = {
  "northeast": "#0ea5e9",
  "midwest": "#22c55e",
  "south": "#f59e0b",
  "west": "#f43f5e"
};

function formatPercent(v: number) {
  return `${v >= 0 ? "+" : ""}${v.toFixed(1)}%`;
}

function formatPrice(v: number) {
  return `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function formatNumber(v: number) {
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(1)}K`;
  return v.toString();
}

const MONTH_ABBREV = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function formatMonthLabel(m: string) {
  if (!m || typeof m !== "string") return m;
  const [yyyy, mm] = m.split("-");
  if (!yyyy || !mm) return m;
  const idx = parseInt(mm, 10) - 1;
  const month = MONTH_ABBREV[idx] || mm;
  return `${month} '${yyyy.slice(2)}`;
}

// KPI Card component
function KPICard({ title, value, subtitle, icon: Icon, trend }: {
  title: string; value: string; subtitle?: string;
  icon: React.ElementType; trend?: "up" | "down" | "neutral";
}) {
  return (
    <Card className="bg-card/50 backdrop-blur border-border/50">
      <CardContent className="p-4">
        <div className="flex items-start justify-between">
          <div className="space-y-1">
            <p className="text-xs text-muted-foreground uppercase tracking-wider">{title}</p>
            <p className="text-xl font-bold tracking-tight">{value}</p>
            {subtitle && (
              <p className={`text-xs ${trend === "up" ? "text-emerald-400" : trend === "down" ? "text-red-400" : "text-muted-foreground"}`}>
                {subtitle}
              </p>
            )}
          </div>
          <div className="p-2 rounded-lg bg-primary/10">
            <Icon className="h-4 w-4 text-primary" />
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

export default function Dashboard() {
  const [selectedStock, setSelectedStock] = useState(simData.stocks[0].ticker);
  const [sectorFilter, setSectorFilter] = useState("all");

  const data = simData;
  const months = data.months;

  // Market index chart data
  const marketChartData = useMemo(() =>
    months.map((m, i) => ({
      month: m,
      label: formatMonthLabel(m),
      index: data.market.index[i],
      sentiment: i < data.market.macro_sentiment.length ? data.market.macro_sentiment[i] : 0,
      breadth: i < data.market.breadth.length ? (data.market.breadth[i] * 100) : 50,
      volatility: i < data.market.volatility.length ? (data.market.volatility[i] * 100) : 0
    })),
    [months, data.market]
  );

  // Selected stock data
  const selectedStockData = useMemo(() => {
    const stock = data.stocks.find(s => s.ticker === selectedStock)!;
    return {
      ...stock,
      chartData: months.map((m, i) => ({
        month: m,
        label: formatMonthLabel(m),
        price: stock.prices[i],
      }))
    };
  }, [selectedStock, months, data.stocks]);

  // Sector performance bar data
  const sectorBarData = useMemo(() =>
    Object.entries(data.sector_summary)
      .map(([sector, d]: [string, any]) => ({
        sector: sector.replace("Consumer Discretionary", "Cons. Disc.").replace("Consumer Staples", "Cons. Staples").replace("Communication Services", "Comm. Svcs."),
        fullSector: sector,
        avg_return: d.avg_return,
        best_return: d.best_return,
        worst_return: d.worst_return,
        n_stocks: d.n_stocks,
        fill: SECTOR_COLORS[sector] || "#6b7280"
      }))
      .sort((a, b) => b.avg_return - a.avg_return),
    [data.sector_summary]
  );

  // Regional sentiment data
  const regionalChartData = useMemo(() =>
    months.slice(0, -1).map((m, i) => ({
      month: m,
      label: formatMonthLabel(m),
      northeast: data.regional_sentiment.northeast[i],
      midwest: data.regional_sentiment.midwest[i],
      south: data.regional_sentiment.south[i],
      west: data.regional_sentiment.west[i]
    })),
    [months, data.regional_sentiment]
  );

  // Filtered stocks
  const filteredStocks = useMemo(() =>
    sectorFilter === "all" ? data.stocks : data.stocks.filter(s => s.sector === sectorFilter),
    [sectorFilter, data.stocks]
  );

  // Risk/Return scatter data
  const scatterData = useMemo(() =>
    data.stocks.map(s => ({
      ticker: s.ticker,
      name: s.name,
      sector: s.sector,
      return: s.annualized_return,
      volatility: s.annualized_volatility,
      sharpe: s.sharpe_ratio,
      fill: SECTOR_COLORS[s.sector] || "#6b7280"
    })),
    [data.stocks]
  );

  // State stats for the map table.
  // Prefer the engine-provided aggregates, but fall back to aggregating the
  // top_agents payload client-side when the engine emits an empty object.
  const stateData = useMemo(() => {
    const fromEngine = Object.entries(data.state_stats || {});
    if (fromEngine.length > 0) {
      return fromEngine
        .map(([state, d]: [string, any]) => ({ state, ...d }))
        .sort((a: any, b: any) => b.total_population - a.total_population);
    }
    const groups: Record<string, any[]> = {};
    for (const agent of (data.top_agents as any[]) || []) {
      const s = agent.state || "Unknown";
      (groups[s] ||= []).push(agent);
    }
    const avg = (xs: any[], k: string) =>
      xs.length ? xs.reduce((acc, x) => acc + (x[k] ?? 0), 0) / xs.length : 0;
    return Object.entries(groups)
      .map(([state, xs]) => ({
        state,
        n_agents: xs.length,
        total_population: xs.reduce((a, x) => a + (x.population ?? 0), 0),
        avg_risk_tolerance: avg(xs, "risk_tolerance"),
        avg_trade_frequency: avg(xs, "trade_frequency"),
        avg_momentum_sensitivity: avg(xs, "momentum_sensitivity"),
        avg_contrarian_tendency: avg(xs, "contrarian_tendency"),
        avg_herd_susceptibility: avg(xs, "herd_susceptibility"),
      }))
      .sort((a, b) => b.total_population - a.total_population);
  }, [data.state_stats, data.top_agents]);

  // Agent distribution histogram
  const riskHistogram = useMemo(() =>
    data.agent_stats.risk_tolerance.histogram.map((count: number, i: number) => ({
      range: `${(i * 5).toFixed(0)}-${((i + 1) * 5).toFixed(0)}%`,
      count,
      bin: (i * 0.05 + 0.025).toFixed(2)
    })),
    [data.agent_stats]
  );

  const marketReturn = ((data.market.index[data.market.index.length - 1] / data.market.index[0]) - 1) * 100;
  const annualizedReturn = (Math.pow(data.market.index[data.market.index.length - 1] / data.market.index[0], 1 / 5) - 1) * 100;
  const topStock = data.stocks[0];
  const bottomStock = data.stocks[data.stocks.length - 1];

  const sectors = [...new Set(data.stocks.map(s => s.sector))].sort();

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="border-b border-border/50 bg-card/30 backdrop-blur sticky top-0 z-50">
        <div className="max-w-[1440px] mx-auto px-4 py-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <div className="p-1.5 rounded-lg bg-primary/15 shrink-0">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="text-primary" aria-label="Market Simulation Logo">
                <path d="M3 3v18h18" /><path d="M7 16l4-8 4 5 5-9" />
              </svg>
            </div>
            <div className="min-w-0">
              <h1 className="text-sm font-semibold tracking-tight truncate">Multi-Agent Market Simulation</h1>
              <p className="text-[11px] text-muted-foreground truncate">
                {formatNumber(data.metadata.n_agents || 31291)} agents · {data.metadata.n_stocks || 502} S&P 500 stocks · {data.metadata.period || 'March 2026 → March 2031'}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 overflow-x-auto scrollbar-none -mx-4 px-4 sm:mx-0 sm:px-0">
            <Link href="/thesis">
              <button className="flex items-center gap-1.5 h-7 px-3 text-[11px] font-medium rounded-md bg-emerald-500/15 border border-emerald-500/30 text-emerald-400 hover:bg-emerald-500/25 transition-colors" data-testid="thesis-link">
                Investment Thesis
                <ArrowRight className="h-3 w-3" />
              </button>
            </Link>
            <Link href="/predictions">
              <button className="flex items-center gap-1.5 h-7 px-3 text-[11px] font-medium rounded-md bg-purple-500/15 border border-purple-500/30 text-purple-400 hover:bg-purple-500/25 transition-colors" data-testid="predictions-link">
                Stock Predictions
                <ArrowRight className="h-3 w-3" />
              </button>
            </Link>
            <Badge variant="outline" className="text-[11px] border-primary/30 text-primary">
              Census-Derived Agents
            </Badge>
            <Badge variant="outline" className="text-[11px] border-emerald-500/30 text-emerald-400">
              5-Year Forecast
            </Badge>
          </div>
        </div>
      </header>

      <main className="max-w-[1440px] mx-auto px-4 py-5 space-y-5">
        {/* KPI Row */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <KPICard
            title="Market Index"
            value={data.market.index[data.market.index.length - 1].toFixed(0)}
            subtitle={`${formatPercent(marketReturn)} (${annualizedReturn.toFixed(1)}% ann.)`}
            icon={TrendingUp}
            trend="up"
          />
          <KPICard
            title="Top Performer"
            value={topStock.ticker}
            subtitle={`${formatPercent(topStock.total_return)} total return`}
            icon={Zap}
            trend="up"
          />
          <KPICard
            title="Active Agents"
            value={formatNumber(data.metadata.n_agents)}
            subtitle={`${formatNumber(data.agent_stats.total_population)} total population`}
            icon={Users}
          />
          <KPICard
            title="Avg Breadth"
            value={`${(data.market.breadth.reduce((a: number, b: number) => a + b, 0) / data.market.breadth.length * 100).toFixed(0)}%`}
            subtitle="Stocks with positive returns"
            icon={Activity}
          />
        </div>

        {/* Main tabs */}
        <Tabs defaultValue="market" className="space-y-4">
          <TabsList className="bg-card/50 border border-border/50 flex w-full overflow-x-auto justify-start">
            <TabsTrigger value="market" data-testid="tab-market" className="shrink-0">Market Overview</TabsTrigger>
            <TabsTrigger value="stocks" data-testid="tab-stocks" className="shrink-0">Stock Explorer</TabsTrigger>
            <TabsTrigger value="agents" data-testid="tab-agents" className="shrink-0">Agent Behavior</TabsTrigger>
            <TabsTrigger value="regions" data-testid="tab-regions" className="shrink-0">Regional Analysis</TabsTrigger>
            <TabsTrigger value="mirofish" data-testid="tab-mirofish" className="shrink-0 flex items-center gap-1.5">
              <Sparkles className="h-3 w-3" />
              MiroFish AI
            </TabsTrigger>
          </TabsList>

          {/* MARKET OVERVIEW TAB */}
          <TabsContent value="market" className="space-y-4">
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              {/* Market Index Chart - spans 2 cols */}
              <Card className="lg:col-span-2 bg-card/50 border-border/50">
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-medium">Simulated Market Index</CardTitle>
                </CardHeader>
                <CardContent>
                  <ResponsiveContainer width="100%" height={320}>
                    <AreaChart data={marketChartData}>
                      <defs>
                        <linearGradient id="indexGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#0ea5e9" stopOpacity={0.3} />
                          <stop offset="100%" stopColor="#0ea5e9" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" />
                      <XAxis dataKey="label" tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} interval={5} />
                      <YAxis tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} />
                      <Tooltip contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 13 }} />
                      <Area type="monotone" dataKey="index" stroke="#0ea5e9" strokeWidth={2} fill="url(#indexGrad)" name="Index" />
                    </AreaChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>

              {/* Macro Environment */}
              <Card className="bg-card/50 border-border/50">
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-medium">Macro Environment</CardTitle>
                </CardHeader>
                <CardContent>
                  <ResponsiveContainer width="100%" height={320}>
                    <ComposedChart data={marketChartData.slice(0, -1)}>
                      <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" />
                      <XAxis dataKey="label" tick={{ fontSize: 10, fill: "hsl(215 15% 55%)" }} interval={8} />
                      <YAxis yAxisId="left" tick={{ fontSize: 10, fill: "hsl(215 15% 55%)" }} />
                      <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 10, fill: "hsl(215 15% 55%)" }} />
                      <Tooltip contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 12 }} />
                      <Legend wrapperStyle={{ fontSize: 11, paddingTop: 4 }} iconSize={10} />
                      <ReferenceLine yAxisId="left" y={0} stroke="hsl(215 15% 35%)" strokeDasharray="3 3" />
                      <Line yAxisId="left" type="monotone" dataKey="sentiment" stroke="#f59e0b" strokeWidth={1.5} dot={false} name="Sentiment" />
                      <Area yAxisId="right" type="monotone" dataKey="breadth" stroke="#22c55e" fill="#22c55e" fillOpacity={0.1} strokeWidth={1.5} name="Breadth %" />
                    </ComposedChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            </div>

            {/* Sector Performance */}
            <Card className="bg-card/50 border-border/50">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm font-medium">5-Year Sector Performance</CardTitle>
              </CardHeader>
              <CardContent>
                <ResponsiveContainer width="100%" height={360}>
                  <BarChart data={sectorBarData} layout="vertical" margin={{ left: 90 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" horizontal={false} />
                    <XAxis type="number" tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} tickFormatter={(v) => `${v}%`} />
                    <YAxis dataKey="sector" type="category" tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} width={80} />
                    <Tooltip
                      contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 12 }}
                      formatter={(v: number) => [`${v.toFixed(1)}%`, "Avg Return"]}
                    />
                    <Bar dataKey="avg_return" name="Avg Return" radius={[0, 4, 4, 0]}>
                      {sectorBarData.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.fill} fillOpacity={0.8} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>
          </TabsContent>

          {/* STOCK EXPLORER TAB */}
          <TabsContent value="stocks" className="space-y-4">
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              {/* Stock selector + chart */}
              <Card className="lg:col-span-2 bg-card/50 border-border/50">
                <CardHeader className="pb-2 flex flex-row items-center justify-between">
                  <CardTitle className="text-sm font-medium">Price History</CardTitle>
                  <Select value={selectedStock} onValueChange={setSelectedStock}>
                    <SelectTrigger className="w-[200px] h-8 text-xs" data-testid="stock-select">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent className="max-h-64">
                      {data.stocks.map((s: any) => (
                        <SelectItem key={s.ticker} value={s.ticker}>
                          {s.ticker} — {s.name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </CardHeader>
                <CardContent>
                  <div className="flex gap-4 mb-3 flex-wrap">
                    <div>
                      <p className="text-[11px] text-muted-foreground">Start</p>
                      <p className="text-sm font-medium">{formatPrice(selectedStockData.start_price)}</p>
                    </div>
                    <div>
                      <p className="text-[11px] text-muted-foreground">End</p>
                      <p className="text-sm font-medium">{formatPrice(selectedStockData.end_price)}</p>
                    </div>
                    <div>
                      <p className="text-[11px] text-muted-foreground">Return</p>
                      <p className={`text-sm font-medium ${selectedStockData.total_return >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                        {formatPercent(selectedStockData.total_return)}
                      </p>
                    </div>
                    <div>
                      <p className="text-[11px] text-muted-foreground">Sharpe</p>
                      <p className="text-sm font-medium">{selectedStockData.sharpe_ratio.toFixed(2)}</p>
                    </div>
                    <div>
                      <p className="text-[11px] text-muted-foreground">Max DD</p>
                      <p className="text-sm font-medium text-red-400">{selectedStockData.max_drawdown.toFixed(1)}%</p>
                    </div>
                    {/* Confidence badge */}
                    {(() => {
                      const raw = data.stocks.find((s: any) => s.ticker === selectedStock);
                      const conf = raw?.confidence;
                      if (!conf) return null;
                      const tierColor = conf.tier === "Very High" ? "text-emerald-300 border-emerald-500/40 bg-emerald-500/10"
                        : conf.tier === "High" ? "text-sky-300 border-sky-500/40 bg-sky-500/10"
                        : conf.tier === "Medium" ? "text-amber-300 border-amber-500/40 bg-amber-500/10"
                        : "text-muted-foreground border-border/40 bg-secondary/30";
                      return (
                        <div className="ml-auto">
                          <p className="text-[11px] text-muted-foreground mb-0.5">Confidence</p>
                          <div className={`inline-flex items-center gap-2 px-2 py-1 rounded border ${tierColor}`}>
                            <span className="text-base font-bold">{conf.score}</span>
                            <div>
                              <p className="text-[10px] font-semibold leading-tight">{conf.tier}</p>
                              <p className="text-[9px] opacity-60 leading-tight">{conf.approximate ? "Approx" : "Exact"}</p>
                            </div>
                          </div>
                        </div>
                      );
                    })()}
                  </div>
                  {/* Confidence component breakdown */}
                  {(() => {
                    const raw = data.stocks.find((s: any) => s.ticker === selectedStock);
                    const conf = raw?.confidence;
                    if (!conf) return null;
                    const comps = conf.components || {};
                    const items = [
                      { label: "Consensus Strength",  key: "consensusStrength" },
                      { label: "Persistence",          key: "persistence" },
                      { label: "Alpha Generation",     key: "alphaGeneration" },
                      { label: "Regime Resilience",    key: "regimeResilience" },
                      { label: "Archetype Support",    key: "archetypeSupport" },
                    ];
                    return (
                      <div className="mb-3 p-2.5 rounded-lg bg-secondary/20 border border-border/30">
                        <p className="text-[10px] font-semibold text-muted-foreground mb-2">CONFIDENCE ENGINE v4 — COMPONENTS</p>
                        <div className="grid grid-cols-5 gap-2 mb-2">
                          {items.map(({ label, key }) => {
                            const v = comps[key] ?? 0;
                            const barColor = v >= 70 ? "bg-emerald-500" : v >= 45 ? "bg-amber-500" : "bg-red-500/70";
                            return (
                              <div key={key}>
                                <p className="text-[9px] text-muted-foreground truncate">{label}</p>
                                <div className="flex items-center gap-1 mt-0.5">
                                  <div className="flex-1 h-1 rounded-full bg-secondary">
                                    <div className={`h-1 rounded-full ${barColor}`} style={{ width: `${v}%` }} />
                                  </div>
                                  <span className="text-[9px] font-semibold w-5 text-right">{v}</span>
                                </div>
                              </div>
                            );
                          })}
                        </div>
                        <p className="text-[10px] text-muted-foreground leading-relaxed italic">&ldquo;{conf.rationale}&rdquo;</p>
                      </div>
                    );
                  })()}
                  <ResponsiveContainer width="100%" height={280}>
                    <AreaChart data={selectedStockData.chartData}>
                      <defs>
                        <linearGradient id="stockGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor={SECTOR_COLORS[selectedStockData.sector] || "#0ea5e9"} stopOpacity={0.3} />
                          <stop offset="100%" stopColor={SECTOR_COLORS[selectedStockData.sector] || "#0ea5e9"} stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" />
                      <XAxis dataKey="label" tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} interval={5} />
                      <YAxis tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} tickFormatter={(v) => `$${v}`} />
                      <Tooltip
                        contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 12 }}
                        formatter={(v: number) => [formatPrice(v), "Price"]}
                      />
                      <Area type="monotone" dataKey="price" stroke={SECTOR_COLORS[selectedStockData.sector] || "#0ea5e9"} strokeWidth={2} fill="url(#stockGrad)" />
                    </AreaChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>

              {/* Risk/Return scatter */}
              <Card className="bg-card/50 border-border/50">
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-medium">Risk vs Return (All Stocks)</CardTitle>
                </CardHeader>
                <CardContent>
                  <ResponsiveContainer width="100%" height={340}>
                    <ScatterChart margin={{ bottom: 10 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" />
                      <XAxis type="number" dataKey="volatility" name="Volatility" tick={{ fontSize: 10, fill: "hsl(215 15% 55%)" }} tickFormatter={(v) => `${v.toFixed(0)}%`} label={{ value: "Annual Volatility", position: "bottom", fontSize: 11, fill: "hsl(215 15% 55%)", offset: -2 }} />
                      <YAxis type="number" dataKey="return" name="Return" tick={{ fontSize: 10, fill: "hsl(215 15% 55%)" }} tickFormatter={(v) => `${v.toFixed(0)}%`} />
                      <Tooltip
                        contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 12 }}
                        formatter={(v: number, name: string) => [`${v.toFixed(1)}%`, name]}
                        labelFormatter={() => ""}
                        content={({ payload }) => {
                          if (!payload || !payload.length) return null;
                          const d = payload[0].payload;
                          return (
                            <div className="bg-[hsl(222_40%_10%)] border border-[hsl(222_25%_18%)] rounded-lg px-3 py-2 text-xs">
                              <p className="font-semibold text-foreground">{d.ticker} — {d.name}</p>
                              <p className="text-muted-foreground">{d.sector}</p>
                              <p>Return: <span className="text-emerald-400">{d.return.toFixed(1)}%</span></p>
                              <p>Vol: <span className="text-amber-400">{d.volatility.toFixed(1)}%</span></p>
                              <p>Sharpe: {d.sharpe.toFixed(2)}</p>
                            </div>
                          );
                        }}
                      />
                      <Scatter data={scatterData} shape="circle">
                        {scatterData.map((entry, index) => (
                          <Cell key={`cell-${index}`} fill={entry.fill} fillOpacity={0.7} r={5} />
                        ))}
                      </Scatter>
                    </ScatterChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            </div>

            {/* Stock table */}
            <Card className="bg-card/50 border-border/50">
              <CardHeader className="pb-2 flex flex-row items-center justify-between">
                <CardTitle className="text-sm font-medium">All Stocks (Ranked by Return)</CardTitle>
                <Select value={sectorFilter} onValueChange={setSectorFilter}>
                  <SelectTrigger className="w-[180px] h-8 text-xs" data-testid="sector-filter">
                    <SelectValue placeholder="All Sectors" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="all">All Sectors</SelectItem>
                    {sectors.map(s => (
                      <SelectItem key={s} value={s}>{s}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </CardHeader>
              <CardContent className="p-0">
                <div className="overflow-auto max-h-[420px]">
                  <table className="w-full text-xs">
                    <thead className="sticky top-0 bg-card">
                      <tr className="border-b border-border/50">
                        <th className="text-left p-2 pl-4 font-medium text-muted-foreground">#</th>
                        <th className="text-left p-2 font-medium text-muted-foreground">Ticker</th>
                        <th className="text-left p-2 font-medium text-muted-foreground">Name</th>
                        <th className="text-left p-2 font-medium text-muted-foreground">Sector</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Start</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">End</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Return</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Ann. Vol</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Sharpe</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Max DD</th>
                        <th className="text-right p-2 pr-4 font-medium text-muted-foreground">Confidence</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredStocks.map((s: any, i: number) => {
                        const conf = s.confidence || {};
                        const tier = conf.tier || "";
                        const score = conf.score ?? null;
                        // v4 tiers: Very High ≥85, High ≥70, Medium ≥50
                        const tierColor = tier === "Very High" ? "text-emerald-300 bg-emerald-500/15 border-emerald-500/30"
                          : tier === "High" ? "text-sky-300 bg-sky-500/15 border-sky-500/30"
                          : tier === "Medium" ? "text-amber-300 bg-amber-500/15 border-amber-500/30"
                          : "text-muted-foreground bg-secondary/30 border-border/40";
                        return (
                        <tr
                          key={s.ticker}
                          className="border-b border-border/30 hover:bg-secondary/30 cursor-pointer transition-colors"
                          onClick={() => setSelectedStock(s.ticker)}
                          data-testid={`stock-row-${s.ticker}`}
                        >
                          <td className="p-2 pl-4 text-muted-foreground">{i + 1}</td>
                          <td className="p-2 font-medium">{s.ticker}</td>
                          <td className="p-2 text-muted-foreground">{s.name}</td>
                          <td className="p-2">
                            <span className="inline-block w-2 h-2 rounded-full mr-1.5" style={{ backgroundColor: SECTOR_COLORS[s.sector] }} />
                            <span className="text-muted-foreground">{s.sector}</span>
                          </td>
                          <td className="p-2 text-right">{formatPrice(s.start_price)}</td>
                          <td className="p-2 text-right">{formatPrice(s.end_price)}</td>
                          <td className={`p-2 text-right font-medium ${s.total_return >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                            {formatPercent(s.total_return)}
                          </td>
                          <td className="p-2 text-right">{s.annualized_volatility.toFixed(1)}%</td>
                          <td className="p-2 text-right">{s.sharpe_ratio.toFixed(2)}</td>
                          <td className="p-2 text-right text-red-400">{s.max_drawdown.toFixed(1)}%</td>
                          <td className="p-2 pr-4 text-right">
                            {score !== null ? (
                              <span className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-semibold border ${tierColor}`}>
                                {score} <span className="font-normal opacity-75">{tier}</span>
                              </span>
                            ) : <span className="text-muted-foreground text-[10px]">—</span>}
                          </td>
                        </tr>
                      );
                      })}
                    </tbody>
                  </table>
                </div>
              </CardContent>
            </Card>
          </TabsContent>

          {/* AGENT BEHAVIOR TAB */}
          <TabsContent value="agents" className="space-y-4">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {/* Agent Distribution */}
              <Card className="bg-card/50 border-border/50">
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-medium">Risk Tolerance Distribution</CardTitle>
                  <p className="text-[11px] text-muted-foreground">
                    {formatNumber(data.agent_stats.total_agents)} agents · Mean: {(data.agent_stats.risk_tolerance.mean * 100).toFixed(1)}%
                  </p>
                </CardHeader>
                <CardContent>
                  <ResponsiveContainer width="100%" height={280}>
                    <BarChart data={riskHistogram}>
                      <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" />
                      <XAxis dataKey="range" tick={{ fontSize: 10, fill: "hsl(215 15% 55%)" }} />
                      <YAxis tick={{ fontSize: 10, fill: "hsl(215 15% 55%)" }} />
                      <Tooltip contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 12 }} />
                      <Bar dataKey="count" fill="#0ea5e9" fillOpacity={0.7} radius={[4, 4, 0, 0]} name="Agents" />
                    </BarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>

              {/* Agent Behavior Metrics */}
              <Card className="bg-card/50 border-border/50">
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-medium">Agent Behavior Profiles</CardTitle>
                  <p className="text-[11px] text-muted-foreground">Average behavioral parameters across all agents</p>
                </CardHeader>
                <CardContent>
                  <ResponsiveContainer width="100%" height={280}>
                    <RadarChart data={[
                      { metric: "Risk Tolerance", value: data.agent_stats.risk_tolerance.mean * 100 },
                      { metric: "Trade Frequency", value: data.agent_stats.trade_frequency.mean * 100 },
                      { metric: "Momentum Sens.", value: data.agent_stats.momentum_sensitivity.mean * 100 },
                      { metric: "Contrarian", value: 45 },
                      { metric: "Herd Effect", value: 48 },
                    ]}>
                      <PolarGrid stroke="hsl(222 25% 20%)" />
                      <PolarAngleAxis dataKey="metric" tick={{ fontSize: 10, fill: "hsl(215 15% 55%)" }} />
                      <PolarRadiusAxis tick={{ fontSize: 9, fill: "hsl(215 15% 55%)" }} domain={[0, 100]} />
                      <Radar dataKey="value" stroke="#0ea5e9" fill="#0ea5e9" fillOpacity={0.15} strokeWidth={2} />
                    </RadarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            </div>

            {/* Top agents table */}
            <Card className="bg-card/50 border-border/50">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm font-medium">Top {data.top_agents.length} Town Agents (by Population)</CardTitle>
                <p className="text-[11px] text-muted-foreground">
                  Each town's Census-derived behavioral profile drives its trading decisions
                </p>
              </CardHeader>
              <CardContent className="p-0">
                <div className="overflow-auto max-h-[380px]">
                  <table className="w-full text-xs">
                    <thead className="sticky top-0 bg-card">
                      <tr className="border-b border-border/50">
                        <th className="text-left p-2 pl-4 font-medium text-muted-foreground">Town</th>
                        <th className="text-left p-2 font-medium text-muted-foreground">State</th>
                        <th className="text-left p-2 font-medium text-muted-foreground">Region</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Population</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Med. Income</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Risk Tol.</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Trade Freq.</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Momentum</th>
                        <th className="text-right p-2 pr-4 font-medium text-muted-foreground">Herd</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.top_agents.map((agent: any, i: number) => (
                        <tr key={i} className="border-b border-border/30 hover:bg-secondary/30 transition-colors">
                          <td className="p-2 pl-4 font-medium">{agent.name.replace(/ (city|town|village|CDP|borough|municipality),.*$/, "")}</td>
                          <td className="p-2 text-muted-foreground">{agent.state}</td>
                          <td className="p-2">
                            <span className="inline-block w-2 h-2 rounded-full mr-1.5" style={{ backgroundColor: REGION_COLORS[agent.region] }} />
                            <span className="text-muted-foreground capitalize">{agent.region}</span>
                          </td>
                          <td className="p-2 text-right">{agent.population.toLocaleString()}</td>
                          <td className="p-2 text-right">${agent.median_income.toLocaleString()}</td>
                          <td className="p-2 text-right">{(agent.risk_tolerance * 100).toFixed(0)}%</td>
                          <td className="p-2 text-right">{(agent.trade_frequency * 100).toFixed(0)}%</td>
                          <td className="p-2 text-right">{(agent.momentum_sensitivity * 100).toFixed(0)}%</td>
                          <td className="p-2 pr-4 text-right">{(agent.herd_susceptibility * 100).toFixed(0)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </CardContent>
            </Card>
          </TabsContent>

          {/* REGIONAL ANALYSIS TAB */}
          <TabsContent value="regions" className="space-y-4">
            {/* Regional Sentiment */}
            <Card className="bg-card/50 border-border/50">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm font-medium">Regional Sentiment Over Time</CardTitle>
                <p className="text-[11px] text-muted-foreground">
                  Aggregate trading sentiment by Census region, driven by agent interactions and market performance
                </p>
              </CardHeader>
              <CardContent>
                <ResponsiveContainer width="100%" height={300}>
                  <LineChart data={regionalChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" />
                    <XAxis dataKey="label" tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} interval={5} />
                    <YAxis tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} domain={['auto', 'auto']} tickFormatter={(v: number) => v.toFixed(2)} />
                    <Tooltip contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 12 }} />
                    <ReferenceLine y={0} stroke="hsl(215 15% 35%)" strokeDasharray="3 3" />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Line type="monotone" dataKey="northeast" stroke={REGION_COLORS.northeast} strokeWidth={2} dot={false} name="Northeast" />
                    <Line type="monotone" dataKey="midwest" stroke={REGION_COLORS.midwest} strokeWidth={2} dot={false} name="Midwest" />
                    <Line type="monotone" dataKey="south" stroke={REGION_COLORS.south} strokeWidth={2} dot={false} name="South" />
                    <Line type="monotone" dataKey="west" stroke={REGION_COLORS.west} strokeWidth={2} dot={false} name="West" />
                  </LineChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            {/* State comparison table */}
            <Card className="bg-card/50 border-border/50">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm font-medium">State-Level Agent Aggregates</CardTitle>
                <p className="text-[11px] text-muted-foreground">
                  Behavioral parameters averaged across all town agents within each state
                  {Object.keys(data.state_stats || {}).length === 0 && stateData.length > 0 && (
                    <span className="ml-1 text-amber-400/80">(aggregated from top {data.top_agents.length} towns)</span>
                  )}
                </p>
              </CardHeader>
              <CardContent className="p-0">
                {stateData.length === 0 ? (
                  <div className="p-6 text-center text-xs text-muted-foreground">
                    No state-level aggregates available in this simulation run.
                  </div>
                ) : (
                <div className="overflow-auto max-h-[420px]">
                  <table className="w-full text-xs">
                    <thead className="sticky top-0 bg-card">
                      <tr className="border-b border-border/50">
                        <th className="text-left p-2 pl-4 font-medium text-muted-foreground">State</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Agents</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Population</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Risk Tol.</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Trade Freq.</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Momentum</th>
                        <th className="text-right p-2 font-medium text-muted-foreground">Contrarian</th>
                        <th className="text-right p-2 pr-4 font-medium text-muted-foreground">Herd</th>
                      </tr>
                    </thead>
                    <tbody>
                      {stateData.map((s: any, i: number) => (
                        <tr key={s.state} className="border-b border-border/30 hover:bg-secondary/30 transition-colors">
                          <td className="p-2 pl-4 font-medium">{s.state}</td>
                          <td className="p-2 text-right text-muted-foreground">{s.n_agents.toLocaleString()}</td>
                          <td className="p-2 text-right">{formatNumber(s.total_population)}</td>
                          <td className="p-2 text-right">{(s.avg_risk_tolerance * 100).toFixed(0)}%</td>
                          <td className="p-2 text-right">{(s.avg_trade_frequency * 100).toFixed(0)}%</td>
                          <td className="p-2 text-right">{(s.avg_momentum_sensitivity * 100).toFixed(0)}%</td>
                          <td className="p-2 text-right">{(s.avg_contrarian_tendency * 100).toFixed(0)}%</td>
                          <td className="p-2 pr-4 text-right">{(s.avg_herd_susceptibility * 100).toFixed(0)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                )}
              </CardContent>
            </Card>
          </TabsContent>

          {/* MIROFISH AI TAB */}
          <TabsContent value="mirofish" className="space-y-4">
            {/* MiroFish Header */}
            <Card className="bg-gradient-to-r from-purple-500/10 via-blue-500/10 to-cyan-500/10 border-purple-500/20">
              <CardContent className="p-4">
                <div className="flex items-start justify-between">
                  <div>
                    <div className="flex items-center gap-2 mb-1">
                      <Brain className="h-4 w-4 text-purple-400" />
                      <h3 className="text-sm font-semibold">MiroFish Swarm Intelligence Layer</h3>
                    </div>
                    <p className="text-xs text-muted-foreground max-w-2xl">
                      {(mirofishData as any).metadata.llm_generated} representative agents powered by LLM-generated personas (Claude) with unique personalities,
                      investment philosophies, and emotional triggers. Their decisions calibrate the {formatNumber(data.metadata.n_agents)} formula-based agents.
                    </p>
                  </div>
                  <div className="flex gap-2">
                    <Badge variant="outline" className="text-[11px] border-purple-500/30 text-purple-400">
                      {(mirofishData as any).metadata.model_used.split(" (")[0]}
                    </Badge>
                    <Badge variant="outline" className="text-[11px] border-cyan-500/30 text-cyan-400">
                      {(mirofishData as any).metadata.n_months_simulated} months simulated
                    </Badge>
                  </div>
                </div>
              </CardContent>
            </Card>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {/* Persona Distribution Charts */}
              <Card className="bg-card/50 border-border/50">
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-medium">Risk Profile Distribution</CardTitle>
                  <p className="text-[11px] text-muted-foreground">How the 500 MiroFish agents are classified by risk appetite</p>
                </CardHeader>
                <CardContent>
                  <ResponsiveContainer width="100%" height={220}>
                    <BarChart data={Object.entries((mirofishData as any).persona_stats.risk_profiles).map(([k, v]) => ({ profile: k, count: v as number }))}>
                      <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" />
                      <XAxis dataKey="profile" tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} />
                      <YAxis tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} />
                      <Tooltip contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 12 }} />
                      <Bar dataKey="count" fill="#a855f7" fillOpacity={0.7} radius={[4, 4, 0, 0]} name="Agents" />
                    </BarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>

              <Card className="bg-card/50 border-border/50">
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-medium">Investment Philosophy</CardTitle>
                  <p className="text-[11px] text-muted-foreground">LLM-generated investment approach categorization</p>
                </CardHeader>
                <CardContent>
                  <ResponsiveContainer width="100%" height={220}>
                    <BarChart data={Object.entries((mirofishData as any).persona_stats.investment_philosophies).map(([k, v]) => ({ philosophy: k, count: v as number })).sort((a, b) => b.count - a.count)}>
                      <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" />
                      <XAxis dataKey="philosophy" tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} />
                      <YAxis tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} />
                      <Tooltip contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 12 }} />
                      <Bar dataKey="count" fill="#06b6d4" fillOpacity={0.7} radius={[4, 4, 0, 0]} name="Agents" />
                    </BarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            </div>

            {/* Monthly Stance Timeline */}
            <Card className="bg-card/50 border-border/50">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm font-medium">Agent Stance Over Time</CardTitle>
                <p className="text-[11px] text-muted-foreground">
                  How MiroFish agents shift between bullish, neutral, cautious, and bearish across the simulation
                </p>
              </CardHeader>
              <CardContent>
                <ResponsiveContainer width="100%" height={260}>
                  <BarChart data={(mirofishData as any).monthly_results.map((r: any) => ({
                    month: `M${r.month_index + 1}`,
                    bullish: r.stats.stance_distribution.bullish || 0,
                    neutral: r.stats.stance_distribution.neutral || 0,
                    cautious: r.stats.stance_distribution.cautious || 0,
                    bearish: r.stats.stance_distribution.bearish || 0,
                  }))}>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" />
                    <XAxis dataKey="month" tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} />
                    <YAxis tick={{ fontSize: 11, fill: "hsl(215 15% 55%)" }} />
                    <Tooltip contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="bullish" stackId="a" fill="#22c55e" name="Bullish" />
                    <Bar dataKey="neutral" stackId="a" fill="#64748b" name="Neutral" />
                    <Bar dataKey="cautious" stackId="a" fill="#f59e0b" name="Cautious" />
                    <Bar dataKey="bearish" stackId="a" fill="#ef4444" name="Bearish" />
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            {/* Sample Personas */}
            <Card className="bg-card/50 border-border/50">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm font-medium">LLM-Generated Investor Personas</CardTitle>
                <p className="text-[11px] text-muted-foreground">
                  Each persona is generated by Claude from real Census demographics — unique personality, biases, and trading psychology
                </p>
              </CardHeader>
              <CardContent className="p-0">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-0">
                  {(mirofishData as any).sample_personas.slice(0, 10).map((p: any, i: number) => (
                    <div key={i} className="p-4 border-b border-r border-border/30 hover:bg-secondary/20 transition-colors">
                      <div className="flex items-start justify-between mb-2">
                        <div>
                          <p className="text-sm font-medium">{p.name}</p>
                          <p className="text-[11px] text-muted-foreground">{p.town}, {p.state} · Age {p.age}</p>
                        </div>
                        <div className="flex gap-1">
                          <Badge variant="outline" className={`text-[10px] ${
                            p.risk_profile === 'aggressive' ? 'border-red-500/30 text-red-400' :
                            p.risk_profile === 'conservative' ? 'border-blue-500/30 text-blue-400' :
                            'border-amber-500/30 text-amber-400'
                          }`}>
                            {p.risk_profile}
                          </Badge>
                          <Badge variant="outline" className="text-[10px] border-purple-500/30 text-purple-400">
                            {p.social_pattern}
                          </Badge>
                        </div>
                      </div>
                      <p className="text-xs text-muted-foreground mb-2">{p.backstory}</p>
                      <div className="space-y-1">
                        <p className="text-[11px]"><span className="text-muted-foreground">Philosophy:</span> {p.philosophy}</p>
                        <p className="text-[11px]"><span className="text-muted-foreground">Crisis:</span> {p.crisis_behavior}</p>
                        <p className="text-[11px]"><span className="text-muted-foreground">Bias:</span> {p.unique_bias}</p>
                        {p.panic_trigger && <p className="text-[11px] text-red-400/80">Panic: {p.panic_trigger}</p>}
                        {p.fomo_trigger && <p className="text-[11px] text-emerald-400/80">FOMO: {p.fomo_trigger}</p>}
                      </div>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>

            {/* Sample Trading Decisions */}
            <Card className="bg-card/50 border-border/50">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm font-medium">Sample LLM Trading Decisions</CardTitle>
                <p className="text-[11px] text-muted-foreground">
                  How individual personas reasoned about market conditions at key time points
                </p>
              </CardHeader>
              <CardContent className="p-0">
                <div className="overflow-auto max-h-[350px]">
                  <table className="w-full text-xs">
                    <thead className="sticky top-0 bg-card">
                      <tr className="border-b border-border/50">
                        <th className="text-left p-2 pl-4 font-medium text-muted-foreground">Month</th>
                        <th className="text-left p-2 font-medium text-muted-foreground">Persona</th>
                        <th className="text-left p-2 font-medium text-muted-foreground">Town</th>
                        <th className="text-left p-2 font-medium text-muted-foreground">Stance</th>
                        <th className="text-left p-2 pr-4 font-medium text-muted-foreground">Reasoning</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(mirofishData as any).monthly_results.flatMap((r: any) =>
                        (r.sample_decisions || []).slice(0, 5).map((d: any, i: number) => (
                          <tr key={`${r.month_index}-${i}`} className="border-b border-border/30 hover:bg-secondary/30 transition-colors">
                            <td className="p-2 pl-4 text-muted-foreground">M{r.month_index + 1}</td>
                            <td className="p-2 font-medium">{d.persona}</td>
                            <td className="p-2 text-muted-foreground">{d.town}, {d.state}</td>
                            <td className="p-2">
                              <Badge variant="outline" className={`text-[10px] ${
                                d.stance === 'bullish' ? 'border-emerald-500/30 text-emerald-400' :
                                d.stance === 'bearish' ? 'border-red-500/30 text-red-400' :
                                d.stance === 'cautious' ? 'border-amber-500/30 text-amber-400' :
                                'border-slate-500/30 text-slate-400'
                              }`}>
                                {d.stance}
                              </Badge>
                            </td>
                            <td className="p-2 pr-4 text-muted-foreground max-w-[300px] truncate">{d.reasoning}</td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </CardContent>
            </Card>
          </TabsContent>
        </Tabs>

        {/* Footer */}
        <footer className="pt-4 pb-8 text-center">
          <p className="text-[11px] text-muted-foreground">
            Multi-Agent Stock Market Simulation · {formatNumber(data.metadata.n_agents)} Census-derived town agents ·
            {" "}{data.metadata.n_stocks} stocks · {data.metadata.period || `${formatMonthLabel(months[0])} — ${formatMonthLabel(months[months.length - 1])}`} · Seed: {data.metadata.simulation_seed}
          </p>
          <p className="text-[10px] text-muted-foreground/60 mt-1">
            Agent profiles derived from U.S. Census Bureau ACS 5-Year Estimates (2022). This is a simulation, not financial advice.
          </p>
        </footer>
      </main>
    </div>
  );
}
