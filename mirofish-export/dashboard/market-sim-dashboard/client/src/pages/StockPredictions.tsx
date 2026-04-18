import { useState, useMemo } from "react";
import simData from "../data/simulation_results.json";
import outlookData from "../data/stock_outlooks.json";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import {
  AreaChart, Area, LineChart, Line, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine, Cell
} from "recharts";
import { ArrowLeft, TrendingUp, TrendingDown, Activity, Target, Shield, Zap } from "lucide-react";
import { Link } from "wouter";

const data = simData as any;

const SECTOR_COLORS: Record<string, string> = {
  "Technology": "#0ea5e9", "Financials": "#22c55e", "Health Care": "#f43f5e",
  "Consumer Discretionary": "#f59e0b", "Industrials": "#8b5cf6", "Energy": "#ef4444",
  "Consumer Staples": "#06b6d4", "Utilities": "#64748b", "Real Estate": "#d946ef",
  "Materials": "#f97316", "Communication Services": "#14b8a6"
};

const CAP_LABELS: Record<string, string> = {
  "mega": "Mega Cap", "large": "Large Cap", "mid": "Mid Cap", "small": "Small Cap"
};

function getRating(stock: any) {
  const ret = stock.total_return;
  const sharpe = stock.sharpe_ratio;
  const dd = Math.abs(stock.max_drawdown);
  
  if (ret > 150 && sharpe > 2) return { label: "Strong Buy", color: "text-emerald-400", bg: "bg-emerald-500/10 border-emerald-500/30" };
  if (ret > 80 && sharpe > 1.5) return { label: "Buy", color: "text-emerald-400", bg: "bg-emerald-500/10 border-emerald-500/30" };
  if (ret > 40) return { label: "Moderate Buy", color: "text-sky-400", bg: "bg-sky-500/10 border-sky-500/30" };
  if (ret > 20) return { label: "Hold", color: "text-amber-400", bg: "bg-amber-500/10 border-amber-500/30" };
  if (ret > 0) return { label: "Weak Hold", color: "text-amber-400", bg: "bg-amber-500/10 border-amber-500/30" };
  return { label: "Underperform", color: "text-red-400", bg: "bg-red-500/10 border-red-500/30" };
}

function getOutlook(stock: any) {
  const ret = stock.annualized_return;
  const vol = stock.annualized_volatility;
  const dd = Math.abs(stock.max_drawdown);
  
  const parts = [];
  
  if (ret > 20) parts.push("Strong growth trajectory driven by aggressive agent demand in tech-forward regions.");
  else if (ret > 12) parts.push("Above-market growth supported by balanced agent allocation across regions.");
  else if (ret > 6) parts.push("Moderate growth tracking broad market performance.");
  else parts.push("Below-market growth as conservative agents favor defensive positioning.");
  
  if (vol > 10) parts.push(`High volatility (${vol.toFixed(1)}% ann.) reflects concentrated positioning by momentum-driven agents.`);
  else if (vol > 5) parts.push(`Moderate volatility (${vol.toFixed(1)}% ann.) with diversified agent interest.`);
  else parts.push(`Low volatility (${vol.toFixed(1)}% ann.) as the stock attracts stability-seeking agents.`);
  
  if (dd > 15) parts.push(`Max drawdown of ${dd.toFixed(1)}% during the Year 3 bear market as risk-off agents rotated out.`);
  else if (dd > 8) parts.push(`Contained drawdown of ${dd.toFixed(1)}% suggests resilient demand even during corrections.`);
  else parts.push(`Minimal drawdown of ${dd.toFixed(1)}% — strong defensive characteristics valued by conservative agents.`);
  
  return parts.join(" ");
}

function getSectorOutlook(sector: string, sectorData: any) {
  if (!sectorData) return "";
  const avg = sectorData.avg_return;
  if (avg > 100) return "Top-performing sector. Western and Northeastern tech-biased agents drove outsized demand.";
  if (avg > 60) return "Above-average sector performance. Balanced demand across all regions.";
  if (avg > 40) return "In-line with market average. Moderate agent interest.";
  return "Below-market performance. Conservative agents allocated here for stability, limiting upside.";
}

function StockCard({ stock, rank }: { stock: any; rank: number }) {
  const rating = getRating(stock);
  const sectorColor = SECTOR_COLORS[stock.sector] || "#6b7280";
  
  const priceData = data.months.map((m: string, i: number) => ({
    month: m.substring(2),
    price: stock.prices[i]
  }));
  
  // Monthly returns for the bar chart
  const monthlyReturns = stock.prices.slice(1).map((p: number, i: number) => ({
    month: data.months[i + 1]?.substring(2) || "",
    return: ((p / stock.prices[i]) - 1) * 100
  }));
  
  return (
    <Card className="bg-card/50 border-border/50" id={`stock-${stock.ticker}`}>
      <CardContent className="p-5">
        {/* Header */}
        <div className="flex items-start justify-between mb-4">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <span className="text-xs text-muted-foreground">#{rank}</span>
              <h2 className="text-lg font-bold tracking-tight">{stock.ticker}</h2>
              <span className="text-sm text-muted-foreground">{stock.name}</span>
            </div>
            <div className="flex items-center gap-2">
              <Badge variant="outline" className="text-[10px]" style={{ borderColor: sectorColor + "50", color: sectorColor }}>
                {stock.sector}
              </Badge>
              <Badge variant="outline" className="text-[10px] border-border/50 text-muted-foreground">
                {CAP_LABELS[stock.mkt_cap] || stock.mkt_cap}
              </Badge>
              <Badge variant="outline" className={`text-[10px] ${rating.bg}`}>
                <span className={rating.color}>{rating.label}</span>
              </Badge>
            </div>
          </div>
          <div className="text-right">
            <p className={`text-2xl font-bold ${stock.total_return >= 0 ? "text-emerald-400" : "text-red-400"}`}>
              {stock.total_return >= 0 ? "+" : ""}{stock.total_return}%
            </p>
            <p className="text-xs text-muted-foreground">5-year total return</p>
          </div>
        </div>

        {/* Key Metrics Row */}
        <div className="grid grid-cols-6 gap-3 mb-4">
          <div className="bg-secondary/30 rounded-lg p-2.5">
            <p className="text-[10px] text-muted-foreground">Start Price</p>
            <p className="text-sm font-semibold">${stock.start_price.toLocaleString()}</p>
          </div>
          <div className="bg-secondary/30 rounded-lg p-2.5">
            <p className="text-[10px] text-muted-foreground">End Price</p>
            <p className="text-sm font-semibold">${stock.end_price.toLocaleString()}</p>
          </div>
          <div className="bg-secondary/30 rounded-lg p-2.5">
            <p className="text-[10px] text-muted-foreground">Ann. Return</p>
            <p className={`text-sm font-semibold ${stock.annualized_return >= 0 ? "text-emerald-400" : "text-red-400"}`}>{stock.annualized_return >= 0 ? "+" : ""}{stock.annualized_return}%</p>
          </div>
          <div className="bg-secondary/30 rounded-lg p-2.5">
            <p className="text-[10px] text-muted-foreground">Ann. Volatility</p>
            <p className="text-sm font-semibold">{stock.annualized_volatility}%</p>
          </div>
          <div className="bg-secondary/30 rounded-lg p-2.5">
            <p className="text-[10px] text-muted-foreground">Sharpe Ratio</p>
            <p className="text-sm font-semibold">{stock.sharpe_ratio}</p>
          </div>
          <div className="bg-secondary/30 rounded-lg p-2.5">
            <p className="text-[10px] text-muted-foreground">Max Drawdown</p>
            <p className="text-sm font-semibold text-red-400">{stock.max_drawdown}%</p>
          </div>
        </div>

        {/* Charts Row */}
        <div className="grid grid-cols-3 gap-4 mb-4">
          {/* Price chart */}
          <div className="col-span-2">
            <p className="text-[11px] text-muted-foreground mb-1">Predicted Price Path (2026-2031)</p>
            <ResponsiveContainer width="100%" height={160}>
              <AreaChart data={priceData}>
                <defs>
                  <linearGradient id={`grad-${stock.ticker}`} x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={sectorColor} stopOpacity={0.3} />
                    <stop offset="100%" stopColor={sectorColor} stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" />
                <XAxis dataKey="month" tick={{ fontSize: 9, fill: "hsl(215 15% 55%)" }} interval={9} />
                <YAxis tick={{ fontSize: 9, fill: "hsl(215 15% 55%)" }} tickFormatter={v => `$${v}`} width={50} />
                <Tooltip contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 11 }} formatter={(v: number) => [`$${v.toFixed(2)}`, "Price"]} />
                <Area type="monotone" dataKey="price" stroke={sectorColor} strokeWidth={2} fill={`url(#grad-${stock.ticker})`} />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          {/* Monthly returns */}
          <div>
            <p className="text-[11px] text-muted-foreground mb-1">Monthly Returns</p>
            <ResponsiveContainer width="100%" height={160}>
              <BarChart data={monthlyReturns}>
                <CartesianGrid strokeDasharray="3 3" stroke="hsl(222 25% 16%)" />
                <XAxis dataKey="month" tick={false} />
                <YAxis tick={{ fontSize: 9, fill: "hsl(215 15% 55%)" }} tickFormatter={v => `${v}%`} width={35} />
                <Tooltip contentStyle={{ background: "hsl(222 40% 10%)", border: "1px solid hsl(222 25% 18%)", borderRadius: 8, fontSize: 11 }} formatter={(v: number) => [`${v.toFixed(2)}%`, "Return"]} />
                <ReferenceLine y={0} stroke="hsl(215 15% 35%)" />
                <Bar dataKey="return" radius={[2, 2, 0, 0]}>
                  {monthlyReturns.map((_: any, i: number) => (
                    <Cell key={i} fill={monthlyReturns[i]?.return >= 0 ? "#22c55e" : "#ef4444"} fillOpacity={0.6} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* AI Outlook */}
        <div className="bg-secondary/20 rounded-lg p-3 border border-border/30">
          <div className="flex items-center gap-1.5 mb-1.5">
            <Zap className="h-3 w-3 text-purple-400" />
            <p className="text-[11px] font-medium text-purple-400">MiroFish AI Outlook — {stock.ticker}</p>
          </div>
          <p className="text-xs text-muted-foreground leading-relaxed">
            {(outlookData as any)[stock.ticker] || getOutlook(stock)}
          </p>
        </div>
      </CardContent>
    </Card>
  );
}

export default function StockPredictions() {
  const [sortBy, setSortBy] = useState("return");
  const [sectorFilter, setSectorFilter] = useState("all");
  const [search, setSearch] = useState("");

  const sectors = [...new Set(data.stocks.map((s: any) => s.sector))].sort() as string[];

  const filteredStocks = useMemo(() => {
    let stocks = [...data.stocks];
    
    if (sectorFilter !== "all") {
      stocks = stocks.filter((s: any) => s.sector === sectorFilter);
    }
    
    if (search) {
      const q = search.toLowerCase();
      stocks = stocks.filter((s: any) =>
        s.ticker.toLowerCase().includes(q) || s.name.toLowerCase().includes(q)
      );
    }
    
    if (sortBy === "return") stocks.sort((a: any, b: any) => b.total_return - a.total_return);
    else if (sortBy === "sharpe") stocks.sort((a: any, b: any) => b.sharpe_ratio - a.sharpe_ratio);
    else if (sortBy === "volatility") stocks.sort((a: any, b: any) => a.annualized_volatility - b.annualized_volatility);
    else if (sortBy === "drawdown") stocks.sort((a: any, b: any) => b.max_drawdown - a.max_drawdown);
    else if (sortBy === "alpha") stocks.sort((a: any, b: any) => a.ticker.localeCompare(b.ticker));
    
    return stocks;
  }, [sortBy, sectorFilter, search]);

  // Sector summary
  const sectorSummary = useMemo(() => {
    const summary: Record<string, { count: number; avgReturn: number; bestTicker: string; bestReturn: number }> = {};
    for (const s of data.stocks) {
      if (!summary[s.sector]) summary[s.sector] = { count: 0, avgReturn: 0, bestTicker: "", bestReturn: -Infinity };
      summary[s.sector].count++;
      summary[s.sector].avgReturn += s.total_return;
      if (s.total_return > summary[s.sector].bestReturn) {
        summary[s.sector].bestReturn = s.total_return;
        summary[s.sector].bestTicker = s.ticker;
      }
    }
    for (const s of Object.values(summary)) s.avgReturn /= s.count;
    return summary;
  }, []);

  return (
    <div className="min-h-screen bg-background">
      <header className="border-b border-border/50 bg-card/30 backdrop-blur sticky top-0 z-50">
        <div className="max-w-[1440px] mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <Link href="/">
              <button className="p-1.5 rounded-lg hover:bg-secondary/50 transition-colors" data-testid="back-btn">
                <ArrowLeft className="h-4 w-4 text-muted-foreground" />
              </button>
            </Link>
            <div>
              <h1 className="text-sm font-semibold tracking-tight">Stock Prediction Breakdown</h1>
              <p className="text-[11px] text-muted-foreground">
                AI-predicted 5-year outlook for all {data.stocks.length} stocks — powered by 500 MiroFish persona agents
              </p>
            </div>
          </div>
          <Badge variant="outline" className="text-[11px] border-purple-500/30 text-purple-400">
            MiroFish v3
          </Badge>
        </div>
      </header>

      <main className="max-w-[1440px] mx-auto px-4 py-5 space-y-5">
        {/* Controls */}
        <div className="flex flex-wrap items-center gap-3">
          <input
            type="text"
            placeholder="Search ticker or name..."
            value={search}
            onChange={e => setSearch(e.target.value)}
            className="h-8 px-3 text-xs bg-card/50 border border-border/50 rounded-md w-[200px] focus:outline-none focus:ring-1 focus:ring-primary"
            data-testid="search-input"
          />
          <Select value={sectorFilter} onValueChange={setSectorFilter}>
            <SelectTrigger className="w-[180px] h-8 text-xs"><SelectValue placeholder="All Sectors" /></SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All Sectors ({data.stocks.length})</SelectItem>
              {sectors.map(s => (
                <SelectItem key={s} value={s}>{s} ({sectorSummary[s]?.count || 0})</SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Select value={sortBy} onValueChange={setSortBy}>
            <SelectTrigger className="w-[160px] h-8 text-xs"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="return">Sort: Highest Return</SelectItem>
              <SelectItem value="sharpe">Sort: Best Sharpe</SelectItem>
              <SelectItem value="volatility">Sort: Lowest Vol</SelectItem>
              <SelectItem value="drawdown">Sort: Smallest DD</SelectItem>
              <SelectItem value="alpha">Sort: A-Z</SelectItem>
            </SelectContent>
          </Select>
          <p className="text-xs text-muted-foreground ml-auto">
            Showing {filteredStocks.length} of {data.stocks.length} stocks
          </p>
        </div>

        {/* Sector Overview */}
        <Card className="bg-card/50 border-border/50">
          <CardContent className="p-4">
            <p className="text-xs font-medium mb-3">Sector Predictions Overview</p>
            <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-2">
              {Object.entries(sectorSummary)
                .sort((a, b) => b[1].avgReturn - a[1].avgReturn)
                .map(([sector, info]) => (
                  <button
                    key={sector}
                    onClick={() => setSectorFilter(sectorFilter === sector ? "all" : sector)}
                    className={`text-left p-2.5 rounded-lg border transition-colors ${
                      sectorFilter === sector ? "bg-primary/10 border-primary/30" : "bg-secondary/20 border-border/30 hover:bg-secondary/40"
                    }`}
                  >
                    <div className="flex items-center gap-1.5 mb-1">
                      <span className="w-2 h-2 rounded-full" style={{ backgroundColor: SECTOR_COLORS[sector] }} />
                      <span className="text-[10px] text-muted-foreground truncate">{sector}</span>
                    </div>
                    <p className={`text-sm font-bold ${info.avgReturn >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                      +{info.avgReturn.toFixed(0)}%
                    </p>
                    <p className="text-[10px] text-muted-foreground">Best: {info.bestTicker} +{info.bestReturn.toFixed(0)}%</p>
                  </button>
                ))}
            </div>
          </CardContent>
        </Card>

        {/* Stock Cards */}
        <div className="space-y-4">
          {filteredStocks.map((stock: any, i: number) => (
            <StockCard key={stock.ticker} stock={stock} rank={i + 1} />
          ))}
        </div>

        <footer className="pt-4 pb-8 text-center">
          <p className="text-[10px] text-muted-foreground">
            Predictions generated by 500 MiroFish persona agents. This is a simulation, not financial advice.
          </p>
        </footer>
      </main>
    </div>
  );
}
