import type { Express } from "express";
import { createServer, type Server } from "http";
import { storage } from "./storage";
import { execSync } from "child_process";
import * as fs from "fs";
import * as path from "path";

const DATA_DIR = path.resolve(__dirname, "../../simulation/data");
const ENGINE_DIR = path.resolve(__dirname, "../../simulation/mirofish");

export async function registerRoutes(
  httpServer: Server,
  app: Express
): Promise<Server> {

  // Generate thesis for any ticker
  app.get("/api/thesis/:ticker", async (req, res) => {
    const ticker = req.params.ticker.toUpperCase();
    
    // Check if we already have a cached thesis
    const cachedPath = path.join(DATA_DIR, `thesis_${ticker}.json`);
    if (fs.existsSync(cachedPath)) {
      try {
        const data = JSON.parse(fs.readFileSync(cachedPath, "utf-8"));
        return res.json(data);
      } catch (e) {
        // Fall through to generate
      }
    }
    
    // Generate on demand
    try {
      execSync(
        `cd ${ENGINE_DIR} && python3 thesis_engine.py ${ticker}`,
        { timeout: 30000, stdio: "pipe" }
      );
      
      if (fs.existsSync(cachedPath)) {
        const data = JSON.parse(fs.readFileSync(cachedPath, "utf-8"));
        return res.json(data);
      } else {
        return res.status(404).json({ error: `Could not generate thesis for ${ticker}` });
      }
    } catch (err: any) {
      return res.status(500).json({ error: `Failed to generate thesis: ${err.message?.substring(0, 200)}` });
    }
  });

  // List all available tickers from the stock universe
  app.get("/api/tickers", async (_req, res) => {
    try {
      const universePath = path.join(DATA_DIR, "sp500_stock_universe.json");
      const stocks = JSON.parse(fs.readFileSync(universePath, "utf-8"));
      const tickers = stocks.map((s: any) => ({ ticker: s.ticker, name: s.name, sector: s.sector }));
      return res.json(tickers);
    } catch (err) {
      return res.status(500).json({ error: "Failed to load tickers" });
    }
  });

  // Get top picks from simulation
  app.get("/api/top-picks", async (_req, res) => {
    try {
      const simPath = path.join(__dirname, "../client/src/data/simulation_results.json");
      if (!fs.existsSync(simPath)) {
        return res.status(404).json({ error: "Simulation data not found" });
      }
      const sim = JSON.parse(fs.readFileSync(simPath, "utf-8"));
      const stocks = sim.stocks || [];
      
      // Top 20 gainers (long candidates)
      const sorted = [...stocks].sort((a: any, b: any) => b.total_return - a.total_return);
      const topLongs = sorted.slice(0, 20).map((s: any) => ({
        ticker: s.ticker, name: s.name, sector: s.sector,
        total_return: s.total_return, sharpe: s.sharpe_ratio,
        direction: "long"
      }));
      
      // Top 20 decliners (short candidates)
      const topShorts = sorted.slice(-20).reverse().map((s: any) => ({
        ticker: s.ticker, name: s.name, sector: s.sector,
        total_return: s.total_return, sharpe: s.sharpe_ratio,
        direction: "short"
      }));
      
      return res.json({ longs: topLongs, shorts: topShorts });
    } catch (err) {
      return res.status(500).json({ error: "Failed to load top picks" });
    }
  });

  return httpServer;
}
