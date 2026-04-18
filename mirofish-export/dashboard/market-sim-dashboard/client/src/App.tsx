import { Switch, Route, Router } from "wouter";
import { useHashLocation } from "wouter/use-hash-location";
import Dashboard from "./pages/Dashboard";
import StockPredictions from "./pages/StockPredictions";
import ThesisView from "./pages/ThesisView";

function App() {
  return (
    <Router hook={useHashLocation}>
      <Switch>
        <Route path="/" component={Dashboard} />
        <Route path="/predictions" component={StockPredictions} />
        <Route path="/thesis" component={ThesisView} />
        <Route>
          <div className="flex items-center justify-center min-h-screen">
            <p className="text-muted-foreground">Page not found</p>
          </div>
        </Route>
      </Switch>
    </Router>
  );
}

export default App;
