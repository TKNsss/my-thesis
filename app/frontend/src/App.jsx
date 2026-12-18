import React, { useEffect, useState } from "react";
import { api } from "./api.js";
import { Loading } from "./components/ui.jsx";
import Overview from "./pages/Overview.jsx";
import Analysis from "./pages/Analysis.jsx";
import DemandMap from "./pages/DemandMap.jsx";
import Comparison from "./pages/Comparison.jsx";
import Forecast from "./pages/Forecast.jsx";
import Simulation from "./pages/Simulation.jsx";

const TABS = [
  { id: "overview", label: "Tổng quan", el: Overview },
  { id: "analysis", label: "Phân tích dữ liệu", el: Analysis },
  { id: "map", label: "Bản đồ nhu cầu", el: DemandMap },
  { id: "compare", label: "So sánh mô hình", el: Comparison },
  { id: "forecast", label: "Dự báo", el: Forecast },
  { id: "simulation", label: "Mô phỏng", el: Simulation },
];

export default function App() {
  const [tab, setTab] = useState(() => window.location.hash.slice(1) || "overview");
  const [meta, setMeta] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([api.meta(), api.metrics()]).then(([m, k]) => { setMeta(m); setMetrics(k); }).catch((e) => setError(e.message));
  }, []);
  useEffect(() => { window.location.hash = tab; }, [tab]);

  const Page = (TABS.find((t) => t.id === tab) || TABS[0]).el;
  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo">🚕</span>
          <div>
            <div className="title">Dự báo nhu cầu taxi theo không gian – thời gian</div>
            <div className="subtitle">XGBoost · CNN-LSTM · Mô hình lai — dữ liệu NYC 2016</div>
          </div>
        </div>
        <nav>
          {TABS.map((t) => (
            <button key={t.id} className={t.id === tab ? "active" : ""} onClick={() => setTab(t.id)}>{t.label}</button>
          ))}
        </nav>
      </header>
      <main>{meta && metrics ? <Page meta={meta} metrics={metrics} goto={setTab} /> : <Loading error={error} />}</main>
      <footer>Đồ án tốt nghiệp · Ứng dụng XGBoost và CNN-LSTM dự báo nhu cầu taxi · Dữ liệu: Kaggle NYC Taxi Trip Duration</footer>
    </div>
  );
}
