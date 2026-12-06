import React, { useEffect, useMemo, useRef, useState } from "react";
import { Area, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api.js";
import GridMap from "../components/GridMap.jsx";
import { Card, Select } from "../components/ui.jsx";
import { MAIN_MODELS, MODEL_COLOR, fmt, label, shortTime } from "../utils.js";

const VIEWS = [
  { value: "pred", label: "Dự báo" },
  { value: "actual", label: "Thực tế" },
  { value: "error", label: "Sai số (dự báo − thực tế)" },
];

export default function DemandMap({ meta }) {
  const models = meta.models.map((m) => m.id);
  const [model, setModel] = useState(models.includes("hybrid_residual") ? "hybrid_residual" : models[0]);
  const [h, setH] = useState(1);
  const [view, setView] = useState("pred");
  const [i, setI] = useState(17 * 2 + 7 * 48);          // a Thursday 17:30 in the test week
  const [res, setRes] = useState(null);
  const [cell, setCell] = useState(null);
  const [series, setSeries] = useState(null);
  const [playing, setPlaying] = useState(false);
  const timer = useRef(null);

  useEffect(() => { api.demand({ model, h, i }).then(setRes); }, [model, h, i]);
  useEffect(() => {
    if (!playing) return clearInterval(timer.current);
    timer.current = setInterval(() => setI((x) => (res && x + 1 >= res.n_origins ? 0 : x + 1)), 700);
    return () => clearInterval(timer.current);
  }, [playing, res]);

  useEffect(() => {
    if (cell == null || !res) return;
    const cmp = MAIN_MODELS.filter((m) => models.includes(m) && ["xgboost", "cnn_lstm", model].includes(m));
    api.series(cell, { models: [...new Set(cmp)].join(","), h, start: res.origin.slice(0, 10), days: 3 }).then(setSeries);
  }, [cell, model, h, res?.origin?.slice(0, 10)]);

  const values = useMemo(() => {
    if (!res) return {};
    return Object.fromEntries(res.cells.map((c) => [c.cell, view === "pred" ? c.pred : view === "actual" ? c.actual : c.error]));
  }, [res, view]);
  const extra = useMemo(() => (res ? Object.fromEntries(res.cells.map((c) =>
    [c.cell, `thực tế ${c.actual} · dự báo ${fmt(c.pred)} [${fmt(c.lower, 1)}–${fmt(c.upper, 1)}]`])) : {}), [res]);
  const maxDemand = res ? Math.max(4, ...res.cells.map((c) => Math.max(c.actual, c.pred))) : 10;

  const chart = series ? series.targets.map((t, k) => {
    const row = { t: shortTime(t), actual: series.actual[k] };
    for (const [m, v] of Object.entries(series.models)) { row[m] = v.pred[k]; if (m === model) row.band = [v.lower[k], v.upper[k]]; }
    return row;
  }) : [];

  return (
    <div className="page">
      <Card title="Bản đồ nhu cầu taxi theo không gian – thời gian (tháng 6/2016)"
            subtitle="Chọn thời điểm, mô hình và tầm dự báo; bấm vào một ô để xem chuỗi thời gian"
            right={
              <div className="controls">
                <Select label="Mô hình" value={model} onChange={setModel} options={models.map((m) => ({ value: m, label: label(m) }))} />
                <Select label="Tầm dự báo" value={h} onChange={(v) => setH(Number(v))}
                        options={[1, 2, 3, 4].map((x) => ({ value: x, label: `+${x * meta.slot_minutes} phút` }))} />
                <Select label="Hiển thị" value={view} onChange={setView} options={VIEWS} />
              </div>
            }>
        <div className="slider-row">
          <button onClick={() => setPlaying((p) => !p)}>{playing ? "⏸ Dừng" : "▶ Phát"}</button>
          <input type="range" min={0} max={(res?.n_origins || 1) - 1} value={i} onChange={(e) => setI(Number(e.target.value))} />
          <div className="time-label">
            {res && <>Thời điểm hiện tại <b>{shortTime(res.origin)}</b> → dự báo cho <b>{shortTime(res.target)}</b></>}
          </div>
        </div>
        <div className="map-layout">
          <GridMap geojson={meta.geojson} values={values} mode={view === "error" ? "div" : "seq"}
                   max={view === "error" ? Math.max(3, maxDemand / 3) : maxDemand} selected={cell} onSelect={setCell}
                   valueLabel={view === "error" ? "sai số (chuyến)" : "lượt đón / 30 phút"} extra={extra} />
          <div className="side">
            {res && (
              <table className="table compact">
                <tbody>
                  <tr><td>Tổng thực tế (36 ô)</td><td><b>{res.total_actual}</b></td></tr>
                  <tr><td>Tổng dự báo</td><td><b>{fmt(res.total_pred, 1)}</b></td></tr>
                  <tr><td>MAE tại thời điểm này</td><td>{fmt(res.mae, 3)}</td></tr>
                </tbody>
              </table>
            )}
            <h4>Top 8 ô nhu cầu dự báo cao nhất</h4>
            <table className="table compact">
              <thead><tr><th>Ô</th><th>Dự báo</th><th>Thực tế</th></tr></thead>
              <tbody>
                {res && [...res.cells].sort((a, b) => b.pred - a.pred).slice(0, 8).map((c) => (
                  <tr key={c.cell} className={c.cell === cell ? "best" : ""} onClick={() => setCell(c.cell)} style={{ cursor: "pointer" }}>
                    <td>{c.cell}</td><td>{fmt(c.pred, 1)}</td><td>{c.actual}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </Card>

      {cell != null && series && (
        <Card title={`Ô ${cell}: thực tế và dự báo (+${h * meta.slot_minutes} phút), 3 ngày`}
              subtitle={`Vùng tô: khoảng dự báo 80% của ${label(model)} (từ phân phối sai số trên tập validation)`}>
          <ResponsiveContainer width="100%" height={300}>
            <ComposedChart data={chart}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.4} />
              <XAxis dataKey="t" minTickGap={50} tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v) => (Array.isArray(v) ? v.map((x) => fmt(x, 1)).join("–") : fmt(v, 2))} />
              <Legend />
              <Area isAnimationActive={false} dataKey="band" name="khoảng 80%" fill={MODEL_COLOR[model]} fillOpacity={0.15} stroke="none" />
              <Line isAnimationActive={false} dataKey="actual" name="Thực tế" stroke="#000" dot={false} strokeWidth={1.5} />
              {Object.keys(series.models).map((m) => (
                <Line isAnimationActive={false} key={m} dataKey={m} name={`${label(m)} (MAE ${fmt(series.models[m].mae, 2)})`} stroke={MODEL_COLOR[m]}
                      dot={false} strokeWidth={m === model ? 2 : 1.2} />
              ))}
            </ComposedChart>
          </ResponsiveContainer>
        </Card>
      )}
    </div>
  );
}
