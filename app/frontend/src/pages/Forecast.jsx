import React, { useEffect, useMemo, useState } from "react";
import { api } from "../api.js";
import GridMap from "../components/GridMap.jsx";
import { Card, Select } from "../components/ui.jsx";
import { fmt, label, shortTime } from "../utils.js";

export default function Forecast({ meta }) {
  const models = meta.models.map((m) => m.id);
  const [ts, setTs] = useState("2016-06-17T17:00");
  const [model, setModel] = useState(models.includes("hybrid_residual") ? "hybrid_residual" : models[0]);
  const [res, setRes] = useState(null);
  const [err, setErr] = useState(null);
  const [busy, setBusy] = useState(false);

  const run = () => {
    setBusy(true); setErr(null);
    api.forecast({ ts: ts.replace("T", " "), model, top_n: 10 })
      .then(setRes).catch((e) => setErr(e.message)).finally(() => setBusy(false));
  };

  useEffect(() => { run(); }, []);            // show one forecast as soon as the page opens

  const values = useMemo(() => {
    if (!res) return {};
    return Object.fromEntries(res.cells.map((c, j) => [c, res.pred.reduce((s, row) => s + row[j], 0)]));
  }, [res]);
  const totals = res ? res.targets.map((t, k) => ({
    t, pred: res.pred[k].reduce((a, b) => a + b, 0), actual: res.actual[k].reduce((a, b) => a + b, 0) })) : [];

  return (
    <div className="page">
      <Card title="Dự báo trực tiếp (chạy mô hình theo thời gian thực)"
            subtitle={`Chọn "thời điểm hiện tại" trong giai đoạn kiểm thử (${meta.test_range[0].slice(0, 10)} → ${meta.test_range[1].slice(0, 10)}). Hệ thống chỉ dùng dữ liệu đến thời điểm đó và dự báo 2 giờ tiếp theo cho từng ô.`}>
        <div className="controls">
          <label className="field"><span>Thời điểm hiện tại</span>
            <input type="datetime-local" step={1800} value={ts} min="2016-06-01T00:00" max="2016-06-30T21:30" onChange={(e) => setTs(e.target.value)} />
          </label>
          <Select label="Mô hình" value={model} onChange={setModel} options={models.map((m) => ({ value: m, label: label(m) }))} />
          <button className="primary" onClick={run} disabled={busy}>{busy ? "Đang dự báo…" : "Dự báo"}</button>
        </div>
        {err && <p className="error">Lỗi: {err}</p>}
      </Card>

      {res && (
        <div className="map-layout">
          <Card title={`Tổng nhu cầu dự báo 2 giờ tới từ ${shortTime(res.origin)}`}
                subtitle={`${label(res.model)} · thời gian suy luận ${fmt(res.latency_ms, 1)} ms`}>
            <GridMap geojson={meta.geojson} values={values} height={480} valueLabel="lượt đón dự báo (2 giờ)" />
          </Card>
          <div className="side">
            <Card title="Theo từng khung 30 phút">
              <table className="table compact">
                <thead><tr><th>Khung</th><th>Dự báo</th><th>Thực tế</th></tr></thead>
                <tbody>
                  {totals.map((r) => (
                    <tr key={r.t}><td>{shortTime(r.t).slice(11)}</td><td>{fmt(r.pred, 1)}</td><td>{r.actual}</td></tr>
                  ))}
                </tbody>
              </table>
            </Card>
            <Card title="Top 10 ô nên điều xe đến" subtitle="Xếp theo tổng dự báo 2 giờ tới">
              <table className="table compact">
                <thead><tr><th>#</th><th>Ô</th><th>Dự báo</th><th>Thực tế</th></tr></thead>
                <tbody>
                  {res.top_cells.map((c, i) => (
                    <tr key={c.cell}><td>{i + 1}</td><td>{c.cell}</td><td>{fmt(c.pred_next_2h, 1)}</td><td>{c.actual_next_2h}</td></tr>
                  ))}
                </tbody>
              </table>
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}
