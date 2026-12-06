import React, { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import GridMap from "../components/GridMap.jsx";
import { Card, Select } from "../components/ui.jsx";
import { MAIN_MODELS, MODEL_COLOR, fmt, label } from "../utils.js";

function pivot(rows, x, metric, models) {
  const by = {};
  for (const r of rows) {
    if (!models.includes(r.model)) continue;
    by[r[x]] = by[r[x]] || { [x]: r[x] };
    by[r[x]][r.model] = r[metric];
  }
  return Object.values(by);
}

export default function Comparison({ meta, metrics }) {
  const [metric, setMetric] = useState("MAE");
  const all = metrics.overall.map((r) => r.model);
  const main = MAIN_MODELS.filter((m) => all.includes(m));
  const [cellModel, setCellModel] = useState(main.includes("hybrid_residual") ? "hybrid_residual" : main[0]);
  const floor = metrics.noise_floor?.[0]?.poisson_noise_floor_MAE;
  const overall = [...metrics.overall].sort((a, b) => a[metric] - b[metric]);
  const byH = pivot(metrics.by_horizon, "minutes", metric, main);
  const byHour = pivot(metrics.by_hour, "hour", metric === "R2" || metric === "MAPE" ? "MAE" : metric, main);
  const cellWape = useMemo(() => Object.fromEntries(metrics.by_cell.filter((r) => r.model === cellModel).map((r) => [r.cell, r.WAPE])), [metrics, cellModel]);
  const lc = metrics.learning_curves || {};

  return (
    <div className="page">
      <Card title="Bảng so sánh tổng thể — tập kiểm thử tháng 6/2016"
            subtitle="Đơn vị: số chuyến / ô / 30 phút, trên 36 ô hoạt động và 4 tầm dự báo (30–120 phút). MAPE chỉ tính khi thực tế ≥ 5."
            right={<Select value={metric} onChange={setMetric} options={["MAE", "RMSE", "WAPE", "MAPE", "R2"].map((m) => ({ value: m, label: m }))} />}>
        <table className="table">
          <thead><tr><th>Mô hình</th><th>MAE</th><th>RMSE</th><th>WAPE %</th><th>MAPE %</th><th>R²</th><th>Thời gian huấn luyện (s)</th></tr></thead>
          <tbody>
            {overall.map((r, i) => (
              <tr key={r.model} className={i === 0 && metric !== "R2" ? "best" : ""}>
                <td><span className="dot" style={{ background: MODEL_COLOR[r.model] }} />{label(r.model)}</td>
                <td>{fmt(r.MAE, 3)}</td><td>{fmt(r.RMSE, 3)}</td><td>{fmt(r.WAPE, 2)}</td><td>{fmt(r.MAPE, 2)}</td><td>{fmt(r.R2, 3)}</td>
                <td>{r.train_seconds ? fmt(r.train_seconds, 0) : "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {floor && (
          <p className="note">
            <b>Sàn nhiễu Poisson ≈ {fmt(floor, 3)}</b>: MAE mà ngay cả một mô hình biết chính xác tốc độ nhu cầu thật vẫn mắc phải,
            vì số chuyến trong mỗi ô 30 phút là ngẫu nhiên (trung bình ≈ 4 chuyến). Khoảng cách giữa mô hình và sàn này mới là phần có thể cải thiện.
          </p>
        )}
        <ResponsiveContainer width="100%" height={Math.max(220, overall.length * 32)}>
          <BarChart data={overall.map((r) => ({ name: label(r.model), value: r[metric], model: r.model }))} layout="vertical" margin={{ left: 160 }}>
            <CartesianGrid strokeDasharray="3 3" opacity={0.4} />
            <XAxis type="number" domain={["auto", "auto"]} tick={{ fontSize: 11 }} />
            <YAxis type="category" dataKey="name" tick={{ fontSize: 11 }} width={250} />
            <Tooltip formatter={(v) => fmt(v, 3)} />
            {metric === "MAE" && floor && <ReferenceLine x={floor} stroke="#000" strokeDasharray="4 4" label={{ value: "sàn nhiễu", fontSize: 11, position: "top" }} />}
            <Bar isAnimationActive={false} dataKey="value" name={metric}>
              {overall.map((r) => <Cell key={r.model} fill={MODEL_COLOR[r.model] || "#999"} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </Card>

      <div className="grid2">
        <Card title={`${metric} theo tầm dự báo`}>
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={byH}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.4} />
              <XAxis dataKey="minutes" tickFormatter={(v) => `${v}′`} /><YAxis domain={["auto", "auto"]} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v) => fmt(v, 3)} /><Legend />
              {main.map((m) => <Line isAnimationActive={false} key={m} dataKey={m} name={label(m)} stroke={MODEL_COLOR[m]} strokeWidth={2} />)}
            </LineChart>
          </ResponsiveContainer>
        </Card>
        <Card title="Sai số theo giờ trong ngày" subtitle="Giờ cao điểm có nhiều chuyến hơn nên sai số tuyệt đối lớn hơn">
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={byHour}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.4} />
              <XAxis dataKey="hour" /><YAxis tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v) => fmt(v, 3)} /><Legend />
              {main.map((m) => <Line isAnimationActive={false} key={m} dataKey={m} name={label(m)} stroke={MODEL_COLOR[m]} dot={false} strokeWidth={1.5} />)}
            </LineChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <div className="grid2">
        <Card title="WAPE (%) theo ô" subtitle="Ô ít chuyến có sai số tương đối cao hơn"
              right={<Select value={cellModel} onChange={setCellModel} options={main.map((m) => ({ value: m, label: label(m) }))} />}>
          <GridMap geojson={meta.geojson} values={cellWape} height={420} valueLabel="WAPE %" />
        </Card>
        <Card title="Mức độ quan trọng của đặc trưng (XGBoost, gain)" subtitle="Yếu tố nào quyết định nhu cầu taxi">
          <ResponsiveContainer width="100%" height={420}>
            <BarChart data={(metrics.feature_importance || []).slice(0, 15).map((f) => ({ ...f, pct: 100 * f.mean }))} layout="vertical" margin={{ left: 40 }}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.4} />
              <XAxis type="number" tick={{ fontSize: 11 }} unit="%" />
              <YAxis type="category" dataKey="feature" width={120} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v) => `${fmt(v, 1)}%`} />
              <Bar isAnimationActive={false} dataKey="pct" fill="#4C72B0" name="tỉ trọng gain" />
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>

      {metrics.dm_test?.length > 0 && (
        <Card title="Kiểm định ý nghĩa thống kê Diebold–Mariano (MAE)"
              subtitle="So sánh từng cặp mô hình trên cùng các thời điểm dự báo của tháng 6; phương sai Newey–West với cửa sổ 1 ngày. p < 0.05: chênh lệch có ý nghĩa.">
          <table className="table">
            <thead><tr><th>Mô hình A</th><th>Mô hình B</th><th>MAE A − B</th><th>Thống kê DM</th><th>p-value</th><th>Kết luận</th></tr></thead>
            <tbody>
              {metrics.dm_test.map((r) => {
                const sig = r.p_value < 0.05;
                const better = r.MAE_a_minus_b < 0 ? r.model_a : r.model_b;
                return (
                  <tr key={`${r.model_a}-${r.model_b}`}>
                    <td>{label(r.model_a)}</td><td>{label(r.model_b)}</td>
                    <td>{fmt(r.MAE_a_minus_b, 4)}</td><td>{fmt(r.DM_stat, 2)}</td>
                    <td>{r.p_value < 1e-4 ? "< 0.0001" : fmt(r.p_value, 4)}</td>
                    <td>{sig ? <b>{label(better)} tốt hơn</b> : "không khác biệt có ý nghĩa"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Card>
      )}

      {Object.keys(lc).length > 0 && (
        <div className="grid2">
          {Object.entries(lc).map(([m, h]) => (
            <Card key={m} title={`Đường cong huấn luyện — ${label(m)}`}
                  subtitle={`${h.n_params?.toLocaleString("vi-VN")} tham số · epoch tốt nhất ${h.best_epoch} · ${fmt(h.train_seconds, 0)} s`}>
              <ResponsiveContainer width="100%" height={240}>
                <LineChart data={h.val_mae.map((v, k) => ({ epoch: k, val_mae: v, train: h.train_loss[k], val: h.val_loss[k] }))}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.4} />
                  <XAxis dataKey="epoch" /><YAxis yAxisId="l" tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
                  <YAxis yAxisId="r" orientation="right" tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
                  <Tooltip formatter={(v) => fmt(v, 4)} /><Legend />
                  <Line isAnimationActive={false} yAxisId="l" dataKey="train" name="loss train" stroke="#4C72B0" dot={false} />
                  <Line isAnimationActive={false} yAxisId="l" dataKey="val" name="loss val" stroke="#DD8452" dot={false} />
                  <Line isAnimationActive={false} yAxisId="r" dataKey="val_mae" name="MAE val" stroke="#C44E52" dot={false} strokeDasharray="4 2" />
                </LineChart>
              </ResponsiveContainer>
            </Card>
          ))}
        </div>
      )}

      {metrics.optimizer_comparison && (
        <Card title="So sánh bộ tối ưu cho CNN-LSTM (tập validation)" subtitle="Cùng ngân sách 20 epoch cho mỗi bộ tối ưu; mô hình chính dùng AdamW (tối đa 60 epoch, dừng sớm)">
          <table className="table">
            <thead><tr><th>Optimizer</th><th>MAE val</th><th>Epoch tốt nhất</th><th>Thời gian (s)</th></tr></thead>
            <tbody>
              {metrics.optimizer_comparison.map((r) => (
                <tr key={r.optimizer}><td>{r.optimizer}</td><td>{fmt(r.val_mae, 4)}</td><td>{r.best_epoch}</td><td>{fmt(r.train_seconds, 0)}</td></tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
    </div>
  );
}
