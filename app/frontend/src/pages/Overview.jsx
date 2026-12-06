import React, { useEffect, useState } from "react";
import { Area, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api.js";
import { Card, Kpi, Select } from "../components/ui.jsx";
import { fmt, fmtInt, label, shortTime } from "../utils.js";

export default function Overview({ meta, metrics, goto }) {
  const s = meta.summary;
  const c = meta.cleaning;
  const overall = [...metrics.overall].sort((a, b) => a.MAE - b.MAE);
  const best = overall[0];
  const hist = metrics.overall.find((r) => r.model === "hist_avg");
  const floor = metrics.noise_floor?.[0]?.poisson_noise_floor_MAE;
  const [model, setModel] = useState(best.model);
  const [tl, setTl] = useState(null);

  useEffect(() => { api.timeline({ model, h: 1 }).then(setTl); }, [model]);
  const data = tl ? tl.targets.map((t, i) => ({ t: shortTime(t), actual: tl.actual[i], pred: tl.pred[i] })) : [];

  return (
    <div className="page">
      <div className="kpis">
        <Kpi label="chuyến đi sau làm sạch" value={fmtInt(s.trips)} hint={`loại bỏ ${fmt(c.removed_pct, 1)}% bản ghi lỗi`} />
        <Kpi label="ngày dữ liệu" value={s.days} hint={`${s.start.slice(0, 10)} → ${s.end.slice(0, 10)}`} />
        <Kpi label="chuyến / ngày" value={fmtInt(s.trips_per_day)} hint="≈ 1% tổng số chuyến NYC" />
        <Kpi label="ô hoạt động / lưới 10×10" value={`${meta.n_active}/100`} hint={`${fmt(100 * meta.active_share_of_pickups, 1)}% lượt đón trong lưới`} />
        <Kpi label={`MAE tốt nhất — ${label(best.model)}`} value={fmt(best.MAE, 3)}
             hint={hist ? `trung bình lịch sử: ${fmt(hist.MAE, 3)} · sàn nhiễu ≈ ${fmt(floor, 3)}` : ""} />
      </div>

      <Card title="Tổng nhu cầu trên các ô hoạt động — tháng 6/2016 (tập kiểm thử)"
            subtitle="Dự báo trước 30 phút so với thực tế, cộng dồn 36 ô hoạt động"
            right={<Select value={model} onChange={setModel} options={metrics.overall.map((r) => ({ value: r.model, label: label(r.model) }))} />}>
        <ResponsiveContainer width="100%" height={300}>
          <ComposedChart data={data}>
            <CartesianGrid strokeDasharray="3 3" opacity={0.4} />
            <XAxis dataKey="t" minTickGap={60} tick={{ fontSize: 11 }} />
            <YAxis tick={{ fontSize: 11 }} />
            <Tooltip />
            <Legend />
            <Area isAnimationActive={false} dataKey="actual" name="Thực tế" fill="#cfd8dc" stroke="#90a4ae" />
            <Line isAnimationActive={false} dataKey="pred" name={label(model)} stroke="#C44E52" dot={false} strokeWidth={1.5} />
          </ComposedChart>
        </ResponsiveContainer>
      </Card>

      <div className="grid2">
        <Card title="Quy trình">
          <ol className="steps">
            <li><b>Dữ liệu:</b> 1,46 triệu chuyến taxi NYC (01–06/2016), làm sạch theo tọa độ, thời gian, quãng đường, tốc độ.</li>
            <li><b>Rời rạc hóa không gian – thời gian:</b> lưới đều 10×10 trên Manhattan, khung 30 phút → tensor (8736, 2, 10, 10).</li>
            <li><b>Phân tích:</b> mẫu theo giờ/ngày, ngày lễ, bão tuyết, điểm nóng KMeans.</li>
            <li><b>Mô hình:</b> baseline, XGBoost (đặc trưng trễ + không gian), CNN-LSTM, hai mô hình lai.</li>
            <li><b>Đánh giá:</b> cùng tập kiểm thử (tháng 6), đơn vị số chuyến thật, dự báo 30–120 phút.</li>
          </ol>
          <div className="btn-row">
            <button onClick={() => goto("map")}>Xem bản đồ nhu cầu →</button>
            <button onClick={() => goto("forecast")}>Chạy dự báo →</button>
          </div>
        </Card>
        <Card title="Xếp hạng mô hình (MAE, tập kiểm thử)">
          <table className="table">
            <thead><tr><th>#</th><th>Mô hình</th><th>MAE</th><th>RMSE</th><th>WAPE %</th></tr></thead>
            <tbody>
              {overall.map((r, i) => (
                <tr key={r.model} className={i === 0 ? "best" : ""}>
                  <td>{i + 1}</td><td>{label(r.model)}</td><td>{fmt(r.MAE, 3)}</td><td>{fmt(r.RMSE, 3)}</td><td>{fmt(r.WAPE, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>
    </div>
  );
}
