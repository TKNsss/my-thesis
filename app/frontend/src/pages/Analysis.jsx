import React, { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Scatter, ComposedChart, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api.js";
import GridMap from "../components/GridMap.jsx";
import { Card, Heatmap, Loading, Select } from "../components/ui.jsx";
import { DOW_VI, fmt, fmtInt } from "../utils.js";

const DIST = {
  trip_duration: { label: "Thời gian chuyến (phút)", k: 1 / 60 },
  distance_m: { label: "Quãng đường (km)", k: 1 / 1000 },
  speed_kmh: { label: "Tốc độ (km/h)", k: 1 },
};

export default function Analysis({ meta }) {
  const [eda, setEda] = useState(null);
  const [dist, setDist] = useState("trip_duration");
  const [err, setErr] = useState(null);
  useEffect(() => { api.eda().then(setEda).catch((e) => setErr(e.message)); }, []);

  const daily = useMemo(() => (eda ? eda.daily.map((d) => ({ ...d, date: d.date.slice(0, 10),
    holiday: d.is_holiday ? d.trips : null, special: d.is_special ? d.trips : null })) : []), [eda]);
  if (!eda) return <Loading error={err} />;

  const cellMean = Object.fromEntries(eda.cells.map((c) => [c.cell, c.mean]));
  const centers = eda.kmeans_centers.map((c) => ({ lat: c.lat, lon: c.lon, radius: 4 + c.share_pct,
    label: `Cụm ${c.cluster}: ${fmt(c.share_pct, 1)}% lượt đón`, color: "#1565c0" }));
  const d = DIST[dist];
  const distData = eda.distributions[dist].map((r) => ({ x: fmt((r.left + r.right) / 2 * d.k, 1), count: r.count }));
  const s = meta.summary;

  return (
    <div className="page">
      <Card title="Số chuyến theo ngày" subtitle="Điểm xanh: ngày lễ Mỹ/NY · Điểm đỏ: bão tuyết 23–25/01/2016 · đường cam: trung bình 7 ngày">
        <ResponsiveContainer width="100%" height={280}>
          <ComposedChart data={daily}>
            <CartesianGrid strokeDasharray="3 3" opacity={0.4} />
            <XAxis dataKey="date" minTickGap={40} tick={{ fontSize: 11 }} />
            <YAxis tick={{ fontSize: 11 }} />
            <Tooltip />
            <Line isAnimationActive={false} dataKey="trips" name="chuyến/ngày" stroke="#4C72B0" dot={false} />
            <Line isAnimationActive={false} dataKey="rolling_7d" name="TB 7 ngày" stroke="#DD8452" dot={false} strokeWidth={2} />
            <Scatter isAnimationActive={false} dataKey="holiday" name="ngày lễ" fill="green" />
            <Scatter isAnimationActive={false} dataKey="special" name="bão tuyết" fill="red" />
          </ComposedChart>
        </ResponsiveContainer>
      </Card>

      <div className="grid2">
        <Card title="Nhu cầu theo giờ trong ngày" subtitle="Giờ địa phương NYC: thấp nhất 4–5h, cao nhất 18–20h">
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={eda.hourly}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.4} />
              <XAxis dataKey="hour" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v) => fmt(v, 0)} />
              <Legend />
              <Line isAnimationActive={false} dataKey="weekday" name="Ngày thường" stroke="#4C72B0" />
              <Line isAnimationActive={false} dataKey="weekend" name="Cuối tuần" stroke="#C44E52" />
            </LineChart>
          </ResponsiveContainer>
        </Card>
        <Card title="Trung bình chuyến/ngày theo thứ">
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={eda.weekday.map((w) => ({ ...w, day: DOW_VI[w.day] || w.day }))}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.4} />
              <XAxis dataKey="day" /><YAxis tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v) => fmt(v, 0)} />
              <Bar isAnimationActive={false} dataKey="mean_trips_per_day" name="chuyến/ngày" fill="#4C72B0" />
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <Card title="Bản đồ nhiệt thứ × giờ (số chuyến trung bình mỗi giờ)">
        <Heatmap rows={eda.heatmap.rows.map((r) => DOW_VI[r] || r)} cols={eda.heatmap.cols} values={eda.heatmap.values} unit="chuyến" />
      </Card>

      <div className="grid2">
        <Card title="Điểm nóng nhu cầu (KMeans) và lưới dự báo"
              subtitle={`Màu ô: số lượt đón TB mỗi 30 phút (tập huấn luyện) · chấm xanh: ${centers.length} tâm cụm KMeans`}>
          <GridMap geojson={meta.geojson} values={cellMean} markers={centers} height={460} valueLabel="lượt đón / 30 phút" />
        </Card>
        <Card title="Phân phối đặc trưng chuyến đi (sau làm sạch)"
              right={<Select value={dist} onChange={setDist} options={Object.entries(DIST).map(([k, v]) => ({ value: k, label: v.label }))} />}>
          <ResponsiveContainer width="100%" height={250}>
            <BarChart data={distData}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.4} />
              <XAxis dataKey="x" minTickGap={20} tick={{ fontSize: 11 }} /><YAxis tick={{ fontSize: 11 }} />
              <Tooltip /><Bar isAnimationActive={false} dataKey="count" name="số chuyến" fill="#55A868" />
            </BarChart>
          </ResponsiveContainer>
          <table className="table compact">
            <tbody>
              <tr><td>Thời gian chuyến trung vị</td><td>{fmt(s.median_duration_min, 1)} phút</td></tr>
              <tr><td>Quãng đường trung vị</td><td>{fmt(s.median_distance_km, 2)} km</td></tr>
              <tr><td>Tốc độ trung bình</td><td>{fmt(s.mean_speed_kmh, 1)} km/h</td></tr>
              {eda.airports.map((a) => (
                <tr key={a.airport}><td>Sân bay {a.airport} (ngoài lưới)</td><td>{fmtInt(a.pickups)} lượt đón ({fmt(a.pickup_share_pct, 1)}%)</td></tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>

      <Card title="Lựa chọn số cụm K" subtitle="Silhouette cao và Davies–Bouldin thấp là tốt; tâm cụm cách nhau ≥ 1 km">
        <table className="table">
          <thead><tr><th>K</th><th>Silhouette</th><th>Davies–Bouldin</th><th>Khoảng cách tâm nhỏ nhất (km)</th><th>Cụm nhỏ nhất</th></tr></thead>
          <tbody>
            {eda.kmeans_selection.map((r) => (
              <tr key={r.k} className={r.k === s.kmeans_k ? "best" : ""}>
                <td>{r.k}</td><td>{fmt(r.silhouette, 3)}</td><td>{fmt(r.davies_bouldin, 3)}</td><td>{fmt(r.min_center_dist_km, 2)}</td><td>{fmtInt(r.size_min)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  );
}
