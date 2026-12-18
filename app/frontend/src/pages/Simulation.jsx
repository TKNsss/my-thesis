import React, { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import SimMap, { SIGNAL_COLOR, TAXI_STATES } from "../components/SimMap.jsx";
import { Card, Kpi, Loading, Select } from "../components/ui.jsx";
import { fmt, label, shortTime } from "../utils.js";

const policyLabel = (p) => (p === "none" ? "Không điều xe trước" : p === "oracle" ? "Biết trước nhu cầu thật" : label(p));
const SPEEDS = [10, 30, 60, 120, 240];          // simulated seconds per real second
const LOG_SIZE = 120;
const RUNS_KEY = "taxi-sim-runs";
const NO_DRAFT = { lat: "", lon: "", dest_lat: "", dest_lon: "" };
const mins = (s) => (s == null ? "–" : `${fmt(s / 60, 1)} phút`);
const pct = (v) => (v == null ? "–" : `${fmt(v * 100, 1)}%`);
const timeAt = (start, t) => new Date(new Date(start.replace(" ", "T") + "Z").getTime() + t * 1000).toISOString();

const signalText = (e) => ({
  request: `Khách #${e.customer} gọi xe${e.manual ? " (bạn thêm)" : ""}`,
  assigned: `Điều taxi ${e.taxi} đến khách #${e.customer}, dự kiến ${mins(e.eta_s)}`,
  pickup: `Taxi ${e.taxi} đã đến đón khách #${e.customer}`,
  dropoff: `Taxi ${e.taxi} trả khách #${e.customer}, báo xe trống`,
  reposition: `Taxi ${e.taxi} được điều về ô ${e.cell}`,
  lost: `Khách #${e.customer} bỏ cuộc vì chờ quá lâu`,
}[e.type]);

const loadRuns = () => { try { return JSON.parse(localStorage.getItem(RUNS_KEY)) || []; } catch { return []; } };
const emptyScene = () => ({ t: 0, taxis: [], customers: new Map(), pulses: [], track: null, draft: null });

export default function Simulation({ meta }) {
  const [simMeta, setSimMeta] = useState(null);
  const [form, setForm] = useState(null);
  const [session, setSession] = useState(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(60);
  const [clock, setClock] = useState(0);
  const [stats, setStats] = useState(null);
  const [forecast, setForecast] = useState(null);
  const [showForecast, setShowForecast] = useState(true);
  const [log, setLog] = useState([]);
  const [mineOnly, setMineOnly] = useState(false);
  const [track, setTrack] = useState(null);
  const [draft, setDraft] = useState(NO_DRAFT);
  const [picking, setPicking] = useState(null);             // null | "from" | "to"
  const [notice, setNotice] = useState(null);
  const [err, setErr] = useState(null);
  const [busy, setBusy] = useState(null);                   // null | "start" | "fast"
  const [done, setDone] = useState(false);
  const [runs, setRuns] = useState(loadRuns);

  const scene = useRef(emptyScene());                       // what the map draws
  const live = useRef({});                                  // playback buffer, changes on every frame
  const mine = useRef(new Set());                           // ids of customers added by the user
  const ctl = useRef({});
  ctl.current = { playing, speed, session, track };

  useEffect(() => { try { localStorage.setItem(RUNS_KEY, JSON.stringify(runs)); } catch { /* storage is optional */ } }, [runs]);

  // ---- session ---------------------------------------------------------------
  const start = useCallback(async (scenario) => {
    setBusy("start"); setErr(null); setPlaying(false);
    const old = ctl.current.session;
    try {
      const s = await api.simCreate(scenario);
      if (old) api.simDelete(old.id);
      scene.current = { ...emptyScene(), taxis: s.pos.map(([lat, lon], i) => ({ lat, lon, angle: 0, state: s.state[i] })) };
      live.current = { id: s.id, t: 0, ahead: 0, frames: [{ t: 0, pos: s.pos, state: s.state }], updates: [], events: [], loading: false, done: false };
      mine.current = new Set();
      setSession(s); setStats(s.stats); setClock(0); setLog([]); setTrack(null); setForecast(null); setDone(false);
      setNotice(null); setPicking(null); setDraft(NO_DRAFT);
    } catch (e) { setErr(e.message); } finally { setBusy(null); }
  }, []);

  useEffect(() => {
    api.simMeta().then((m) => { setSimMeta(m); setForm(m.defaults); return start(m.defaults); }).catch((e) => setErr(e.message));
    return () => { live.current = {}; if (ctl.current.session) api.simDelete(ctl.current.session.id); };
  }, [start]);

  const saveRun = (s, st, t) =>
    setRuns((r) => [...r.filter((x) => x.id !== s.id),
      { id: s.id, scenario: s.scenario, hours: t / 3600, stats: st, manual: mine.current.size }].slice(-20));

  /** Newest first; signals of the user's own customers are never pushed out by the others. */
  const addToLog = (events) =>
    setLog((l) => [...[...events].reverse(), ...l].filter((e, i) => i < LOG_SIZE || mine.current.has(e.customer)));

  const select = async (taxi) => {
    if (taxi == null) { scene.current.track = null; setTrack(null); return; }
    try {
      const d = await api.simTaxi(live.current.id, taxi);
      scene.current.track = d; setTrack(d);
    } catch (e) { setErr(e.message); }
  };

  // ---- playback: fetch chunks ahead of the playhead and interpolate between 5 s positions --------
  const fetchChunk = async (buf) => {
    const { speed: v, track: tr } = ctl.current;
    buf.loading = true;
    try {
      const seconds = Math.min(300, Math.max(10, Math.ceil(v / 10) * 10));
      const r = await api.simAdvance(buf.id, { seconds, track: tr?.taxi ?? null });
      if (live.current !== buf) return;
      r.times.forEach((t, k) => buf.frames.push({ t, pos: r.pos[k], state: r.state[k] }));
      r.customers.forEach((c) => scene.current.customers.set(c.id, c));
      buf.events.push(...r.events);
      buf.updates.push({ t: r.t1, stats: r.stats, forecast: r.forecast || null });
      buf.ahead = r.t1; buf.done = r.done;
      if (r.track && r.track.taxi === ctl.current.track?.taxi) { scene.current.track = r.track; setTrack(r.track); }
    } catch (e) {
      if (live.current === buf) { setErr(e.message); setPlaying(false); }
    } finally { buf.loading = false; }
  };

  useEffect(() => {
    let raf, last = performance.now(), shown = 0;
    const tick = (now) => {
      raf = requestAnimationFrame(tick);
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      const buf = live.current, c = ctl.current, S = scene.current;
      if (!buf.frames || !c.playing) return;
      if (!buf.loading && !buf.done && buf.ahead - buf.t < Math.max(15, c.speed * 0.9)) fetchChunk(buf);

      buf.t = Math.min(buf.t + dt * c.speed, buf.ahead);
      S.t = buf.t;
      while (buf.frames.length > 2 && buf.frames[1].t <= buf.t) buf.frames.shift();
      const a = buf.frames[0], b = buf.frames[1] || a;
      const f = b.t > a.t ? Math.min(1, Math.max(0, (buf.t - a.t) / (b.t - a.t))) : 1;
      S.taxis.forEach((x, i) => {
        const dLat = b.pos[i][0] - a.pos[i][0], dLon = b.pos[i][1] - a.pos[i][1];
        x.lat = a.pos[i][0] + f * dLat; x.lon = a.pos[i][1] + f * dLon;
        if (Math.abs(dLat) + Math.abs(dLon) > 2e-5) x.angle = Math.atan2(-dLat, dLon * 0.757);   // cos(40.8°)
        x.state = f < 0.5 ? a.state[i] : b.state[i];
      });

      const passed = [];
      while (buf.events.length && buf.events[0].t <= buf.t) passed.push(buf.events.shift());
      if (passed.length) {
        passed.forEach((e) => {
          S.pulses.push({ lat: e.lat, lon: e.lon, color: SIGNAL_COLOR[e.type], born: now });
          if (e.type === "assigned" && mine.current.has(e.customer)) select(e.taxi);   // follow the taxi sent to the user's customer
        });
        addToLog(passed);
      }
      while (buf.updates.length && buf.updates[0].t <= buf.t) {
        const u = buf.updates.shift();
        setStats(u.stats); setForecast(u.forecast);
        S.customers.forEach((x, id) => { if ((x.t_dropoff ?? x.t_lost ?? Infinity) < buf.t - 60) S.customers.delete(id); });
        if (buf.done && !buf.updates.length) { setDone(true); setPlaying(false); setClock(buf.t); saveRun(c.session, u.stats, u.t); }
      }
      if (now - shown > 200) { shown = now; setClock(buf.t); }
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  /** Skip the animation and compute the rest of the scenario. */
  const runFast = async () => {
    const buf = live.current;
    setPlaying(false); setBusy("fast"); setErr(null);
    try {
      while (buf.loading) await new Promise((r) => setTimeout(r, 30));
      let final = buf.updates.at(-1)?.stats ?? stats;
      while (!buf.done && live.current === buf) {
        const r = await api.simAdvance(buf.id, { seconds: 900, animate: false, track: ctl.current.track?.taxi ?? null });
        if (live.current !== buf) return;
        const pos = r.pos.at(-1), state = r.state.at(-1), S = scene.current;
        Object.assign(buf, { t: r.t1, ahead: r.t1, done: r.done, frames: [{ t: r.t1, pos, state }], events: [], updates: [] });
        S.t = r.t1; S.customers = new Map(r.customers.map((c) => [c.id, c]));
        S.taxis.forEach((x, i) => { [x.lat, x.lon] = pos[i]; x.state = state[i]; });
        if (r.track) { S.track = r.track; setTrack(r.track); }
        final = r.stats;
        setClock(r.t1); setStats(r.stats); setForecast(r.forecast || null);
        addToLog(r.events);
      }
      setStats(final); setClock(buf.ahead); setDone(true); saveRun(session, final, buf.ahead);
    } catch (e) { setErr(e.message); } finally { setBusy(null); }
  };

  // ---- customers added by coordinates -------------------------------------------------
  useEffect(() => {
    const pair = (a, b) => (a !== "" && b !== "" ? [+a, +b] : null);
    scene.current.draft = { from: pair(draft.lat, draft.lon), to: pair(draft.dest_lat, draft.dest_lon) };
  }, [draft, session]);

  const onMapClick = (lat, lon) => {
    const [a, b] = [lat.toFixed(5), lon.toFixed(5)];
    if (picking === "from") { setDraft((d) => ({ ...d, lat: a, lon: b })); setPicking("to"); }
    else { setDraft((d) => ({ ...d, dest_lat: a, dest_lon: b })); setPicking(null); }
  };

  const addCustomer = async () => {
    setNotice(null);
    const v = (x) => (x === "" ? null : Number(x));
    try {
      const c = await api.simAddCustomer(session.id, { lat: v(draft.lat), lon: v(draft.lon), dest_lat: v(draft.dest_lat), dest_lon: v(draft.dest_lon) });
      mine.current.add(c.id);
      scene.current.customers.set(c.id, c);
      setDraft(NO_DRAFT); setPicking(null);
      setNotice({ ok: true, text: `Đã thêm khách #${c.id}. Một taxi trống gần đó sẽ được điều tới.` });
      setPlaying(true);
    } catch (e) { setNotice({ ok: false, text: e.message }); }
  };

  if (!simMeta || !form) return <Loading error={err} />;

  const set = (k) => (v) => setForm((f) => ({ ...f, [k]: v }));
  const setD = (k) => (v) => setDraft((d) => ({ ...d, [k]: v }));
  const changed = session && Object.keys(form).some((k) => form[k] !== session.scenario[k]);
  const local = (s) => s.replace(" ", "T").slice(0, 16);
  const shownLog = mineOnly ? log.filter((e) => mine.current.has(e.customer)) : log;
  const fleet = stats?.fleet || {};
  const locked = done || !session || !!busy;

  return (
    <div className="page">
      <Card title="Kịch bản mô phỏng"
            subtitle="Khách hàng là các chuyến đi thật của tháng 6/2016 (mẫu khoảng 1%), taxi chạy trên mạng đường OpenStreetMap của Manhattan.">
        <div className="controls">
          <label className="field"><span>Bắt đầu lúc</span>
            <input type="datetime-local" step={300} value={local(form.start)} min={local(simMeta.start_min)} max={local(simMeta.start_max)}
                   onChange={(e) => e.target.value && set("start")(e.target.value.replace("T", " "))} />
          </label>
          <Select label="Thời lượng" value={form.duration_h} onChange={(v) => set("duration_h")(+v)}
                  options={[1, 2, 4, 8, 12, 24].map((h) => ({ value: h, label: `${h} giờ` }))} />
          <Select label="Điều taxi trống theo dự báo" value={form.policy} onChange={set("policy")}
                  options={simMeta.policies.map((p) => ({ value: p, label: policyLabel(p) }))} />
          <Range label="Số taxi" value={form.fleet_size} min={10} max={300} step={5} onChange={set("fleet_size")} />
          <Range label="Lượng khách" times value={form.demand_scale} min={0.1} max={3} step={0.1} onChange={set("demand_scale")} disabled={!form.replay} />
          <Range label="Thời gian đi đường" times value={form.traffic_scale} min={0.5} max={3} step={0.1} onChange={set("traffic_scale")} />
          <Range label="Khách chờ tối đa (phút)" value={form.max_wait_min} min={2} max={30} step={1} onChange={set("max_wait_min")} />
          <label className="check"><input type="checkbox" checked={form.replay} onChange={(e) => set("replay")(e.target.checked)} /> Có khách từ dữ liệu thật</label>
          <button className="primary" onClick={() => start(form)} disabled={!!busy}>{busy === "start" ? "Đang tạo…" : "Tạo mô phỏng mới"}</button>
        </div>
        {changed && <p className="muted">Thay đổi có hiệu lực khi bạn bấm “Tạo mô phỏng mới”.</p>}
        {err && <p className="error">Lỗi: {err}</p>}
      </Card>

      <div className="map-layout sim-layout">
        <Card>
          <div className="sim-bar">
            <button className="primary" onClick={() => setPlaying((p) => !p)} disabled={locked}>{playing ? "⏸ Tạm dừng" : "▶ Chạy"}</button>
            <Select value={speed} onChange={(v) => setSpeed(+v)} options={SPEEDS.map((s) => ({ value: s, label: `Tốc độ ×${s}` }))} />
            <button onClick={runFast} disabled={locked}>{busy === "fast" ? "Đang tính…" : "⏭ Chạy nhanh đến hết"}</button>
            <label className="check"><input type="checkbox" checked={showForecast} onChange={(e) => setShowForecast(e.target.checked)} /> Hiện vùng dự báo</label>
            <div className="sim-clock">{session && shortTime(timeAt(session.start, clock))}</div>
          </div>
          <progress className="sim-progress" value={clock} max={session?.t_end || 1} />
          <SimMap scene={scene} geojson={meta.geojson} forecast={showForecast ? forecast : null} picking={picking}
                  onMapClick={onMapClick} onTaxiClick={select} />
          <div className="legend">
            {TAXI_STATES.filter((s) => s.id !== "dropping").map((s) => (
              <span key={s.id} className="legend-item"><i style={{ background: s.color }} />
                {s.id === "boarding" ? "Dừng đón/trả khách" : s.label}: <b>{(fleet[s.id] ?? 0) + (s.id === "boarding" ? fleet.dropping ?? 0 : 0)}</b>
              </span>
            ))}
            <span className="legend-item"><i className="round" style={{ background: "#e03131" }} />Khách chờ điều xe: <b>{stats?.waiting ?? 0}</b></span>
          </div>
          {done && <p className="note">Mô phỏng đã kết thúc. Kết quả nằm trong bảng so sánh bên dưới.</p>}
        </Card>

        <div className="side">
          <Card title="Thêm khách hàng" subtitle="Chọn trên bản đồ hoặc nhập tọa độ. Bỏ trống điểm đến để lấy theo một chuyến đi thật gần đó.">
            <div className="btn-row tight">
              <button className={picking === "from" ? "on" : ""} onClick={() => setPicking(picking === "from" ? null : "from")}>Chọn điểm đón</button>
              <button className={picking === "to" ? "on" : ""} onClick={() => setPicking(picking === "to" ? null : "to")}>Chọn điểm đến</button>
            </div>
            {picking && <p className="muted">Bấm vào bản đồ để đặt {picking === "from" ? "điểm đón" : "điểm đến"}.</p>}
            <div className="coords">
              <Coord label="Đón: vĩ độ" hint="40.75800" value={draft.lat} onChange={setD("lat")} />
              <Coord label="Đón: kinh độ" hint="-73.98550" value={draft.lon} onChange={setD("lon")} />
              <Coord label="Đến: vĩ độ" value={draft.dest_lat} onChange={setD("dest_lat")} />
              <Coord label="Đến: kinh độ" value={draft.dest_lon} onChange={setD("dest_lon")} />
            </div>
            <button className="primary wide" onClick={addCustomer} disabled={locked || draft.lat === "" || draft.lon === ""}>Gọi taxi cho khách này</button>
            {notice && <p className={notice.ok ? "muted" : "error"}>{notice.text}</p>}
          </Card>

          <Card title={track ? `Taxi ${track.taxi}` : "Theo dõi một taxi"} right={track && <button onClick={() => select(null)}>Bỏ chọn</button>}>
            {track ? (
              <table className="table compact"><tbody>
                <tr><td>Trạng thái</td><td>{TAXI_STATES.find((s) => s.id === track.state).label}</td></tr>
                <tr><td>Khách</td><td>{track.customer ? `#${track.customer}` : "–"}</td></tr>
                <tr><td>Số chuyến đã xong</td><td>{track.trips}</td></tr>
                <tr><td>Km có khách / km rỗng</td><td>{fmt(track.occupied_km, 1)} / {fmt(track.empty_km, 1)}</td></tr>
              </tbody></table>
            ) : <p className="muted">Bấm vào một taxi trên bản đồ để xem lộ trình của xe.</p>}
          </Card>

          <Card title="Tín hiệu" right={<label className="check"><input type="checkbox" checked={mineOnly} onChange={(e) => setMineOnly(e.target.checked)} /> Chỉ khách tôi thêm</label>}>
            <ul className="signals">
              {shownLog.map((e) => (
                <li key={`${e.t}-${e.type}-${e.taxi}-${e.customer}`}>
                  <i style={{ background: SIGNAL_COLOR[e.type] }} /><time>{timeAt(session.start, e.t).slice(11, 19)}</time>{signalText(e)}
                </li>
              ))}
              {!shownLog.length && <li className="muted">Chưa có tín hiệu nào.</li>}
            </ul>
          </Card>
        </div>
      </div>

      <div className="kpis">
        <Kpi label="Khách đã phục vụ" value={stats?.served ?? 0} hint={`${stats?.requests ?? 0} khách đã gọi xe`} />
        <Kpi label="Khách bỏ cuộc" value={stats?.lost ?? 0} hint={`tỷ lệ phục vụ ${pct(stats?.service_rate)}`} />
        <Kpi label="Thời gian chờ trung bình" value={mins(stats?.avg_wait_s)} hint={`90% khách chờ dưới ${mins(stats?.p90_wait_s)}`} />
        <Kpi label="Tỷ lệ thời gian taxi có khách" value={pct(stats?.utilisation)} />
        <Kpi label="Km chạy rỗng" value={fmt(stats?.empty_km, 0)} hint={`${fmt(stats?.occupied_km, 0)} km có khách`} />
      </div>

      <Card title="So sánh các lần mô phỏng của bạn"
            subtitle="Mỗi lần chạy xong được ghi lại ở đây. Muốn so sánh công bằng, chỉ đổi một thông số giữa hai lần chạy."
            right={<div className="btn-row tight">
              <button disabled={locked || !clock || playing} onClick={() => saveRun(session, stats, clock)}>Lưu kết quả hiện tại</button>
              <button disabled={!runs.length} onClick={() => setRuns([])}>Xóa bảng</button>
            </div>}>
        {runs.length ? <Runs runs={runs} onReuse={setForm} /> : <p className="muted">Chưa có lần chạy nào hoàn thành.</p>}
      </Card>

      {simMeta.experiment.length > 0 && <Experiment rows={simMeta.experiment} />}
    </div>
  );
}

const Range = ({ label: text, value, times, onChange, ...rest }) => (
  <label className="field range"><span>{text}: <b>{times ? "×" : ""}{value}</b></span>
    <input type="range" value={value} onChange={(e) => onChange(+e.target.value)} {...rest} />
  </label>
);

const Coord = ({ label: text, hint, value, onChange }) => (
  <label className="field"><span>{text}</span>
    <input type="number" step="any" placeholder={hint} value={value} onChange={(e) => onChange(e.target.value)} />
  </label>
);

const Runs = ({ runs, onReuse }) => (
  <div className="scroll-x"><table className="table compact">
    <thead><tr><th>Bắt đầu</th><th>Số giờ</th><th>Điều xe trống</th><th>Taxi</th><th>Khách</th><th>Đi đường</th><th>Chờ tối đa</th>
      <th>Phục vụ</th><th>Bỏ cuộc</th><th>Tỷ lệ phục vụ</th><th>Chờ TB</th><th>Có khách</th><th>Km rỗng</th><th /></tr></thead>
    <tbody>{runs.map(({ id, scenario: s, hours, stats: st, manual }) => (
      <tr key={id}><td>{s.start}</td><td>{fmt(hours, 1)}</td><td>{policyLabel(s.policy)}</td><td>{s.fleet_size}</td>
        <td>{s.replay ? `×${s.demand_scale}` : "không"}{manual ? ` + ${manual}` : ""}</td><td>×{s.traffic_scale}</td><td>{s.max_wait_min} phút</td>
        <td>{st.served}</td><td>{st.lost}</td><td>{pct(st.service_rate)}</td><td>{mins(st.avg_wait_s)}</td>
        <td>{pct(st.utilisation)}</td><td>{fmt(st.empty_km, 0)}</td>
        <td><button className="link" onClick={() => onReuse(s)}>Dùng lại thông số</button></td></tr>
    ))}</tbody>
  </table></div>
);

/** Daily averages over several full days, from scripts/run_simulation.py */
function Experiment({ rows }) {
  const fleets = [...new Set(rows.map((r) => r.fleet_size))];
  const [fleet, setFleet] = useState(fleets[Math.floor(fleets.length / 2)]);
  const shown = rows.filter((r) => r.fleet_size === fleet);
  return (
    <Card title="Thí nghiệm: điều xe theo dự báo có ích không?"
          subtitle={`Trung bình mỗi ngày trên ${shown[0].days} ngày (${shown[0].first_day} đến ${shown[0].last_day}), cùng khách hàng và cùng vị trí xuất phát cho mọi cách điều xe.`}
          right={<Select label="Số taxi" value={fleet} onChange={(v) => setFleet(+v)} options={fleets.map((f) => ({ value: f, label: f }))} />}>
      <div className="scroll-x"><table className="table">
        <thead><tr><th>Cách điều xe trống</th><th>Tỷ lệ phục vụ</th><th>Khách bỏ cuộc / ngày</th><th>Chờ trung bình</th><th>Taxi có khách</th><th>Km rỗng / ngày</th></tr></thead>
        <tbody>{shown.map((r) => (
          <tr key={r.policy}><td>{policyLabel(r.policy)}</td><td>{pct(r.service_rate)}</td><td>{fmt(r.lost, 0)}</td><td>{mins(r.avg_wait_s)}</td>
            <td>{pct(r.utilisation)}</td><td>{fmt(r.empty_km, 0)}</td></tr>
        ))}</tbody>
      </table></div>
      <p className="note">
        Điều xe theo dự báo giúp phục vụ nhiều khách hơn rõ rệt so với để xe chờ tại chỗ, đổi lại taxi chạy rỗng nhiều hơn.
        Giữa các mô hình dự báo, tỷ lệ phục vụ không khác nhau có ý nghĩa thống kê.
      </p>
    </Card>
  );
}
