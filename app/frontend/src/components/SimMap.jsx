import React, { useEffect, useRef } from "react";
import L from "leaflet";
import { seqColor } from "../utils.js";

// Taxi states as sent by the backend (index = code)
export const TAXI_STATES = [
  { id: "idle", label: "Trống, đang chờ", color: "#2e9e5b" },
  { id: "repositioning", label: "Trống, về vùng dự báo thiếu xe", color: "#8e5bd0" },
  { id: "to_pickup", label: "Đang đến đón khách", color: "#f08c00" },
  { id: "boarding", label: "Dừng đón khách", color: "#d6336c" },
  { id: "occupied", label: "Đang chở khách", color: "#2f6fde" },
  { id: "dropping", label: "Dừng trả khách", color: "#d6336c" },
];
export const SIGNAL_COLOR = {
  request: "#e03131", assigned: "#f08c00", pickup: "#d6336c", dropoff: "#2e9e5b", reposition: "#8e5bd0", lost: "#495057",
};
const PULSE_MS = 1600;

/** Canvas on top of the Leaflet map, repainted on every animation frame with `frame(paint)`. */
const CanvasLayer = L.Layer.extend({
  onAdd(map) {
    this._canvas = L.DomUtil.create("canvas", "sim-canvas");
    map.getPanes().overlayPane.appendChild(this._canvas);
    map.on("move resize zoomend viewreset", this._place, this);
    this._place();
  },
  onRemove(map) {
    this._canvas.remove();
    map.off("move resize zoomend viewreset", this._place, this);
  },
  _place() {
    const size = this._map.getSize(), dpr = window.devicePixelRatio || 1, c = this._canvas;
    c.width = size.x * dpr; c.height = size.y * dpr;
    c.style.width = `${size.x}px`; c.style.height = `${size.y}px`;
    L.DomUtil.setPosition(c, this._map.containerPointToLayerPoint([0, 0]));
  },
  frame(paint) {
    const dpr = window.devicePixelRatio || 1, ctx = this._canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, this._canvas.width, this._canvas.height);
    paint(ctx, (lat, lon) => this._map.latLngToContainerPoint([lat, lon]), this._map.getZoom());
  },
});

function drawTaxi(ctx, p, angle, color, scale, selected) {
  ctx.save();
  ctx.translate(p.x, p.y);
  if (selected) {
    ctx.beginPath(); ctx.arc(0, 0, 13 * scale, 0, 7);
    ctx.strokeStyle = "#111"; ctx.lineWidth = 2; ctx.stroke();
  }
  ctx.rotate(angle);
  ctx.beginPath();
  ctx.roundRect(-7 * scale, -4 * scale, 14 * scale, 8 * scale, 2.5 * scale);
  ctx.fillStyle = color; ctx.fill();
  ctx.lineWidth = 1; ctx.strokeStyle = "#fff"; ctx.stroke();
  ctx.fillStyle = "rgba(255,255,255,.85)";          // the windscreen shows the driving direction
  ctx.fillRect(2 * scale, -2.8 * scale, 2 * scale, 5.6 * scale);
  ctx.restore();
}

function drawPin(ctx, p, color, text, big) {
  const r = big ? 8 : 5;
  ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 7);
  ctx.fillStyle = color; ctx.fill();
  ctx.lineWidth = big ? 2.5 : 1.5; ctx.strokeStyle = "#fff"; ctx.stroke();
  if (text) {
    ctx.font = "600 12px Segoe UI, sans-serif";
    ctx.lineWidth = 3; ctx.strokeText(text, p.x + r + 3, p.y + 4);
    ctx.fillStyle = "#111"; ctx.fillText(text, p.x + r + 3, p.y + 4);
  }
}

function drawLine(ctx, pts, color, width, dash = []) {
  if (pts.length < 2) return;
  ctx.beginPath();
  pts.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
  ctx.setLineDash(dash); ctx.lineWidth = width; ctx.strokeStyle = color; ctx.lineJoin = "round";
  ctx.stroke(); ctx.setLineDash([]);
}

function drawCustomer(ctx, project, s, c) {
  const past = (t) => t != null && t <= s.t;
  if (c.t_request > s.t || past(c.t_dropoff) || past(c.t_lost)) return;
  const onBoard = past(c.t_pickup), assigned = past(c.t_assigned);
  const mine = c.manual || (s.track && assigned && c.taxi === s.track.taxi);
  if (mine) {                                        // show where this customer is going
    const d = project(...c.dest);
    if (!onBoard) drawLine(ctx, [project(...c.origin), d], "rgba(0,0,0,.35)", 1.5, [4, 4]);
    ctx.font = "16px sans-serif"; ctx.fillStyle = "#111"; ctx.fillText("🏁", d.x - 4, d.y + 4);
  }
  if (onBoard) return;
  const taxi = assigned && s.taxis[c.taxi];
  if (taxi) drawLine(ctx, [project(taxi.lat, taxi.lon), project(...c.origin)], "rgba(240,140,0,.55)", 1.2, [3, 3]);
  drawPin(ctx, project(...c.origin), assigned ? "#f08c00" : "#e03131", c.manual ? `Khách #${c.id}` : "", c.manual);
}

function drawPulse(ctx, c, color, k) {
  [0, 0.3].forEach((lag) => {
    const q = k - lag;
    if (q <= 0) return;
    ctx.beginPath(); ctx.arc(c.x, c.y, 5 + 26 * q, 0, 7);
    ctx.globalAlpha = Math.max(0, 1 - q * 1.2);
    ctx.lineWidth = 2.5; ctx.strokeStyle = color; ctx.stroke();
    ctx.globalAlpha = 1;
  });
}

function paintScene(s, ctx, project, zoom) {
  const now = performance.now(), scale = zoom >= 15 ? 1.4 : zoom >= 13 ? 1 : 0.75;
  // route of the selected taxi, from its position to the end of its drive
  const sel = s.track && s.taxis[s.track.taxi];
  if (sel) {
    const ahead = s.track.route.filter((p) => p[2] > s.t);
    drawLine(ctx, [[sel.lat, sel.lon], ...ahead].map((p) => project(p[0], p[1])), TAXI_STATES[sel.state].color, 4);
  }
  s.customers.forEach((c) => drawCustomer(ctx, project, s, c));
  s.taxis.forEach((x) => drawTaxi(ctx, project(x.lat, x.lon), x.angle, TAXI_STATES[x.state].color, scale, x === sel));
  s.pulses = s.pulses.filter((p) => now - p.born < PULSE_MS);
  s.pulses.forEach((p) => drawPulse(ctx, project(p.lat, p.lon), p.color, (now - p.born) / PULSE_MS));
  if (s.draft?.from) drawPin(ctx, project(...s.draft.from), "#e03131", "Điểm đón", true);
  if (s.draft?.to) drawPin(ctx, project(...s.draft.to), "#111", "Điểm đến", true);
}

/**
 * Live map of the simulation. `scene` is a ref that the page mutates on every frame
 * ({t, taxis, customers, pulses, track, draft}), so React does not re-render for each movement.
 */
export default function SimMap({ scene, geojson, forecast, onMapClick, onTaxiClick, picking, height = 720 }) {
  const el = useRef(null), map = useRef(null), gridLayer = useRef(null), handlers = useRef({});
  handlers.current = { onMapClick, onTaxiClick, picking };

  useEffect(() => {
    const m = L.map(el.current, { center: [40.755, -73.978], zoom: 13, zoomAnimation: false, preferCanvas: true });
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
                { attribution: "&copy; OpenStreetMap contributors", className: "sim-tiles" }).addTo(m);
    const layer = new CanvasLayer().addTo(m);
    map.current = m;

    m.on("click", (e) => {
      const h = handlers.current;
      if (h.picking) return h.onMapClick(e.latlng.lat, e.latlng.lng);
      const near = scene.current.taxis
        .map((x, i) => ({ i, d: m.latLngToContainerPoint([x.lat, x.lon]).distanceTo(e.containerPoint) }))
        .filter((x) => x.d < 16).sort((a, b) => a.d - b.d)[0];
      h.onTaxiClick(near ? near.i : null);
    });

    let raf;
    const loop = () => {
      layer.frame((...args) => paintScene(scene.current, ...args));
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => { cancelAnimationFrame(raf); m.remove(); };
  }, []);

  // Forecast demand under the taxis
  useEffect(() => {
    gridLayer.current?.remove();
    gridLayer.current = null;
    if (!forecast) return;
    const max = Math.max(...Object.values(forecast), 1);
    gridLayer.current = L.geoJSON(geojson, {
      interactive: false,
      filter: (f) => forecast[f.properties.cell] != null,
      style: (f) => ({ weight: 0.6, color: "#888", fillOpacity: 0.28, fillColor: seqColor(forecast[f.properties.cell], max) }),
    }).addTo(map.current);
  }, [forecast, geojson]);

  // Leaflet keeps its own classes on this element, so className must never change through React
  useEffect(() => { el.current.classList.toggle("picking", !!picking); }, [picking]);

  return <div ref={el} className="sim-map" style={{ height }} />;
}
