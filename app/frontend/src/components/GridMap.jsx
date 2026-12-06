import React, { useMemo } from "react";
import { MapContainer, TileLayer, GeoJSON, CircleMarker, Tooltip } from "react-leaflet";
import { divColor, seqColor, fmt } from "../utils.js";

/**
 * NYC map with the 10×10 forecasting grid.
 * values: {cellId: number} — colours active cells; mode "seq" (demand) or "div" (error).
 */
export default function GridMap({ geojson, values = {}, mode = "seq", max, selected, onSelect, markers = [],
                                  height = 520, valueLabel = "giá trị", extra = {} }) {
  const vmax = useMemo(() => {
    if (max) return max;
    const v = Object.values(values).map((x) => Math.abs(x)).filter((x) => Number.isFinite(x));
    return v.length ? Math.max(...v) : 1;
  }, [values, max]);

  const style = (f) => {
    const c = f.properties.cell;
    const v = values[c];
    const active = f.properties.active;
    return {
      weight: c === selected ? 3 : active ? 0.8 : 0.3,
      color: c === selected ? "#111" : active ? "#555" : "#aaa",
      fillOpacity: v == null ? 0.02 : 0.72,
      fillColor: v == null ? "#ccc" : mode === "div" ? divColor(v, vmax) : seqColor(v, vmax),
    };
  };

  const onEach = (f, layer) => {
    const p = f.properties;
    const v = values[p.cell];
    const ex = extra[p.cell];
    layer.bindTooltip(
      `<b>Ô ${p.cell}</b> (hàng ${p.row}, cột ${p.col})<br/>${valueLabel}: ${v == null ? "–" : fmt(v)}` +
        (ex ? `<br/>${ex}` : "") + (p.active ? "" : "<br/><i>ô không hoạt động</i>"),
      { sticky: true }
    );
    layer.on({ click: () => p.active && onSelect && onSelect(p.cell) });
  };

  // Re-key so Leaflet re-applies styles/tooltips when data changes
  const key = useMemo(() => JSON.stringify([values, selected, mode, vmax]).length + ":" + Math.random(), [values, selected, mode, vmax]);

  return (
    <div className="map-wrap">
      <MapContainer center={[40.758, -73.977]} zoom={12} style={{ height }} scrollWheelZoom>
        <TileLayer attribution='&copy; OpenStreetMap contributors' url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
        {geojson && <GeoJSON key={key} data={geojson} style={style} onEachFeature={onEach} />}
        {markers.map((m, i) => (
          <CircleMarker key={i} center={[m.lat, m.lon]} radius={m.radius || 6}
                        pathOptions={{ color: "#000", fillColor: m.color || "#000", fillOpacity: 0.85, weight: 1 }}>
            <Tooltip>{m.label}</Tooltip>
          </CircleMarker>
        ))}
      </MapContainer>
      <Legend mode={mode} vmax={vmax} label={valueLabel} />
    </div>
  );
}

function Legend({ mode, vmax, label }) {
  const steps = 6;
  const vals = Array.from({ length: steps }, (_, i) => (mode === "div" ? -vmax + (2 * vmax * i) / (steps - 1) : (vmax * i) / (steps - 1)));
  return (
    <div className="legend">
      <span className="legend-title">{label}</span>
      {vals.map((v, i) => (
        <span key={i} className="legend-item">
          <i style={{ background: mode === "div" ? divColor(v, vmax) : seqColor(v, vmax) }} />
          {fmt(v, 1)}
        </span>
      ))}
    </div>
  );
}
