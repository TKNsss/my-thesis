import React from "react";

export const Card = ({ title, subtitle, children, right, className = "" }) => (
  <section className={`card ${className}`}>
    {(title || right) && (
      <header className="card-head">
        <div>
          {title && <h3>{title}</h3>}
          {subtitle && <p className="muted">{subtitle}</p>}
        </div>
        {right}
      </header>
    )}
    {children}
  </section>
);

export const Kpi = ({ label, value, hint }) => (
  <div className="kpi">
    <div className="kpi-value">{value}</div>
    <div className="kpi-label">{label}</div>
    {hint && <div className="kpi-hint">{hint}</div>}
  </div>
);

export const Select = ({ value, onChange, options, label }) => (
  <label className="field">
    {label && <span>{label}</span>}
    <select value={value} onChange={(e) => onChange(e.target.value)}>
      {options.map((o) => (
        <option key={o.value} value={o.value}>{o.label}</option>
      ))}
    </select>
  </label>
);

export const Loading = ({ error }) => <div className="loading">{error ? `Lỗi: ${error}` : "Đang tải…"}</div>;

export function Heatmap({ rows, cols, values, unit = "" }) {
  const max = Math.max(...values.flat());
  return (
    <div className="heatmap" style={{ gridTemplateColumns: `40px repeat(${cols.length}, 1fr)` }}>
      <div />
      {cols.map((c) => <div key={c} className="hm-col">{c}</div>)}
      {rows.map((r, i) => (
        <React.Fragment key={r}>
          <div className="hm-row">{r}</div>
          {values[i].map((v, j) => (
            <div key={j} className="hm-cell" title={`${r} ${cols[j]}h: ${v.toFixed(1)} ${unit}`}
                 style={{ background: `rgba(227, 26, 28, ${0.08 + 0.92 * (v / max)})` }} />
          ))}
        </React.Fragment>
      ))}
    </div>
  );
}
