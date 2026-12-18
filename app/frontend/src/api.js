// Thin client for the FastAPI backend.
async function request(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error((Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join("; ") : body.detail) || `${res.status} ${res.statusText}`);
  }
  return res.json();
}

const post = (path, body) =>
  request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

const qs = (params) => new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null)).toString();

export const api = {
  meta: () => request("/api/meta"),
  eda: () => request("/api/eda"),
  metrics: () => request("/api/metrics"),
  demand: (p) => request(`/api/demand?${qs(p)}`),
  series: (cell, p) => request(`/api/cells/${cell}/series?${qs(p)}`),
  timeline: (p) => request(`/api/timeline?${qs(p)}`),
  forecast: (body) => post("/api/forecast", body),
  simMeta: () => request("/api/simulation/meta"),
  simCreate: (scenario) => post("/api/simulation/sessions", scenario),
  simAdvance: (id, body) => post(`/api/simulation/sessions/${id}/advance`, body),
  simAddCustomer: (id, body) => post(`/api/simulation/sessions/${id}/customers`, body),
  simTaxi: (id, taxi) => request(`/api/simulation/sessions/${id}/taxis/${taxi}`),
  simDelete: (id) => fetch(`/api/simulation/sessions/${id}`, { method: "DELETE", keepalive: true }).catch(() => {}),
};
