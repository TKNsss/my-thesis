// Thin client for the FastAPI backend.
async function request(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `${res.status} ${res.statusText}`);
  }
  return res.json();
}

const qs = (params) => new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null)).toString();

export const api = {
  meta: () => request("/api/meta"),
  eda: () => request("/api/eda"),
  metrics: () => request("/api/metrics"),
  demand: (p) => request(`/api/demand?${qs(p)}`),
  series: (cell, p) => request(`/api/cells/${cell}/series?${qs(p)}`),
  timeline: (p) => request(`/api/timeline?${qs(p)}`),
  forecast: (body) =>
    request("/api/forecast", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
};
