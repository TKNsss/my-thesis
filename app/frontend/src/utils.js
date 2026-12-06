export const MODEL_VI = {
  naive: "Naive (giá trị gần nhất)",
  seasonal_day: "Lặp theo ngày (t−1 ngày)",
  seasonal_week: "Lặp theo tuần (t−1 tuần)",
  hist_avg: "Trung bình lịch sử",
  xgboost: "XGBoost",
  lstm: "LSTM (không CNN)",
  cnn_lstm: "CNN-LSTM",
  hybrid_ensemble: "Lai H1: kết hợp có trọng số",
  hybrid_residual: "Lai H2: CNN-LSTM + XGBoost phần dư",
};
export const MAIN_MODELS = ["hist_avg", "xgboost", "lstm", "cnn_lstm", "hybrid_ensemble", "hybrid_residual"];
export const MODEL_COLOR = {
  naive: "#9aa0a6", seasonal_day: "#b39ddb", seasonal_week: "#80cbc4", hist_avg: "#55A868",
  xgboost: "#4C72B0", lstm: "#937860", cnn_lstm: "#DD8452", hybrid_ensemble: "#8172B3", hybrid_residual: "#C44E52",
};
export const label = (m) => MODEL_VI[m] || m;

const YLORRD = ["#ffffcc", "#ffeda0", "#fed976", "#feb24c", "#fd8d3c", "#fc4e2a", "#e31a1c", "#bd0026", "#800026"];

function lerpColor(a, b, t) {
  const pa = [1, 3, 5].map((i) => parseInt(a.slice(i, i + 2), 16));
  const pb = [1, 3, 5].map((i) => parseInt(b.slice(i, i + 2), 16));
  return "#" + pa.map((v, i) => Math.round(v + (pb[i] - v) * t).toString(16).padStart(2, "0")).join("");
}

export function seqColor(v, max) {
  if (v == null || Number.isNaN(v)) return "#00000000";
  const t = Math.max(0, Math.min(1, v / (max || 1))) * (YLORRD.length - 1);
  const i = Math.min(Math.floor(t), YLORRD.length - 2);
  return lerpColor(YLORRD[i], YLORRD[i + 1], t - i);
}

export function divColor(v, max) {
  if (v == null || Number.isNaN(v)) return "#00000000";
  const t = Math.max(-1, Math.min(1, v / (max || 1)));
  return t < 0 ? lerpColor("#f7f7f7", "#2166ac", -t) : lerpColor("#f7f7f7", "#b2182b", t);
}

export const fmt = (v, d = 2) => (v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
export const fmtInt = (v) => (v == null ? "–" : Math.round(v).toLocaleString("vi-VN"));
export const shortTime = (s) => (s ? s.replace("T", " ").slice(0, 16) : "");
export const DOW_VI = { Mon: "T2", Tue: "T3", Wed: "T4", Thu: "T5", Fri: "T6", Sat: "T7", Sun: "CN" };
