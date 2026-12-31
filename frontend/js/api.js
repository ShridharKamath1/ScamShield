/**
 * ScamShield API client module.
 * All requests go exclusively to the local ScamShield backend (`/api/*`).
 */

const JSON_HEADERS = { "Content-Type": "application/json" };

async function request(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {
      ...(options.body ? JSON_HEADERS : {}),
      ...(options.headers || {}),
    },
  });

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const detail =
      payload?.detail
        ? (typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail))
        : `Request failed with status ${response.status}`;
    const err = new Error(detail);
    err.status = response.status;
    throw err;
  }
  return payload;
}

export const api = {
  getHealth: () => request("/api/health"),
  getModelInfo: () => request("/api/model/info"),
  getDashboardStats: () => request("/api/dashboard/stats"),
  analyzeMessage: (message) =>
    request("/api/analyze", {
      method: "POST",
      body: JSON.stringify({ message }),
    }),
  getHistory: ({ page = 1, pageSize = 15, search = "", verdict = "", riskLevel = "" } = {}) => {
    const params = new URLSearchParams({
      page: String(page),
      page_size: String(pageSize),
    });
    if (search.trim()) params.set("search", search.trim());
    if (verdict) params.set("verdict", verdict);
    if (riskLevel) params.set("risk_level", riskLevel);
    return request(`/api/history?${params.toString()}`);
  },
  getHistoryDetail: (id) => request(`/api/history/${encodeURIComponent(id)}`),
  deleteHistoryRecord: (id) =>
    request(`/api/history/${encodeURIComponent(id)}`, { method: "DELETE" }),
};
