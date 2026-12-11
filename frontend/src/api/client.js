const API_BASE = "http://127.0.0.1:5000";

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message = data.error || `Request failed with status ${response.status}`;
    const err = new Error(message);
    err.status = response.status;
    err.details = data.details || null;
    throw err;
  }
  return data;
}

export const apiClient = {
  baseUrl: API_BASE,
  getHealth: () => requestJson("/health"),
  getSchema: () => requestJson("/api/schema"),
  getDatasets: () => requestJson("/api/datasets"),
  getModels: () => requestJson("/api/models"),
  getModelComparisonSvgUrl: () => `${API_BASE}/api/chart/model-comparison`,
  analyzeProfile: (payload) =>
    requestJson("/api/analyze", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
