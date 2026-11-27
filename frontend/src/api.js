const API_BASE = '';

async function request(endpoint, options = {}) {
  const response = await fetch(`${API_BASE}${endpoint}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });

  if (!response.ok) {
    let message = `API error (${response.status})`;
    try {
      const errData = await response.json();
      if (errData?.detail) {
        message = typeof errData.detail === 'string'
          ? errData.detail
          : JSON.stringify(errData.detail);
      }
    } catch {
      // Ignore JSON parse error on non-JSON error responses
    }
    throw new Error(message);
  }

  return response.json();
}

export const api = {
  getState: () => request('/api/state'),

  computeDecisions: () => request('/api/compute', { method: 'POST' }),

  applyAction: (action, source) =>
    request('/api/apply', {
      method: 'POST',
      body: JSON.stringify({ action, source }),
    }),

  explainDecisions: (benchmarkResult) =>
    request('/api/explain', {
      method: 'POST',
      body: JSON.stringify({ benchmark_result: benchmarkResult }),
    }),

  resetSimulation: () => request('/api/reset', { method: 'POST' }),

  // SQLite Simulation Persistence CRUD
  listSimulations: () => request('/api/simulations'),

  saveSimulation: (name, saveAsNew = false) =>
    request('/api/simulations', {
      method: 'POST',
      body: JSON.stringify({ name, save_as_new: saveAsNew }),
    }),

  loadSimulation: (simId) =>
    request(`/api/simulations/${simId}/load`, { method: 'POST' }),

  getSimulationLogs: (simId) => request(`/api/simulations/${simId}/logs`),

  deleteSimulation: (simId) =>
    request(`/api/simulations/${simId}`, { method: 'DELETE' }),
};
