import React, { useEffect, useState } from 'react';
import { api } from '../api.js';

function formatTimestamp(isoString) {
  if (!isoString) return '—';
  try {
    return new Date(isoString).toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return isoString;
  }
}

export default function SimulationsModal({
  isOpen,
  activeSimulation,
  simulations,
  onClose,
  onSave,
  onLoad,
  onDelete,
  onRefresh,
}) {
  const [simName, setSimName] = useState('');
  const [isSaving, setIsSaving] = useState(false);
  const [busyId, setBusyId] = useState(null);
  const [expandedSimId, setExpandedSimId] = useState(null);
  const [logsBySim, setLogsBySim] = useState({});
  const [loadingLogsId, setLoadingLogsId] = useState(null);

  useEffect(() => {
    if (isOpen) {
      setSimName(activeSimulation?.name || '');
      onRefresh();
    }
  }, [isOpen, activeSimulation?.id, activeSimulation?.name]);

  if (!isOpen) return null;

  const handleSaveSubmit = async (e, saveAsNew = false) => {
    e.preventDefault();
    const trimmed = simName.trim();
    if (!trimmed) return;
    setIsSaving(true);
    try {
      await onSave(trimmed, saveAsNew);
    } finally {
      setIsSaving(false);
    }
  };

  const handleLoadClick = async (simId) => {
    setBusyId(simId);
    try {
      await onLoad(simId);
    } finally {
      setBusyId(null);
    }
  };

  const handleDeleteClick = async (simId) => {
    setBusyId(simId);
    try {
      await onDelete(simId);
      if (expandedSimId === simId) {
        setExpandedSimId(null);
      }
    } finally {
      setBusyId(null);
    }
  };

  const handleToggleLogs = async (simId) => {
    if (expandedSimId === simId) {
      setExpandedSimId(null);
      return;
    }
    setExpandedSimId(simId);
    setLoadingLogsId(simId);
    try {
      const logs = await api.getSimulationLogs(simId);
      setLogsBySim((prev) => ({ ...prev, [simId]: logs }));
    } catch {
      setLogsBySim((prev) => ({ ...prev, [simId]: [] }));
    } finally {
      setLoadingLogsId(null);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal__header">
          <div>
            <h2 className="modal__title">💾 Saved Simulations (SQLite)</h2>
            <p className="modal__subtitle">
              Save the current factory floor snapshot, resume past runs, or inspect step-by-step decision logs.
            </p>
          </div>
          <button className="btn modal__close" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </div>

        {/* Save current simulation form */}
        <form className="save-form" onSubmit={(e) => handleSaveSubmit(e, false)}>
          <input
            type="text"
            className="custom-action__input"
            placeholder="Simulation name (e.g., Shift A — High Fatigue Test)"
            value={simName}
            onChange={(e) => setSimName(e.target.value)}
            maxLength={120}
            required
          />
          <button
            type="submit"
            className="btn btn--primary"
            disabled={isSaving || !simName.trim()}
          >
            {isSaving
              ? '⏳ Saving...'
              : activeSimulation
              ? '💾 Update Current'
              : '💾 Save Current'}
          </button>
          {activeSimulation && (
            <button
              type="button"
              className="btn"
              disabled={isSaving || !simName.trim()}
              onClick={(e) => handleSaveSubmit(e, true)}
              title="Create a separate copy in SQLite"
            >
              ➕ Save As New
            </button>
          )}
        </form>

        {/* Saved simulations list */}
        <div className="modal__body">
          <div className="section-header" style={{ marginBottom: 10 }}>
            <span className="section-header__icon">🗂️</span> Stored Runs ({simulations.length})
          </div>

          {simulations.length === 0 ? (
            <div className="empty-state">
              No simulations saved yet. Give your current run a name above and click{' '}
              <strong>Save Current</strong> to persist it to SQLite.
            </div>
          ) : (
            <div className="sim-list">
              {simulations.map((sim) => {
                const isActive = activeSimulation?.id === sim.id;
                const isExpanded = expandedSimId === sim.id;
                const logs = logsBySim[sim.id] || [];

                return (
                  <div
                    key={sim.id}
                    className={`sim-item ${isActive ? 'sim-item--active' : ''}`}
                  >
                    <div className="sim-item__main">
                      <div className="sim-item__info">
                        <div className="sim-item__title-row">
                          <span className="sim-item__name">{sim.name}</span>
                          {isActive && <span className="tag tag--active">Active</span>}
                        </div>
                        <div className="sim-item__meta">
                          <span>Step {sim.steps_done} / {sim.total_steps}</span>
                          <span>•</span>
                          <span className={sim.cumulative_reward < 0 ? 'text-danger' : 'text-healthy'}>
                            Reward: {sim.cumulative_reward.toFixed(2)}
                          </span>
                          <span>•</span>
                          <span>HITL Overrides: {sim.hitl_overrides}</span>
                          <span>•</span>
                          <span>Updated {formatTimestamp(sim.updated_at)}</span>
                        </div>
                      </div>

                      <div className="sim-item__actions">
                        <button
                          className="btn btn--success btn--sm"
                          onClick={() => handleLoadClick(sim.id)}
                          disabled={busyId === sim.id}
                        >
                          {busyId === sim.id ? '...' : '▶ Load'}
                        </button>
                        <button
                          className="btn btn--sm"
                          onClick={() => handleToggleLogs(sim.id)}
                        >
                          {isExpanded ? 'Hide Logs' : '📜 Logs'}
                        </button>
                        <button
                          className="btn btn--danger btn--sm"
                          onClick={() => handleDeleteClick(sim.id)}
                          disabled={busyId === sim.id}
                        >
                          🗑
                        </button>
                      </div>
                    </div>

                    {isExpanded && (
                      <div className="logs-panel">
                        {loadingLogsId === sim.id ? (
                          <div className="logs-panel__empty">Loading step history...</div>
                        ) : logs.length === 0 ? (
                          <div className="logs-panel__empty">
                            No steps recorded for this simulation yet.
                          </div>
                        ) : (
                          <table className="logs-table">
                            <thead>
                              <tr>
                                <th>Step</th>
                                <th>Action</th>
                                <th>Source</th>
                                <th>Reward</th>
                              </tr>
                            </thead>
                            <tbody>
                              {logs.map((log) => (
                                <tr key={log.id}>
                                  <td>#{log.step}</td>
                                  <td>{log.label}</td>
                                  <td>
                                    <span className={`source-badge source-badge--${log.source}`}>
                                      {log.source}
                                    </span>
                                  </td>
                                  <td className={log.reward < 0 ? 'text-danger' : 'text-healthy'}>
                                    {log.reward >= 0 ? '+' : ''}
                                    {log.reward.toFixed(4)}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
