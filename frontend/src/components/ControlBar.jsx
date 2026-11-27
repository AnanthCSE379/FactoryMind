import React from 'react';

export default function ControlBar({
  state,
  isComputing,
  isApplying,
  isExplaining,
  isResetting,
  canApply,
  canExplain,
  savedCount,
  onCompute,
  onApply,
  onExplain,
  onOpenSimulations,
  onReset,
}) {
  const stepsDone = state ? state.total_steps - state.step_count : 0;
  const totalSteps = state ? state.total_steps : 4000;
  const cumulativeReward = state ? state.cumulative_reward : 0;
  const activeSim = state?.active_simulation;

  return (
    <header className="control-bar">
      <div className="control-bar__left">
        <div className="control-bar__title">
          🏭 <span>FactoryMind</span> Dashboard
        </div>
        <div className="sim-badge" title={activeSim ? `Loaded simulation #${activeSim.id}` : 'Unsaved session'}>
          <span className={`sim-badge__dot ${activeSim ? 'sim-badge__dot--saved' : ''}`} />
          <span className="sim-badge__name">
            {activeSim ? activeSim.name : 'Unsaved Session'}
          </span>
        </div>
      </div>

      <div className="control-bar__actions">
        <div className="control-bar__metrics">
          <span className="metric-pill">
            Step: <strong>{state ? `${stepsDone} / ${totalSteps}` : '— / 4000'}</strong>
          </span>
          <span className="metric-pill">
            Total Reward:{' '}
            <strong className={cumulativeReward < 0 ? 'text-danger' : 'text-healthy'}>
              {cumulativeReward.toFixed(2)}
            </strong>
          </span>
        </div>

        <button
          className="btn btn--primary"
          onClick={onCompute}
          disabled={isComputing || isApplying || !state}
          title="Ask Model, Greedy, and Heuristic strategies what they would do"
        >
          {isComputing ? '⏳ Computing...' : '🧠 Compute'}
        </button>

        <button
          className="btn btn--success"
          onClick={onApply}
          disabled={!canApply || isApplying}
          title="Apply the selected action and advance the simulation"
        >
          {isApplying ? '⏳ Applying...' : '⏭ Apply & Step'}
        </button>

        <button
          className="btn btn--llm"
          onClick={onExplain}
          disabled={!canExplain || isExplaining}
          title="Ask Ollama LLM to explain the strategy choices"
        >
          {isExplaining ? '⏳ Explaining...' : '💬 Explain'}
        </button>

        <button
          className="btn btn--db"
          onClick={onOpenSimulations}
          title="Save, load, and inspect simulations stored in SQLite"
        >
          💾 Simulations
          {savedCount > 0 && <span className="btn__count">{savedCount}</span>}
        </button>

        <button
          className="btn"
          onClick={onReset}
          disabled={isResetting}
          title="Start a fresh random factory floor"
        >
          🔄 Reset
        </button>
      </div>
    </header>
  );
}
