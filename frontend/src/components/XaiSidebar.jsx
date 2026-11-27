import React, { useState } from 'react';

export default function XaiSidebar({
  state,
  decisions,
  selectedSource,
  llmExplanation,
  isExplaining,
  onSelectStrategy,
  onSelectCustomAction,
}) {
  const [customWorker, setCustomWorker] = useState('');
  const [customTask, setCustomTask] = useState('');

  const handleUseCustom = () => {
    if (customWorker === '' || customTask === '') {
      onSelectCustomAction(null, null);
      return;
    }
    onSelectCustomAction(parseInt(customWorker, 10), parseInt(customTask, 10));
  };

  const workers = state?.workers || [];
  const tasks = state?.tasks || [];

  return (
    <aside className="xai-sidebar">
      <div className="xai-sidebar__title">🧠 AI Decision Explainer</div>

      {!decisions ? (
        <div className="placeholder">
          <div className="placeholder__icon">🔍</div>
          <div className="placeholder__text">
            Click <strong>"Compute"</strong> to see what the Model, Greedy, and
            Heuristic strategies would each recommend for this step.
          </div>
        </div>
      ) : (
        <div className="xai-content animate-in">
          <div className="section-header" style={{ marginBottom: 8 }}>
            <span className="section-header__icon">⚔️</span> Strategy Recommendations
          </div>
          <p className="xai-hint">
            Click "Select" on the action you want to apply, or enter a custom one below.
          </p>

          {/* Model recommendation */}
          <div
            className={`decision-card ${selectedSource === 'model' ? 'decision-card--selected' : ''}`}
            onClick={() => onSelectStrategy('model')}
          >
            <div className="decision-card__strategy decision-card__strategy--model">
              🤖 Model (AI)
            </div>
            <div className="decision-card__action">{decisions.model_decision.label}</div>
            <div className="decision-card__confidence">
              {decisions.model_decision.confidence !== undefined
                ? `Confidence: ${(decisions.model_decision.confidence * 100).toFixed(1)}%`
                : ''}
            </div>
            <button
              type="button"
              className="decision-card__select-btn"
              onClick={(e) => {
                e.stopPropagation();
                onSelectStrategy('model');
              }}
            >
              {selectedSource === 'model' ? 'Selected ✓' : 'Select'}
            </button>
          </div>

          {/* Greedy recommendation */}
          <div
            className={`decision-card ${selectedSource === 'greedy' ? 'decision-card--selected' : ''}`}
            style={{ marginTop: 8 }}
            onClick={() => onSelectStrategy('greedy')}
          >
            <div className="decision-card__strategy decision-card__strategy--greedy">
              🟣 Greedy
            </div>
            <div className="decision-card__action">{decisions.greedy_decision.label}</div>
            <div className="decision-card__confidence">Best immediate reward seeker</div>
            <button
              type="button"
              className="decision-card__select-btn"
              onClick={(e) => {
                e.stopPropagation();
                onSelectStrategy('greedy');
              }}
            >
              {selectedSource === 'greedy' ? 'Selected ✓' : 'Select'}
            </button>
          </div>

          {/* Heuristic recommendation */}
          <div
            className={`decision-card ${selectedSource === 'heuristic' ? 'decision-card--selected' : ''}`}
            style={{ marginTop: 8 }}
            onClick={() => onSelectStrategy('heuristic')}
          >
            <div className="decision-card__strategy decision-card__strategy--heuristic">
              🟠 Heuristic
            </div>
            <div className="decision-card__action">{decisions.heuristic_decision.label}</div>
            <div className="decision-card__confidence">Hand-crafted priority rules</div>
            <button
              type="button"
              className="decision-card__select-btn"
              onClick={(e) => {
                e.stopPropagation();
                onSelectStrategy('heuristic');
              }}
            >
              {selectedSource === 'heuristic' ? 'Selected ✓' : 'Select'}
            </button>
          </div>

          {/* Agreement / Divergence */}
          <div style={{ marginTop: 12 }}>
            {decisions.agreement ? (
              <div className="agreement-box animate-in">
                ✅ All three strategies agree on this action!
              </div>
            ) : (
              <div className="divergence-box animate-in">
                {(decisions.divergences || []).map((d, idx) => (
                  <div key={idx}>⚠️ {d}</div>
                ))}
              </div>
            )}
          </div>

          {/* Top-K Alternatives */}
          <div style={{ marginTop: 16 }}>
            <div className="section-header" style={{ marginBottom: 8 }}>
              <span className="section-header__icon">📊</span> Model's Top Alternatives
            </div>
            <ul className="top-k-list">
              {(decisions.model_decision.top_k || []).map((alt, i) => {
                const prob = (alt.probability * 100).toFixed(1);
                return (
                  <li key={i} className="top-k-item">
                    <div className="top-k-item__bar" style={{ width: `${prob}%` }} />
                    <span className="top-k-item__label">{alt.label}</span>
                    <span className="top-k-item__prob">{prob}%</span>
                  </li>
                );
              })}
            </ul>
          </div>

          {/* Custom Action (HITL) */}
          <div
            className={`custom-action ${selectedSource === 'custom' ? 'custom-action--selected' : ''}`}
            style={{ marginTop: 16 }}
          >
            <div className="custom-action__title">🧑‍💼 Custom Action (Human-in-the-Loop)</div>
            <div className="custom-action__row">
              <select
                className="custom-action__select"
                value={customWorker}
                onChange={(e) => setCustomWorker(e.target.value)}
                title="Pick a worker"
              >
                <option value="">Worker...</option>
                {workers.map((w) => (
                  <option key={w.id} value={w.id}>
                    Worker {w.id} ({w.state})
                  </option>
                ))}
              </select>

              <select
                className="custom-action__select"
                value={customTask}
                onChange={(e) => setCustomTask(e.target.value)}
                title="Pick a task (or Rest/Nope)"
              >
                <option value="">Action...</option>
                {tasks.map((t) => (
                  <option key={t.id} value={t.id}>
                    Task {t.id} ({t.state})
                  </option>
                ))}
                <option value="20">💤 Rest</option>
                <option value="21">🚫 Nope</option>
              </select>

              <button type="button" className="btn btn--warning" onClick={handleUseCustom}>
                Use
              </button>
            </div>
            <p className="custom-action__hint">
              Pick a worker and task to override the AI. Overrides are tracked in SQLite.
            </p>
          </div>

          {/* LLM Explanation Box */}
          {(isExplaining || llmExplanation) && (
            <div className="llm-box animate-in" style={{ marginTop: 16 }}>
              <div className="llm-box__title">💬 LLM Explanation</div>
              <div className="llm-box__text">
                {isExplaining ? (
                  <span className="loading-pulse">🤔 Thinking...</span>
                ) : (
                  llmExplanation
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </aside>
  );
}
