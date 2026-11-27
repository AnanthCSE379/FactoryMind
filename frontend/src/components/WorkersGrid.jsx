import React from 'react';

export default function WorkersGrid({ workers = [] }) {
  return (
    <section>
      <div className="section-header">
        <span className="section-header__icon">👷</span> Workers ({workers.length})
      </div>
      <div className="workers-grid">
        {workers.map((worker) => {
          const healthPercent = Math.round(worker.health * 100);
          let healthColor = 'var(--color-healthy)';
          if (healthPercent < 30) healthColor = 'var(--color-danger)';
          else if (healthPercent < 60) healthColor = 'var(--color-warning)';

          const taskText =
            worker.assigned_task !== null ? `→ Task ${worker.assigned_task}` : '—';

          return (
            <div key={worker.id} className="worker-card" data-state={worker.state}>
              <div className="worker-card__header">
                <span className="worker-card__name">👷 Worker {worker.id}</span>
                <span className="worker-card__state" data-state={worker.state}>
                  {worker.state}
                </span>
              </div>
              <div className="worker-card__task">Task: {taskText}</div>
              <div className="health-bar">
                <div
                  className="health-bar__fill"
                  style={{ width: `${healthPercent}%`, background: healthColor }}
                />
              </div>
              <div className="health-bar__label">{healthPercent}%</div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
