import React from 'react';

export default function TasksGrid({ tasks = [] }) {
  return (
    <section>
      <div className="section-header">
        <span className="section-header__icon">📋</span> Tasks ({tasks.length})
      </div>
      <div className="tasks-grid">
        {tasks.map((task) => {
          const progressPercent = Math.round(task.progress * 100);
          const workerText =
            task.assigned_worker !== null ? `Worker ${task.assigned_worker}` : '—';

          return (
            <div key={task.id} className="task-card" data-state={task.state}>
              <div className="task-card__header">
                <span className="task-card__name">📋 Task {task.id}</span>
                <span className="task-card__state" data-state={task.state}>
                  {task.state}
                </span>
              </div>
              <div className="task-card__worker">Assigned: {workerText}</div>
              <div className="progress-bar">
                <div
                  className="progress-bar__fill"
                  style={{ width: `${progressPercent}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
