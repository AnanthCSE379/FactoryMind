import React, { useCallback, useEffect, useState } from 'react';
import { api } from './api.js';
import ControlBar from './components/ControlBar.jsx';
import WorkersGrid from './components/WorkersGrid.jsx';
import TasksGrid from './components/TasksGrid.jsx';
import XaiSidebar from './components/XaiSidebar.jsx';
import SimulationsModal from './components/SimulationsModal.jsx';

export default function App() {
  const [state, setState] = useState(null);
  const [decisions, setDecisions] = useState(null);
  const [selectedAction, setSelectedAction] = useState(null);
  const [selectedSource, setSelectedSource] = useState(null);
  const [lastResult, setLastResult] = useState(null);
  const [llmExplanation, setLlmExplanation] = useState('');

  const [isComputing, setIsComputing] = useState(false);
  const [isApplying, setIsApplying] = useState(false);
  const [isExplaining, setIsExplaining] = useState(false);
  const [isResetting, setIsResetting] = useState(false);

  const [simulations, setSimulations] = useState([]);
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [toast, setToast] = useState(null);

  const showToast = useCallback((message, type = 'success') => {
    setToast({ message, type, id: Date.now() });
  }, []);

  useEffect(() => {
    if (!toast) return undefined;
    const timer = setTimeout(() => setToast(null), 3200);
    return () => clearTimeout(timer);
  }, [toast]);

  const refreshSimulations = useCallback(async () => {
    try {
      const list = await api.listSimulations();
      setSimulations(list);
    } catch (err) {
      showToast(`Failed to load saved simulations: ${err.message}`, 'error');
    }
  }, [showToast]);

  useEffect(() => {
    async function bootstrap() {
      try {
        const [initialState, savedList] = await Promise.all([
          api.getState(),
          api.listSimulations(),
        ]);
        setState(initialState);
        setSimulations(savedList);
      } catch (err) {
        showToast(`Failed to connect to backend: ${err.message}`, 'error');
      }
    }
    bootstrap();
  }, [showToast]);

  const clearDecisionState = () => {
    setDecisions(null);
    setSelectedAction(null);
    setSelectedSource(null);
    setLlmExplanation('');
  };

  const handleCompute = async () => {
    setIsComputing(true);
    try {
      const result = await api.computeDecisions();
      setDecisions(result);
      setSelectedAction(result.model_decision.action);
      setSelectedSource('model');
      setLlmExplanation('');
    } catch (err) {
      showToast(`Compute failed: ${err.message}`, 'error');
    } finally {
      setIsComputing(false);
    }
  };

  const handleSelectStrategy = (source) => {
    if (!decisions) return;
    if (source === 'model') setSelectedAction(decisions.model_decision.action);
    else if (source === 'greedy') setSelectedAction(decisions.greedy_decision.action);
    else if (source === 'heuristic') setSelectedAction(decisions.heuristic_decision.action);
    setSelectedSource(source);
  };

  const handleSelectCustomAction = (workerId, taskId) => {
    if (workerId === null || taskId === null) {
      showToast('Please select both a worker and an action!', 'error');
      return;
    }
    const actionInt = workerId * 22 + taskId;
    setSelectedAction(actionInt);
    setSelectedSource('custom');
    const targetLabel =
      taskId < 20 ? `Task ${taskId}` : taskId === 20 ? 'Rest' : 'Nope';
    showToast(`Custom action: Worker ${workerId} → ${targetLabel}`, 'success');
  };

  const handleApply = async () => {
    if (selectedAction === null) {
      showToast('Compute decisions first, then pick an action.', 'error');
      return;
    }
    setIsApplying(true);
    try {
      const result = await api.applyAction(selectedAction, selectedSource || 'model');
      setState(result.state);
      setLastResult({
        action: selectedAction,
        label: result.label,
        source: selectedSource || 'model',
        reward: result.reward,
      });
      clearDecisionState();

      if (result.terminated) {
        showToast('🏁 Simulation complete! All steps used up.', 'success');
      }
    } catch (err) {
      showToast(`Apply failed: ${err.message}`, 'error');
    } finally {
      setIsApplying(false);
    }
  };

  const handleExplain = async () => {
    if (!decisions) return;
    setIsExplaining(true);
    setLlmExplanation('');
    try {
      const cleanDecisions = {
        model_decision: { ...decisions.model_decision },
        greedy_decision: decisions.greedy_decision,
        heuristic_decision: decisions.heuristic_decision,
        agreement: decisions.agreement,
        divergences: decisions.divergences,
        context: decisions.context,
      };
      const result = await api.explainDecisions(cleanDecisions);
      setLlmExplanation(result.explanation);
    } catch (err) {
      setLlmExplanation(
        'Could not get an explanation. Make sure Ollama is running locally (ollama serve).'
      );
      showToast(`LLM Explain failed: ${err.message}`, 'error');
    } finally {
      setIsExplaining(false);
    }
  };

  const handleReset = async () => {
    setIsResetting(true);
    try {
      const freshState = await api.resetSimulation();
      setState(freshState);
      setLastResult(null);
      clearDecisionState();
      showToast('🔄 Factory reset! New random scenario loaded.', 'success');
    } catch (err) {
      showToast(`Reset failed: ${err.message}`, 'error');
    } finally {
      setIsResetting(false);
    }
  };

  const handleSaveSimulation = async (name, saveAsNew) => {
    try {
      const saved = await api.saveSimulation(name, saveAsNew);
      const updatedState = await api.getState();
      setState(updatedState);
      await refreshSimulations();
      showToast(`💾 Saved simulation "${saved.name}" to SQLite!`, 'success');
    } catch (err) {
      showToast(`Save failed: ${err.message}`, 'error');
    }
  };

  const handleLoadSimulation = async (simId) => {
    try {
      const loaded = await api.loadSimulation(simId);
      setState(loaded.state);
      setLastResult(null);
      clearDecisionState();
      setIsModalOpen(false);
      showToast(`▶ Loaded "${loaded.simulation.name}" (Step ${loaded.simulation.steps_done})`, 'success');
    } catch (err) {
      showToast(`Load failed: ${err.message}`, 'error');
    }
  };

  const handleDeleteSimulation = async (simId) => {
    try {
      await api.deleteSimulation(simId);
      const [updatedState] = await Promise.all([api.getState(), refreshSimulations()]);
      setState(updatedState);
      showToast('🗑 Simulation deleted from SQLite.', 'success');
    } catch (err) {
      showToast(`Delete failed: ${err.message}`, 'error');
    }
  };

  return (
    <div id="app">
      <ControlBar
        state={state}
        isComputing={isComputing}
        isApplying={isApplying}
        isExplaining={isExplaining}
        isResetting={isResetting}
        canApply={selectedAction !== null}
        canExplain={Boolean(decisions)}
        savedCount={simulations.length}
        onCompute={handleCompute}
        onApply={handleApply}
        onExplain={handleExplain}
        onOpenSimulations={() => setIsModalOpen(true)}
        onReset={handleReset}
      />

      <main className="dashboard">
        <WorkersGrid workers={state?.workers || []} />
        <TasksGrid tasks={state?.tasks || []} />

        {lastResult && (
          <section className="animate-in">
            <div className="section-header">
              <span className="section-header__icon">🎯</span> Last Action Result
            </div>
            <div className="reward-info">
              <span className="reward-info__label">
                Applied via <strong>{lastResult.source}</strong>: {lastResult.label} (Action #{lastResult.action})
              </span>
              <span
                className={`reward-info__value ${
                  lastResult.reward < 0 ? 'reward-info__value--negative' : ''
                }`}
              >
                Reward: {lastResult.reward.toFixed(4)}
              </span>
            </div>
          </section>
        )}
      </main>

      <XaiSidebar
        state={state}
        decisions={decisions}
        selectedSource={selectedSource}
        llmExplanation={llmExplanation}
        isExplaining={isExplaining}
        onSelectStrategy={handleSelectStrategy}
        onSelectCustomAction={handleSelectCustomAction}
      />

      <SimulationsModal
        isOpen={isModalOpen}
        activeSimulation={state?.active_simulation || null}
        simulations={simulations}
        onClose={() => setIsModalOpen(false)}
        onSave={handleSaveSimulation}
        onLoad={handleLoadSimulation}
        onDelete={handleDeleteSimulation}
        onRefresh={refreshSimulations}
      />

      {toast && (
        <div key={toast.id} className={`toast toast--${toast.type}`}>
          {toast.message}
        </div>
      )}
    </div>
  );
}
