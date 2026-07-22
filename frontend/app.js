/* ============================================================
   FactoryMind — Frontend Application Logic (app.js)
   ============================================================
   
   Hey! This file is the brain of the frontend. Here's how it works:
   
   1. On page load, we fetch the current factory state from the backend
   2. We render all the worker cards and task cards
   3. When the user clicks "Compute Decisions", we ask the backend
      to run all 3 strategies (Model, Greedy, Heuristic) and show 
      their recommendations in the XAI sidebar
   4. The user picks one of the 3 strategies OR enters a custom
      action (that's the HITL part!)
   5. Clicking "Apply & Step" sends that action to the backend,
      which advances the simulation by one step
   6. Optionally, clicking "LLM Explain" asks a large language model
      to explain the strategies' recommendations in plain English
   
   No frameworks here — just good old vanilla JavaScript!
   ============================================================ */

// ---- Where our backend lives ----
// Since we're served from the same FastAPI server, we can use relative URLs!
const API_BASE = '';

// ---- Global state that we track on the frontend side ----
let currentState = null;        // The latest factory floor state from the backend
let currentDecisions = null;    // The latest XAI comparison (model vs greedy vs heuristic)
let selectedAction = null;      // Which action the user has chosen to apply
let selectedSource = null;      // Where that action came from ("model", "greedy", "heuristic", "custom")

// ============================================================
// SECTION 1: Fetching data from the backend
// ============================================================

// This talks to our FastAPI backend and handles errors gracefully
async function apiFetch(endpoint, method = 'GET', body = null) {
    try {
        const options = {
            method,
            headers: { 'Content-Type': 'application/json' },
        };
        if (body) {
            options.body = JSON.stringify(body);
        }
        const response = await fetch(`${API_BASE}${endpoint}`, options);
        if (!response.ok) {
            throw new Error(`API error: ${response.status} ${response.statusText}`);
        }
        return await response.json();
    } catch (error) {
        console.error(`Failed to call ${endpoint}:`, error);
        showToast(`Error: ${error.message}`, 'error');
        return null;
    }
}

// ============================================================
// SECTION 2: Rendering the factory floor
// ============================================================

// This builds a single worker card's HTML
// Each worker shows their name, state, assigned task, and a health bar
function renderWorkerCard(worker) {
    const healthPercent = Math.round(worker.health * 100);
    
    // Color the health bar based on how healthy the worker is:
    // Green = doing great, Orange = getting tired, Red = about to collapse
    let healthColor = 'var(--color-healthy)';
    if (healthPercent < 30) healthColor = 'var(--color-danger)';
    else if (healthPercent < 60) healthColor = 'var(--color-warning)';

    // Show which task they're on, or a dash if they're not doing anything
    const taskText = worker.assigned_task !== null 
        ? `→ Task ${worker.assigned_task}` 
        : '—';

    return `
        <div class="worker-card animate-in" data-state="${worker.state}">
            <div class="worker-card__header">
                <span class="worker-card__name">👷 Worker ${worker.id}</span>
                <span class="worker-card__state" data-state="${worker.state}">${worker.state}</span>
            </div>
            <div class="worker-card__task">Task: ${taskText}</div>
            <div class="health-bar">
                <div class="health-bar__fill" style="width:${healthPercent}%; background:${healthColor};"></div>
            </div>
            <div class="health-bar__label">${healthPercent}%</div>
        </div>
    `;
}

// This builds a single task card's HTML
function renderTaskCard(task) {
    const progressPercent = Math.round(task.progress * 100);
    
    // Who's working on this task? Nobody? Show a dash.
    const workerText = task.assigned_worker !== null 
        ? `Worker ${task.assigned_worker}` 
        : '—';

    return `
        <div class="task-card animate-in" data-state="${task.state}">
            <div class="task-card__header">
                <span class="task-card__name">📋 Task ${task.id}</span>
                <span class="task-card__state" data-state="${task.state}">${task.state}</span>
            </div>
            <div class="task-card__worker">Assigned: ${workerText}</div>
            <div class="progress-bar">
                <div class="progress-bar__fill" style="width:${progressPercent}%;"></div>
            </div>
        </div>
    `;
}

// Rebuilds the entire dashboard with fresh data
function renderDashboard(state) {
    // Update the step counter at the top
    // (The env counts DOWN from 4000, so we flip it for human readability)
    const stepsDone = state.total_steps - state.step_count;
    document.getElementById('step-info').textContent = `Step: ${stepsDone} / ${state.total_steps}`;

    // Render all 10 worker cards
    const workersGrid = document.getElementById('workers-grid');
    workersGrid.innerHTML = state.workers.map(renderWorkerCard).join('');

    // Render all 20 task cards
    const tasksGrid = document.getElementById('tasks-grid');
    tasksGrid.innerHTML = state.tasks.map(renderTaskCard).join('');
}

// ============================================================
// SECTION 3: The XAI Sidebar — Strategy Comparison
// ============================================================

// After clicking "Compute Decisions", this fills in the XAI sidebar
// with what each strategy recommends
function renderDecisions(decisions) {
    // Hide the placeholder, show the real content
    document.getElementById('xai-placeholder').style.display = 'none';
    document.getElementById('xai-content').style.display = 'block';

    // --- Model's decision ---
    document.getElementById('model-action').textContent = decisions.model_decision.label;
    const confidence = decisions.model_decision.confidence;
    document.getElementById('model-confidence').textContent = 
        confidence !== undefined 
            ? `Confidence: ${(confidence * 100).toFixed(1)}%` 
            : '';

    // --- Greedy's decision ---
    document.getElementById('greedy-action').textContent = decisions.greedy_decision.label;

    // --- Heuristic's decision ---
    document.getElementById('heuristic-action').textContent = decisions.heuristic_decision.label;

    // --- Agreement or Divergence? ---
    // This is really important for XAI — do all strategies agree or not?
    const divSection = document.getElementById('divergence-section');
    if (decisions.agreement) {
        divSection.innerHTML = `
            <div class="agreement-box animate-in">
                ✅ All three strategies agree on this action!
            </div>
        `;
    } else {
        const divTexts = decisions.divergences.map(d => `<div>⚠️ ${d}</div>`).join('');
        divSection.innerHTML = `
            <div class="divergence-box animate-in">${divTexts}</div>
        `;
    }

    // --- Model's Top K alternatives ---
    // Shows the model's probability distribution over its best options
    const topKList = document.getElementById('top-k-list');
    const topK = decisions.model_decision.top_k || [];
    topKList.innerHTML = topK.map((alt, i) => {
        const prob = (alt.probability * 100).toFixed(1);
        return `
            <li class="top-k-item animate-in" style="animation-delay:${i * 0.05}s">
                <div class="top-k-item__bar" style="width:${prob}%"></div>
                <span class="top-k-item__label">${alt.label}</span>
                <span class="top-k-item__prob">${prob}%</span>
            </li>
        `;
    }).join('');

    // --- Populate the custom action dropdowns ---
    // So the user can build their own Worker→Task assignment for HITL
    populateCustomActionDropdowns();

    // Enable the "Apply & Step" and "LLM Explain" buttons now that we have decisions
    document.getElementById('btn-apply').disabled = false;
    document.getElementById('btn-explain').disabled = false;

    // Auto-select the model's choice by default (user can change it)
    selectDecision('model');

    // Hide the LLM box if it was showing from a previous step
    document.getElementById('llm-box').style.display = 'none';
}

// ============================================================
// SECTION 4: Action Selection — the user picks what to do
// ============================================================

// When the user clicks "Select" on one of the strategy cards,
// this highlights it and stores the action they want to apply
function selectDecision(source) {
    // Clear all "selected" highlights first
    document.querySelectorAll('.decision-card').forEach(card => {
        card.classList.remove('decision-card--selected');
    });

    // Highlight the chosen card
    const cardId = `card-${source}`;
    document.getElementById(cardId).classList.add('decision-card--selected');

    // Store the actual action integer that this strategy recommended
    if (source === 'model') {
        selectedAction = currentDecisions.model_decision.action;
    } else if (source === 'greedy') {
        selectedAction = currentDecisions.greedy_decision.action;
    } else if (source === 'heuristic') {
        selectedAction = currentDecisions.heuristic_decision.action;
    }
    selectedSource = source;

    // Re-enable the Apply button since we now have a valid selection
    document.getElementById('btn-apply').disabled = false;
}

// This handles the HITL custom action — the user manually picks a Worker and Task
function selectCustomAction() {
    const workerSelect = document.getElementById('custom-worker');
    const taskSelect = document.getElementById('custom-task');
    
    const workerVal = workerSelect.value;
    const taskVal = taskSelect.value;
    
    if (workerVal === '' || taskVal === '') {
        showToast('Please select both a worker and an action!', 'error');
        return;
    }

    // Build the flat action integer: worker_id * 22 + task_id
    // (This matches the Discrete(220) action space the model uses)
    const workerId = parseInt(workerVal);
    const taskId = parseInt(taskVal);
    const actionInt = workerId * 22 + taskId;

    // Check if this action is valid (not masked out)
    const masks = currentDecisions?.context ? true : true; // We'll let the backend validate

    selectedAction = actionInt;
    selectedSource = 'custom';

    // Clear strategy card selections and show a toast
    document.querySelectorAll('.decision-card').forEach(card => {
        card.classList.remove('decision-card--selected');
    });

    showToast(`Custom action: Worker ${workerId} → ${taskId < 20 ? 'Task ' + taskId : taskId === 20 ? 'Rest' : 'Nope'}`, 'success');
    document.getElementById('btn-apply').disabled = false;
}

// Populate the worker/task dropdowns so the user can build a custom HITL action
function populateCustomActionDropdowns() {
    const workerSelect = document.getElementById('custom-worker');
    const taskSelect = document.getElementById('custom-task');
    
    // Reset them
    workerSelect.innerHTML = '<option value="">Worker...</option>';
    taskSelect.innerHTML = '<option value="">Action...</option>';

    // Add all 10 workers
    for (let i = 0; i < 10; i++) {
        const w = currentState?.workers?.[i];
        const stateLabel = w ? ` (${w.state})` : '';
        workerSelect.innerHTML += `<option value="${i}">Worker ${i}${stateLabel}</option>`;
    }

    // Add all 20 tasks + Rest + Nope
    for (let i = 0; i < 20; i++) {
        const t = currentState?.tasks?.[i];
        const stateLabel = t ? ` (${t.state})` : '';
        taskSelect.innerHTML += `<option value="${i}">Task ${i}${stateLabel}</option>`;
    }
    taskSelect.innerHTML += '<option value="20">💤 Rest</option>';
    taskSelect.innerHTML += '<option value="21">🚫 Nope</option>';
}

// ============================================================
// SECTION 5: Button Handlers — where user clicks meet actions
// ============================================================

// "Compute Decisions" — ask all 3 strategies what they'd do right now
async function handleCompute() {
    const btn = document.getElementById('btn-compute');
    btn.disabled = true;
    btn.textContent = '⏳ Computing...';

    const decisions = await apiFetch('/api/compute', 'POST');
    if (decisions) {
        currentDecisions = decisions;
        renderDecisions(decisions);
    }

    btn.disabled = false;
    btn.textContent = '🧠 Compute Decisions';
}

// "Apply & Step" — take the selected action and advance the sim by one step
async function handleApply() {
    if (selectedAction === null) {
        showToast('No action selected! Click "Compute" first, then pick one.', 'error');
        return;
    }

    const btn = document.getElementById('btn-apply');
    btn.disabled = true;
    btn.textContent = '⏳ Applying...';

    const result = await apiFetch('/api/apply', 'POST', {
        action: selectedAction,
        source: selectedSource,
    });

    if (result) {
        // Update the dashboard with the new state
        currentState = result.state;
        renderDashboard(currentState);

        // Show the reward from this action
        const rewardSection = document.getElementById('reward-section');
        const rewardInfo = document.getElementById('reward-info');
        rewardSection.style.display = 'block';

        const rewardVal = result.reward.toFixed(4);
        const isNeg = result.reward < 0;
        rewardInfo.innerHTML = `
            <span class="reward-info__label">
                Action applied: <strong>${selectedSource}</strong> (Action #${selectedAction})
            </span>
            <span class="reward-info__value ${isNeg ? 'reward-info__value--negative' : ''}">
                Reward: ${rewardVal}
            </span>
        `;

        // Check if the simulation is over
        if (result.terminated) {
            showToast('🏁 Simulation complete! All steps used up.', 'success');
        }

        // Reset the XAI sidebar so the user needs to compute again for the new state
        document.getElementById('xai-placeholder').style.display = 'flex';
        document.getElementById('xai-content').style.display = 'none';
        selectedAction = null;
        selectedSource = null;
        currentDecisions = null;
    }

    btn.disabled = true;  // Stays disabled until next compute
    btn.textContent = '⏭ Apply & Step';
}

// "LLM Explain" — ask the LLM to break down the strategies' recommendations
async function handleExplain() {
    if (!currentDecisions) {
        showToast('Compute decisions first before asking for an explanation!', 'error');
        return;
    }

    const btn = document.getElementById('btn-explain');
    btn.disabled = true;
    btn.textContent = '⏳ Asking LLM...';

    // Show the LLM box with a loading state
    const llmBox = document.getElementById('llm-box');
    const llmText = document.getElementById('llm-text');
    llmBox.style.display = 'block';
    llmText.innerHTML = '<span class="loading-pulse">🤔 Thinking...</span>';

    // We need to clean the decisions data before sending — remove numpy arrays etc.
    // The backend expects the benchmark_result in a specific shape
    const cleanDecisions = {
        model_decision: {
            ...currentDecisions.model_decision,
            // Remove all_probabilities since it's a huge array and the LLM doesn't need it
        },
        greedy_decision: currentDecisions.greedy_decision,
        heuristic_decision: currentDecisions.heuristic_decision,
        agreement: currentDecisions.agreement,
        divergences: currentDecisions.divergences,
        context: currentDecisions.context,
    };

    const result = await apiFetch('/api/explain', 'POST', {
        benchmark_result: cleanDecisions,
    });

    if (result && result.explanation) {
        llmText.textContent = result.explanation;
    } else {
        llmText.textContent = 'Could not get an explanation. Check your API key and try again.';
    }

    btn.disabled = false;
    btn.textContent = '💬 LLM Explain';
}

// "Reset" — start the factory over with new random values
async function handleReset() {
    const btn = document.getElementById('btn-reset');
    btn.disabled = true;

    const state = await apiFetch('/api/reset', 'POST');
    if (state) {
        currentState = state;
        renderDashboard(state);

        // Clear the XAI sidebar
        document.getElementById('xai-placeholder').style.display = 'flex';
        document.getElementById('xai-content').style.display = 'none';
        document.getElementById('reward-section').style.display = 'none';
        document.getElementById('llm-box').style.display = 'none';
        selectedAction = null;
        selectedSource = null;
        currentDecisions = null;

        showToast('🔄 Factory reset! New random scenario loaded.', 'success');
    }

    btn.disabled = false;
}

// ============================================================
// SECTION 6: Toast notifications — little feedback popups
// ============================================================

function showToast(message, type = 'success') {
    // Remove any existing toast
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();

    const toast = document.createElement('div');
    toast.className = `toast toast--${type}`;
    toast.textContent = message;
    document.body.appendChild(toast);

    // Auto-dismiss after 3 seconds
    setTimeout(() => {
        toast.style.opacity = '0';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

// ============================================================
// SECTION 7: Wire everything up when the page loads
// ============================================================

document.addEventListener('DOMContentLoaded', async () => {
    // Hook up all the buttons to their handlers
    document.getElementById('btn-compute').addEventListener('click', handleCompute);
    document.getElementById('btn-apply').addEventListener('click', handleApply);
    document.getElementById('btn-explain').addEventListener('click', handleExplain);
    document.getElementById('btn-reset').addEventListener('click', handleReset);

    // Load the initial state from the backend
    const state = await apiFetch('/api/state');
    if (state) {
        currentState = state;
        renderDashboard(state);
    }
});
