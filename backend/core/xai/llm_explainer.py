"""
External LLM Explainer Module — Powered by Ollama (local).

Sends the XAI benchmark comparison to a locally running Ollama model
and returns a plain-English explanation of the scheduling decision.

No API keys. No cloud. Just Ollama running on your machine.
Make sure Ollama is running before clicking "LLM Explain":
    ollama serve
    ollama pull llama3.2:1b
"""

import json
import urllib.request
import urllib.error
from typing import Optional


# ---------------------------------------------------------------------------
# System prompt — tells the model what role it's playing
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are FactoryMind's AI Explainer. Explain Reinforcement Learning scheduling \
decisions in plain English for a factory floor manager. Be concise (2-4 sentences). \
Reference specific workers and tasks by number. Explain WHY the model may have \
diverged from simpler strategies. If all strategies agree, say so briefly. \
Use simple language a non-technical manager can understand."""


# ---------------------------------------------------------------------------
# Prompt builder — turns the benchmark dict into a clean text prompt
# ---------------------------------------------------------------------------

def build_user_prompt(benchmark_result: dict) -> str:
    """
    Takes the structured comparison from HeuristicBenchmark.compare()
    and turns it into a compact text prompt for the LLM.
    We keep it short on purpose — llama3.2:1b has a small context window.
    """
    model = benchmark_result.get("model_decision", {})
    greedy = benchmark_result.get("greedy_decision", {})
    heuristic = benchmark_result.get("heuristic_decision", {})
    divergences = benchmark_result.get("divergences", [])
    context = benchmark_result.get("context", {})

    lines = []
    lines.append(f"Model chose: {model.get('label', '?')} (confidence: {model.get('confidence', 0):.0%})")
    lines.append(f"Greedy chose: {greedy.get('label', '?')}")
    lines.append(f"Heuristic chose: {heuristic.get('label', '?')}")

    if divergences:
        lines.append("Divergences: " + " | ".join(divergences))
    else:
        lines.append("All three strategies agreed.")

    # Only include workers with interesting states (not just Available at full health)
    # so we don't blow up the small context window with boring data
    interesting = []
    for key, info in context.items():
        w_num = key.replace("worker_", "")
        health_pct = int(info.get("health", 1.0) * 100)
        state = info.get("state", "?")
        if state != "Available" or health_pct < 90:
            interesting.append(f"Worker {w_num}: {state} {health_pct}%")
    if interesting:
        lines.append("Workers: " + ", ".join(interesting))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main explainer class
# ---------------------------------------------------------------------------

class LLMExplainer:
    """
    Sends structured XAI data to a local Ollama model and returns a
    plain-English explanation of the scheduling decision.

    Usage:
        explainer = LLMExplainer()
        explanation = explainer.explain_sync(benchmark_result)
    """

    def __init__(
        self,
        # We keep provider/api_key params so old constructor calls don't crash
        provider: str = "ollama",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
    ):
        # Ignore provider and api_key — we're going fully local now
        self.model = model or "llama3.2:1b"
        self.ollama_url = ollama_url
        print(f"[LLMExplainer] Using Ollama at {self.ollama_url} with model '{self.model}'")

    def explain_sync(self, benchmark_result: dict) -> str:
        """
        Calls Ollama synchronously and returns the explanation text.
        Raises a clear, friendly error if Ollama isn't running.
        """
        user_prompt = build_user_prompt(benchmark_result)

        # Ollama's /api/chat endpoint — same shape as OpenAI's chat API
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            "stream": False,   # We want the full response at once, not token-by-token
            "options": {
                "temperature": 0.3,   # Low temp = more focused, less random
                "num_predict": 200,   # Keep it short — we don't need an essay
            }
        }

        url = f"{self.ollama_url}/api/chat"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                # Ollama response shape: { "message": { "content": "..." }, ... }
                return result["message"]["content"].strip()

        except urllib.error.URLError as e:
            # This means Ollama isn't running — give a super clear message
            raise ConnectionError(
                f"Could not reach Ollama at {self.ollama_url}. "
                f"Make sure it's running with: 'ollama serve'\n"
                f"Original error: {e}"
            )
        except KeyError:
            raise RuntimeError(
                f"Unexpected response from Ollama. "
                f"Make sure the model is pulled: 'ollama pull {self.model}'"
            )

    async def explain(self, benchmark_result: dict) -> str:
        """
        Async wrapper — runs the sync call in a thread so it doesn't block FastAPI.
        """
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.explain_sync, benchmark_result)
