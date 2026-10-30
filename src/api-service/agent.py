"""Race Agent: a DeepSeek tool-calling loop over WhyLap's read-only race data API.

The LLM never sees artifacts directly. It asks for tools; each tool runs the same endpoint function that serves
the HTTP API (so the agent gets exactly what the app shows), and every step is recorded for the frontend's
"working flow" view.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import monitoring
from fastapi import HTTPException

# ---------- settings (env vars override the defaults) ----------

DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
MAX_TOOL_ROUNDS = 6  # LLM calls per question; the last one is forced to answer
MAX_TOOL_OUTPUT_CHARS = 12_000  # what the LLM sees from one tool call
MAX_STEP_PREVIEW_CHARS = 1_500  # what the frontend shows for one step
MAX_ANSWER_TOKENS = 900
REQUEST_TIMEOUT_S = 45
RATE_LIMIT_PER_MINUTE = 20  # per container; the demo runs a single Cloud Run instance
KNOWLEDGE_PATH = Path(__file__).with_name("agent_knowledge.md")
INRACE_MODEL_ID = "inrace-logreg-v0.2"
AGENT_LOG = os.getenv("WHYLAP_AGENT_LOG", "1") != "0"  # one JSON line per question on stdout
LOG_TEXT_CHARS = 300  # question/answer excerpt kept in the log

# Logger that prints one JSON line per question to stdout (Cloud Run ships stdout to Cloud Logging)
log = logging.getLogger("whylap.agent")
if not log.handlers:  # uvicorn only configures its own loggers
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False

# Instructions sent as the first message of every conversation: tool use, ids, spoilers, answer style
SYSTEM_PROMPT = """You are the WhyLap Race Agent, an assistant inside an F1 prediction app.
You answer two kinds of questions:
1. Race data: forecasts, lap-by-lap win/podium probabilities, positions, tyres, results. Always call tools to get
   the numbers; never invent or estimate data. Cite the race, lap and model you used.
2. Project and engineering: how the data was cleaned, how models were trained and evaluated, the architecture,
   deployment and limitations. Call get_project_docs, and get_model_evaluation for exact metrics.

Rules:
- Race ids look like 2025_24 (season_round, two-digit round). Use list_races when you only know a name or year.
- Driver ids are lowercase Ergast ids such as max_verstappen; lap snapshots list each driver's code and id.
- Probabilities are model beliefs from historical exports, not causes. Describe changes as "the model's
  probability moved", and point to the observable inputs (position, gap, tyres, pit stops, safety car).
- Spoilers: when the user is replaying a race at a given lap, do not reveal what happens after that lap or the
  final result unless they explicitly ask for the result.
- If a tool returns an error or the data is unavailable, say so plainly.
- Be concise: a short direct answer first, then the key evidence as a few bullets. Use percentages with one
  decimal. Answer in the language the user writes in."""


# Errors the API gateway turns into HTTP codes (503 not configured, 502 upstream failure)
class AgentNotConfigured(RuntimeError):
    """No DeepSeek API key is set."""


class AgentUpstreamError(RuntimeError):
    """DeepSeek failed or returned something unusable."""


# One tool the LLM can call: name + description + JSON schema of its arguments + the Python function to run
@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    endpoint: str  # display template, e.g. "GET /api/races/{race_id}/laps/{lap}"
    run: Callable[[dict], Any]

    # OpenAI-style function definition, the format DeepSeek expects in `tools`
    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}  # fmt: skip


# ---------- knowledge ----------


# Split agent_knowledge.md on its '## name' headings: {name: text}. Backs the get_project_docs tool
def knowledge_sections() -> dict[str, str]:
    text = KNOWLEDGE_PATH.read_text(encoding="utf-8") if KNOWLEDGE_PATH.exists() else ""
    parts = re.split(r"^## (\S+)\s*$", text, flags=re.MULTILINE)
    return {name: body.strip() for name, body in zip(parts[1::2], parts[2::2], strict=True)}


# ---------- tools: thin wrappers over the existing endpoint functions ----------


# Small helper: JSON schema of an object with these properties
def _obj(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required}


RACE_ID = {"type": "string", "description": "Race id YYYY_RR, for example 2025_24"}


def build_tools(endpoints: dict[str, Callable]) -> dict[str, Tool]:
    """endpoints: the FastAPI endpoint functions from main.py, keyed by name."""

    def list_races(args):
        rows = endpoints["races"](task=None, season=args.get("season"))
        races = [{"raceId": r["raceId"], "name": r["name"], **r["capabilities"]} for r in rows]
        return {"count": len(races), "races": races}

    def prerace(args):
        return endpoints["prerace"](args["race_id"], model_id=args.get("model_id", "original"))

    def results(args):
        return endpoints["results"](args["race_id"], context="historical-analysis")

    def laps(args):
        return endpoints["laps"](args["race_id"], model_id=INRACE_MODEL_ID)

    def lap_snapshot(args):
        return endpoints["lap_snapshot"](args["race_id"], int(args["lap"]), model_id=INRACE_MODEL_ID)

    def history(args):
        return endpoints["driver_probabilities"](
            args["race_id"], args["driver_id"], through_lap=int(args["through_lap"]), model_id=INRACE_MODEL_ID
        )

    def evaluation(args):
        task = args["task"]
        model_id = args.get("model_id") or ("original" if task == "preRace" else INRACE_MODEL_ID)
        data = endpoints["evaluation"](task, model_id, split=args.get("split", "test"))
        metrics = data.get("metrics", {})
        if isinstance(metrics, dict):
            metrics = {k: v for k, v in metrics.items() if k != "calibration"}  # long bin lists, not needed to answer
        return {**data, "metrics": metrics}

    def project_docs(args):
        sections = knowledge_sections()
        name = args.get("section", "")
        if name in sections:
            return {"section": name, "text": sections[name]}
        return {"error": f"unknown section {name!r}", "available": list(sections)}

    sections = list(knowledge_sections()) or ["overview"]
    tools = [
        Tool("list_races", "List races with their id, name and whether pre-race forecasts and lap replay exist.",
             _obj({"season": {"type": "integer", "description": "Optional season filter, 2018-2025"}}, []),
             "GET /api/races", list_races),
        Tool("get_prerace_forecast",
             "Pre-race forecast for every driver: grid, predicted finish, win and podium probability.",
             _obj({"race_id": RACE_ID, "model_id": {"type": "string", "enum": ["original", "expanded"]}}, ["race_id"]),
             "GET /api/races/{race_id}/prerace", prerace),
        Tool("get_race_results", "Official finishing positions. This reveals the outcome: only use it when the user "
             "asks about the result or how a forecast compared with reality.",
             _obj({"race_id": RACE_ID}, ["race_id"]), "GET /api/races/{race_id}/results", results),
        Tool("get_replay_laps", "Which lap numbers have in-race predictions for a race.",
             _obj({"race_id": RACE_ID}, ["race_id"]), "GET /api/races/{race_id}/laps", laps),
        Tool("get_lap_snapshot", "Every driver at the end of one lap: position, gap to leader, tyre compound, tyre "
             "life, pit stops, race progress, in-race win and podium probability.",
             _obj({"race_id": RACE_ID, "lap": {"type": "integer"}}, ["race_id", "lap"]),
             "GET /api/races/{race_id}/laps/{lap}", lap_snapshot),
        Tool("get_driver_probability_history", "One driver's win and podium probability for every lap up to "
             "through_lap. Use it to find when and how much a probability changed.",
             _obj({"race_id": RACE_ID, "driver_id": {"type": "string"}, "through_lap": {"type": "integer"}},
                  ["race_id", "driver_id", "through_lap"]),
             "GET /api/races/{race_id}/drivers/{driver_id}/probs", history),
        Tool("get_model_evaluation", "Held-out test metrics for a model (Brier score, winner pick accuracy, "
             "podium metrics; in-race also by race stage) against baselines.",
             _obj({"task": {"type": "string", "enum": ["preRace", "inRace"]},
                   "model_id": {"type": "string", "description": "original | expanded | inrace-logreg-v0.2"},
                   "split": {"type": "string", "enum": ["train", "validation", "test"]}}, ["task"]),
             "GET /api/evaluation", evaluation),
        Tool("get_project_docs", "Project documentation: how data was collected and cleaned, model features and "
             "training, evaluation, architecture, versioning, deployment, limitations.",
             _obj({"section": {"type": "string", "enum": sections}}, ["section"]),
             "agent_knowledge.md#{section}", project_docs),
    ]  # fmt: skip
    return {tool.name: tool for tool in tools}


# ---------- LLM transport ----------


# Plain HTTPS POST to DeepSeek's OpenAI-compatible /chat/completions. tools=None forces a text answer
def chat(messages: list[dict], tools: list[dict] | None, api_key: str) -> dict:
    """One DeepSeek chat completion (OpenAI-compatible). Retries once on timeouts and 5xx."""
    body = {"model": DEEPSEEK_MODEL, "messages": messages, "max_tokens": MAX_ANSWER_TOKENS, "temperature": 0.2}
    if tools:
        body["tools"] = tools
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_error = ""
    for _ in range(2):
        try:
            response = httpx.post(
                f"{DEEPSEEK_BASE_URL}/chat/completions", json=body, headers=headers, timeout=REQUEST_TIMEOUT_S
            )
        except httpx.HTTPError as exc:
            last_error = f"network error: {exc.__class__.__name__}"
            continue
        if response.status_code >= 500:
            last_error = f"DeepSeek returned {response.status_code}"
            continue
        if response.status_code != 200:
            raise AgentUpstreamError(f"DeepSeek returned {response.status_code}: {response.text[:200]}")
        return response.json()
    raise AgentUpstreamError(last_error)


# ---------- agent loop ----------


# Sliding window limiter: at most N questions in the last 60 s (protects the API key budget)
class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute, self.calls, self.lock = per_minute, deque(), threading.Lock()

    def allow(self) -> bool:
        now = time.monotonic()
        with self.lock:
            while self.calls and now - self.calls[0] > 60:
                self.calls.popleft()
            if len(self.calls) >= self.per_minute:
                return False
            self.calls.append(now)
            return True


# Tool result -> compact JSON, cut at `limit` chars so one big response can't flood the LLM context
def _compact(value: Any, limit: int) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
    return text if len(text) <= limit else text[:limit] + f"... [truncated, {len(text)} chars]"


def _summary(name: str, result: Any) -> str:
    """One line for the working-flow view."""
    if isinstance(result, dict):
        if "error" in result:
            return f"Error: {result['error']}"
        if "drivers" in result:
            return f"{len(result['drivers'])} drivers"
        if "races" in result:
            return f"{result.get('count', len(result['races']))} races"
        if "history" in result:
            return f"{len(result['history'])} laps of probability history"
        if "availableLaps" in result:
            return f"laps {result['firstAvailableLap']}-{result['lastAvailableLap']}"
        if "results" in result:
            return f"{len(result['results'])} classified drivers"
        if "text" in result:
            return f"section '{result.get('section')}'"
        if "metrics" in result:
            return f"{result.get('modelId')} · {result.get('split')} split"
    return "done"


# Collapse whitespace and shorten text for the log
def _clip(text: str, limit: int = LOG_TEXT_CHARS) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def log_question(
    question: str,
    context: dict | None,
    outcome: str,
    started: float,
    result: dict | None = None,
    error: str | None = None,
) -> None:
    """Write one structured line per question. Cloud Logging parses it; `message` is the readable summary."""
    monitoring.metrics.agent[outcome] += 1
    if not AGENT_LOG:
        return
    steps = (result or {}).get("steps", [])
    tools = [{"tool": s["tool"], "endpoint": s["endpoint"], "status": s["status"], "ms": s["durationMs"]}
             for s in steps if s["kind"] == "tool"]  # fmt: skip
    usage = (result or {}).get("usage", {})
    tokens = sum(usage.values())
    ms = round((time.perf_counter() - started) * 1000)
    where = " ".join(p for p in [(context or {}).get("raceId"),
                                 f"lap {context['lap']}" if (context or {}).get("lap") else None] if p)  # fmt: skip
    summary = f"[agent] {outcome} {ms}ms {len(tools)} tool(s) {tokens} tok" + (f" {where}" if where else "")
    record = {
        "severity": "INFO" if outcome == "ok" else "WARNING",
        "message": f"{summary} | Q: {_clip(question, 120)}" + (f" | {error}" if error else ""),
        "event": "agent_query",
        "outcome": outcome,
        "model": DEEPSEEK_MODEL,
        "durationMs": ms,
        "question": _clip(question),
        "context": context or {},
        "rounds": sum(1 for s in steps if s["kind"] == "llm"),
        "tools": tools,
        "usage": usage,
        "answer": _clip(result["answer"]) if result else None,
        "error": error,
    }
    log.info(json.dumps(record, ensure_ascii=False, default=str))


# App context (race, replay lap, driver, model) as one sentence appended to the system prompt
def context_note(context: dict | None) -> str:
    if not context:
        return "The user has no race selected."
    parts = []
    if context.get("raceId"):
        parts.append(f"race {context['raceId']}" + (f" ({context['raceName']})" if context.get("raceName") else ""))
    if context.get("lap"):
        parts.append(f"replay lap {context['lap']} (do not reveal later laps or the result unless asked)")
    if context.get("driverId"):
        parts.append(f"selected driver {context['driverId']}")
    if context.get("preRaceModelId"):
        parts.append(f"pre-race model {context['preRaceModelId']}")
    return "Current app context: " + ", ".join(parts) + "." if parts else "The user has no race selected."


# The agent: owns the tools, the LLM function and the rate limiter. main.py creates one instance
class RaceAgent:
    def __init__(self, endpoints: dict[str, Callable], chat_fn: Callable = chat):
        self.tools = build_tools(endpoints)
        self.chat = chat_fn
        self.limiter = RateLimiter(RATE_LIMIT_PER_MINUTE)

    # Key read on every call, so it can be set without restarting the server
    @staticmethod
    def api_key() -> str:
        return os.getenv("DEEPSEEK_API_KEY", "").strip()

    # Backs GET /api/agent/status
    def status(self) -> dict:
        return {"configured": bool(self.api_key()), "model": DEEPSEEK_MODEL, "tools": list(self.tools)}

    # Run one tool call. Every failure becomes {"error": ...} for the LLM instead of crashing the request
    def run_tool(self, name: str, raw_args: str) -> tuple[dict, Any, bool]:
        tool = self.tools.get(name)
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError:
            return {}, {"error": "arguments were not valid JSON"}, False
        if tool is None:
            return args, {"error": f"unknown tool {name}"}, False
        try:
            return args, tool.run(args), True
        except HTTPException as exc:
            return args, {"error": exc.detail, "status": exc.status_code}, False
        except (KeyError, ValueError, TypeError) as exc:
            return args, {"error": f"bad arguments: {exc}"}, False

    # Public entry point (POST /api/agent/query): run the loop and log one line whatever the outcome
    def answer(self, question: str, context: dict | None = None, history: list[dict] | None = None) -> dict:
        started = time.perf_counter()
        try:
            result = self._answer(question, context, history)
        except AgentNotConfigured as exc:
            log_question(question, context, "not_configured", started, error=str(exc))
            raise
        except HTTPException as exc:
            log_question(question, context, "rate_limited", started, error=str(exc.detail))
            raise
        except Exception as exc:  # AgentUpstreamError and anything unexpected
            log_question(question, context, "error", started, error=f"{type(exc).__name__}: {exc}")
            raise
        log_question(question, context, "ok", started, result=result)
        return result

    # The tool-calling loop: ask the LLM, run the tools it requests, feed results back, repeat until it answers
    def _answer(self, question: str, context: dict | None, history: list[dict] | None) -> dict:
        key = self.api_key()
        if not key:
            raise AgentNotConfigured("DEEPSEEK_API_KEY is not set")
        if not self.limiter.allow():
            raise HTTPException(429, "the agent is busy; try again in a minute")

        # Conversation: system prompt + app context, the last 8 chat turns (capped at 4000 chars), the question
        messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + context_note(context)}]
        for turn in (history or [])[-8:]:
            if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                messages.append({"role": turn["role"], "content": str(turn["content"])[:4000]})
        messages.append({"role": "user", "content": question})

        # `steps` is returned to the frontend as the visible working flow
        steps: list[dict] = [{"kind": "context", "title": "Read app context", "summary": context_note(context)}]
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        schemas = [tool.schema() for tool in self.tools.values()]
        started = time.perf_counter()

        # Up to MAX_TOOL_ROUNDS LLM calls; the last one gets no tools, so it must write the answer
        for round_number in range(1, MAX_TOOL_ROUNDS + 1):
            final_round = round_number == MAX_TOOL_ROUNDS
            t0 = time.perf_counter()
            response = self.chat(messages, None if final_round else schemas, key)
            try:
                choice = response["choices"][0]
                message = choice["message"]
            except (KeyError, IndexError, TypeError) as exc:
                raise AgentUpstreamError("DeepSeek returned no message") from exc
            for k in usage:
                usage[k] += int((response.get("usage") or {}).get(k, 0))
            calls = message.get("tool_calls") or []
            steps.append({
                "kind": "llm", "title": f"Plan (round {round_number})",
                "summary": (f"Calling {', '.join(c['function']['name'] for c in calls)}" if calls
                            else "Writing the answer"),
                "durationMs": round((time.perf_counter() - t0) * 1000),
            })  # fmt: skip
            # No tool calls means the LLM wrote its final answer
            if not calls:
                answer = (message.get("content") or "").strip()
                if not answer:
                    raise AgentUpstreamError("DeepSeek returned an empty answer")
                steps.append({"kind": "answer", "title": "Answer", "summary": f"{len(answer)} characters"})
                return {
                    "answer": answer,
                    "steps": steps,
                    "model": DEEPSEEK_MODEL,
                    "usage": usage,
                    "durationMs": round((time.perf_counter() - started) * 1000),
                }

            # keep the assistant turn (DeepSeek may include reasoning_content) and answer every tool call
            messages.append({k: message[k] for k in ("role", "content", "tool_calls", "reasoning_content")
                             if k in message})  # fmt: skip
            # Run each requested tool and send its (truncated) JSON result back as a `tool` message
            for call in calls:
                name = call["function"]["name"]
                t1 = time.perf_counter()
                args, result, ok = self.run_tool(name, call["function"].get("arguments", ""))
                tool = self.tools.get(name)
                endpoint = name
                if tool:  # fill the path template with the arguments the model used
                    fields = re.findall(r"{(\w+)}", tool.endpoint)
                    endpoint = tool.endpoint.format_map({k: args.get(k, "{" + k + "}") for k in fields})
                steps.append({
                    "kind": "tool", "title": name, "tool": name, "endpoint": endpoint, "args": args,
                    "status": "ok" if ok else "error", "summary": _summary(name, result),
                    "durationMs": round((time.perf_counter() - t1) * 1000),
                    "preview": _compact(result, MAX_STEP_PREVIEW_CHARS),
                })  # fmt: skip
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": _compact(result, MAX_TOOL_OUTPUT_CHARS)})  # fmt: skip
        raise AgentUpstreamError("the agent did not finish")  # unreachable: the last round has no tools
