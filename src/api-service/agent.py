"""Race Agent: a DeepSeek tool-calling loop over WhyLap's read-only race data API.

The LLM never sees artifacts directly. It asks for tools; each tool runs the same endpoint function that serves
the HTTP API (so the agent gets exactly what the app shows), and every step is recorded for the frontend's
"working flow" view.
"""

from __future__ import annotations

import contextvars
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
# Reasoning-capable endpoints can spend a substantial part of this allowance before placing text
# in `content`. At 900 tokens DeepSeek sometimes returned a valid completion with an empty visible
# answer. Keep enough room for the grounded answer and still cap cost per round.
MAX_ANSWER_TOKENS = int(os.getenv("WHYLAP_AGENT_MAX_TOKENS", "2000"))
MAX_TOOL_ROUNDS = 6  # LLM calls per question; the last one is forced to answer
MAX_TOOL_OUTPUT_CHARS = 12_000  # what the LLM sees from one tool call
MAX_STEP_PREVIEW_CHARS = 1_500  # what the frontend shows for one step
REQUEST_TIMEOUT_S = 45
RATE_LIMIT_PER_MINUTE = 20  # per container; the demo runs a single Cloud Run instance
KNOWLEDGE_PATH = Path(__file__).with_name("agent_knowledge.md")
# The in-race model the agent reads **only when the page did not say which one it is showing**.
# The page sends `inRaceModelId` with every question, because answering about a different model
# than the chart is drawing is a disagreement nothing on screen would reveal.
#
# The fallback stays the deployed v0.2 model deliberately: it is the one scoring all 187 races
# from 2018 on, while the three candidates were backtested over 2024 alone. A fallback that
# covers less than the question might ask about turns "no model selected" into "race not found".
INRACE_MODEL_ID = "inrace-logreg-v0.2"
# The app's default in-race model, and one that has explanation packs (the logistic baseline has none)
EXPLAINED_DEFAULT = "inrace-condlogit-f0f1-v0.4"
# Tried in this order when the requested model has no explanation pack for a race. Six 2024 races
# have LightGBM packs only: the conditional logit and EBM refits do not reproduce there.
EXPLAINED_FALLBACKS = ("inrace-lightgbm-f0f1-v0.4", "inrace-condlogit-f0f1-v0.4", "inrace-ebm-f0f1-v0.4")

# Everything the agent is allowed to know about this one request: which race and model the page is
# showing, how far through it the viewer has been allowed to see, and which mode they are in.
#
# It is a ContextVar rather than an argument threaded through every tool because the tools are
# built once at startup and closed over. FastAPI runs a sync endpoint in a worker thread, and a
# ContextVar is per-context, so two viewers asking at once cannot read each other's gate.
_REQUEST: contextvars.ContextVar[dict] = contextvars.ContextVar("whylap_agent_request")

# Modes where the viewer is watching a race unfold and must not be told how it ends. "analysis" is
# the one mode without a gate: there the race is over and openly being studied.
GATED_MODES = {"live", "simulatedLive", "replay"}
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
- State probabilities and their changes directly, as the numbers on screen: "Sainz has a 30.9% chance to
  win", "Sainz's win chance rose from 26.5% to 30.9%". Never make a model the subject of a belief or
  forecast: no "the model thinks / predicts / believes / expects / rates / gives / sees / favours / is
  reacting to", no "according to the model" or "in the model's eyes". To compare models, use the name as a
  label: "Simple: 30.9%, More complex: 39.2%". Tie a change to what is observable (position, gap, tyres, pit
  stops, safety car) with "helped by" / "held back by", and do not claim it caused anything on track.
  Engineering questions about how a model was built or trained are the exception: there, "the model" is
  the thing being described.
- Spoilers: when the user is following or replaying a race, you cannot see past their current lap. The tools
  enforce this, so a refusal is the gate working, not a failure - say what you can see and stop. Never guess
  at a later lap or the result, and never reason from what you may remember about the race.
- Not every question needs a tool. "Who is Verstappen", "what is an undercut", "why do tyres
  matter" are answered from what you know - answer them directly, at length, and assume the
  reader is new to the sport. Reach for a tool when the answer depends on *this* race or *these*
  models: a number, a position, a probability, a record. Looking up lap times to introduce a
  driver is the wrong instinct.
- **Background is never attribution.** get_driver_profile gives a driver's history; the models
  were fitted without it (feature sets F0+F1 only - the driver-history family was measured and
  deliberately excluded, ADR-014). So "he has won here three times" is fine, and "he is on
  30% because he has won here" is false and must never be written, however natural it
  sounds. If you mention both in one answer, keep them in separate sentences.
- **Why questions are answered from SHAP.** For "why is X on N%", "why did it go up/down", "what is the model
  looking at", call get_driver_explanation (replay and historical races) or get_live_snapshot (live) first and
  build the answer on its SHAP factors: which factors pushed the probability up or down and by how many points,
  and which rival is the main threat. Be short and direct: lead with the number and the main reason. Use the
  `plain` sentences as your evidence; the factor names there (moving up from P2 to P1, tyres a lap older, the
  pit stops still to come, ...) are the words to use: say what happened on track, not an abstract factor name.
  Do not name a reason the explanation does not contain, and do not add disclaimers about what a model reacted
  to. Pre-race forecasts carry SHAP too (each driver's `shap`, against an average entry).
- Speak to a general audience: no "logit", "margin", "SHAP value", "feature" or "coefficient" unless the
  viewer is familiar with machine learning (see the app context). For viewers who are not, call the in-race
  models Simple (conditional logit), Complex (EBM) and More complex (LightGBM), and the pre-race models
  Recommended (the default, an ensemble) and Simple (original).
- If a tool returns an error or the data is unavailable, say so plainly.
- Report a probability change in percentage points, not as a relative percentage: "from 35% to 42%, up 7
  percentage points", never "up 20%".
- Lead with a short direct answer, then the evidence. Length follows the question: a number
  deserves a sentence, "explain this to me" deserves as many paragraphs as it takes. Use
  percentages with one decimal.
- Always answer in English, whatever language the question is written in."""


# A model as the subject of a belief or forecast: "the model thinks", "the More complex model gives
# Sainz 39%", "according to the model". Viewers asked for the numbers to be stated directly; the
# prompt says so, and an answer that still slips into it is rewritten once (see `_answer`).
MODEL_BELIEF = re.compile(
    r"\b(?:according to (?:the|this|that|each|both) (?:[\w-]+ ){0,2}models?"
    r"|in (?:the|this|that) (?:[\w-]+ ){0,2}models?'s? (?:eyes|view|mind)"
    r"|models?'s? (?:probability|probabilities|number|estimate|view|pick|favourite|belief|beliefs|forecast)"
    r"|models?(?:'s)? (?:\w+ly |still |now |also |currently |then )?"
    r"(?:think|thinks|thought|predicts?|predicted|believes?|believed|expects?|expected|rates?|rated"
    r"|gives?|gave|sees?|saw|reckons?|likes?|favou?rs?|favou?red|reacts?|reacted|is reacting"
    r"|views?|estimates?|considers?|feels?|is betting|bets?|backs?))\b",
    re.IGNORECASE,
)
REWRITE_DIRECT = (
    "Rewrite your answer above for the viewer. Keep every number, name, lap, caveat and the structure. "
    "Change only the wording where a model is the subject of thinking, predicting, rating, giving, "
    'expecting or reacting (for example "the model thinks Sainz will win", "the model gives Sainz '
    '31%", "according to the model"). State those numbers directly instead: "Sainz has a 31% chance '
    'to win", "Sainz\'s win chance rose from 26% to 31%"; to compare models, use the name as a label: '
    '"Simple: 31%, More complex: 39%". Output only the rewritten answer.'
)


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


def request_context() -> dict:
    # No default on the ContextVar (a shared mutable {} would leak between requests), so pass one here.
    return _REQUEST.get(None) or {}


def inrace_model() -> str:
    """The model the page is showing, or the fallback when it did not say."""
    return request_context().get("inRaceModelId") or INRACE_MODEL_ID


def visible_through_lap() -> int | None:
    """The newest lap this viewer may see, or None when nothing is being withheld.

    Only `analysis` is ungated: there the race is finished and openly being studied. While a race
    is being followed or replayed, the gate is the lap the page is on.
    """
    ctx = request_context()
    if ctx.get("mode") not in GATED_MODES:
        return None
    lap = ctx.get("lap")
    return int(lap) if lap is not None else 0


def race_order(race_id: str) -> tuple[int, int] | None:
    """`2025_24` -> (2025, 24), so two races can be put in order. None when it is not an id."""
    match = re.fullmatch(r"(\d{4})_(\d{1,2})", str(race_id or "").strip())
    return (int(match.group(1)), int(match.group(2))) if match else None


def not_yet_visible(race_id: str) -> dict | None:
    """Refuse a race the viewer has not reached: the one they are watching, or any later one.

    An earlier race is fine and is the point of the exception - past form is legitimate context,
    and a race that finished before this one started cannot give away how this one ends.
    """
    gate = visible_through_lap()
    if gate is None:
        return None
    current = race_order(request_context().get("raceId", ""))
    asked = race_order(race_id)
    if current is None or asked is None or asked < current:
        return None
    which = "the race being watched" if asked == current else "a later race"
    return {
        "error": f"withheld: that is {which}, and this session is following a race in progress at lap {gate}",
        "visibleThroughLap": gate,
        "allowed": "races that finished before this one, and this race up to the current lap",
    }


def build_tools(endpoints: dict[str, Callable]) -> dict[str, Tool]:
    """endpoints: the FastAPI endpoint functions from main.py, keyed by name."""

    def list_races(args):
        rows = endpoints["races"](task=None, season=args.get("season"))
        races = [{"raceId": r["raceId"], "name": r["name"], **r["capabilities"]} for r in rows]
        return {"count": len(races), "races": races}

    def prerace(args):
        # A pre-race forecast is made before the lights go out, so it reveals nothing about a race
        # in progress - it is exactly the context a commentator would have.
        # No model named: the endpoint's own default, which is the published artifact's
        chosen = {"model_id": args["model_id"]} if args.get("model_id") else {}
        return endpoints["prerace"](args["race_id"], **chosen)

    def results(args):
        # The one tool that always gives the ending away.
        refusal = not_yet_visible(args["race_id"])
        return refusal or endpoints["results"](args["race_id"], context="historical-analysis")

    def laps(args):
        data = endpoints["laps"](args["race_id"], model_id=inrace_model())
        gate = visible_through_lap()
        if gate is not None and race_order(args["race_id"]) == race_order(request_context().get("raceId", "")):
            kept = [lap for lap in data.get("laps", []) if int(lap) <= gate]
            return {**data, "laps": kept, "visibleThroughLap": gate}
        return data

    def lap_snapshot(args):
        lap = int(args["lap"])
        gate = visible_through_lap()
        refusal = not_yet_visible(args["race_id"])
        if refusal and race_order(args["race_id"]) != race_order(request_context().get("raceId", "")):
            return refusal
        if gate is not None and lap > gate:
            # Refused rather than quietly clamped: answering about lap 40 when lap 55 was asked
            # for, without saying so, is worse than refusing - the number would look like an
            # answer to the question that was actually put.
            return {
                "error": f"withheld: lap {lap} has not been reached; this session can see up to lap {gate}",
                "visibleThroughLap": gate,
            }
        return endpoints["lap_snapshot"](args["race_id"], lap, model_id=inrace_model())

    def history(args):
        through = int(args["through_lap"])
        gate = visible_through_lap()
        refusal = not_yet_visible(args["race_id"])
        if refusal and race_order(args["race_id"]) != race_order(request_context().get("raceId", "")):
            return refusal
        if gate is not None and through > gate:
            # A history is "up to lap N" by construction, so trimming it answers the same question
            # over a shorter span. It says how far it actually goes.
            through = gate
        data = endpoints["driver_probabilities"](
            args["race_id"], args["driver_id"], through_lap=through, model_id=inrace_model()
        )
        return {**data, "visibleThroughLap": gate} if gate is not None else data

    def live_snapshot(args):
        """The session being collected right now, with every model's probability and the reasons.

        The replay tools read exported artifacts keyed by race id; a live session has no race id
        and no artifact, so without this the agent could say nothing at all about the race the
        viewer is actually watching. Against a real session it needs no lap gate of its own: the
        snapshot *is* the present moment, and the collector cannot publish a lap that has not
        happened.

        It is refused in simulated-live mode, and that is not a spoiler rule. Somebody watching a
        2024 race played back at speed is not watching whatever session is being collected right
        now, so this tool would answer a question about Mexico with the standings from a different
        weekend - confidently, and with no sign on the page that it had done so.
        """
        del args
        if request_context().get("mode") == "simulatedLive":
            return {
                "error": "withheld: this session is a simulated replay of a past race, not the session "
                "being collected now. Use get_lap_snapshot with this race id instead.",
                "raceId": request_context().get("raceId"),
            }
        payload = endpoints["live_snapshot"]()
        drivers = [
            {
                k: row.get(k)
                for k in (
                    "order",
                    "code",
                    "driverId",
                    "position",
                    "lap",
                    "lapsDown",
                    "gapToLeader",
                    "compound",
                    "tyreLife",
                    "stops",
                    "winProbability",
                    "winProbabilityBy",
                    "podiumProbability",
                )
            }
            for row in payload.get("drivers", [])
        ]
        return {
            "eventName": payload.get("eventName"),
            "lap": payload.get("lap"),
            "totalLaps": payload.get("totalLaps"),
            "fresh": payload.get("fresh"),
            "models": payload.get("models"),
            "primaryModel": payload.get("primaryModel"),
            "degraded": payload.get("degraded"),
            "explainedDriver": payload.get("explainedDriver"),
            "explainedLap": payload.get("explainedLap"),
            "explanations": payload.get("explanations"),
            "drivers": drivers,
        }

    def explanation(args):
        """The SHAP explanation of one driver's win probability at one lap, in plain words and factors.

        Gated exactly like a lap snapshot: the explanation of lap N is built from laps N-1 and N
        only, so it can be shown once lap N is visible and not before.
        """
        lap = int(args["lap"])
        gate = visible_through_lap()
        refusal = not_yet_visible(args["race_id"])
        if refusal and race_order(args["race_id"]) != race_order(request_context().get("raceId", "")):
            return refusal
        if gate is not None and lap > gate:
            return {
                "error": f"withheld: lap {lap} has not been reached; this session can see up to lap {gate}",
                "visibleThroughLap": gate,
            }
        wanted = args.get("model_id") or request_context().get("inRaceModelId") or EXPLAINED_DEFAULT
        body, missing = None, None
        for model_id in dict.fromkeys((wanted, *EXPLAINED_FALLBACKS)):
            try:
                body = endpoints["race_explanation"](
                    args["race_id"], lap=lap, driver_id=args["driver_id"], model_id=model_id, with_pack=False
                )
                break
            except HTTPException as exc:
                # A model with no pack for this race (503 "no explanations are installed", or 404 for
                # a driver/lap it lacks): try the next one. Anything else is a real error.
                if exc.status_code not in (404, 503) or model_id == EXPLAINED_FALLBACKS[-1]:
                    raise
                missing = missing or exc.detail
        if body is None:
            raise HTTPException(404, missing or "no explanation for this race")
        shap = body.get("shap") or {}
        note = None
        if body["modelId"] != wanted:
            note = f"{wanted} has no explanation for this race; this is {body['modelId']}'s. Say which model it is."
        return {
            "note": note,
            "raceId": body["raceId"], "lap": body["lap"], "driverId": body["driverId"], "modelId": body["modelId"],
            "plain": body.get("plain"),
            "factors": body.get("factors"),
            "change": shap.get("change"), "probability": shap.get("probability"),
            "field": shap.get("field"), "versus": shap.get("versus"), "method": shap.get("method"),
        }  # fmt: skip

    def driver_profile(args):
        """A driver's record before the race in question - background, never a model input.

        Needs a race to be "before". It takes the one the viewer is on, so the cut follows the
        page rather than whatever the model last mentioned.
        """
        race = args.get("race_id") or request_context().get("raceId") or ""
        order = race_order(race)
        if order is None:
            payload = endpoints["live_snapshot"]()
            order = (int(payload.get("season") or 0), int(payload.get("round") or 0))
            if not all(order):
                return {"error": "no race in context; pass race_id"}
        return endpoints["driver_profile"](args["driver_id"], season=order[0], round=order[1])

    def evaluation(args):
        task = args["task"]
        model_id = args.get("model_id") or ("ensemble" if task == "preRace" else inrace_model())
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
             _obj({"season": {"type": "integer", "description": "Optional season filter, 2018-2026"}}, []),
             "GET /api/races", list_races),
        Tool("get_prerace_forecast",
             "Pre-race forecast for every driver: grid, predicted finish, win and podium probability.",
             _obj({"race_id": RACE_ID, "model_id": {
                 "type": "string", "enum": ["ensemble", "condlogit", "lightgbm", "original", "expanded"],
                 "description": "Omit for the default (ensemble)."}}, ["race_id"]),
             "GET /api/races/{race_id}/prerace", prerace),
        Tool("get_race_results", "Official finishing positions. This reveals the outcome, so it is closed for a "
             "race that is being followed or replayed and for any race after it; an earlier race is open and is "
             "the way to talk about a driver's recent form.",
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
        Tool("get_driver_explanation", "Why the in-race model gives one driver the win probability it does at one "
             "lap, and why it moved since the lap before: SHAP values grouped into plain factors (track position "
             "and gaps, recent lap times, tyres and pit stops, safety car and flags, laps left, grid slot and team "
             "form, weather) in percentage points, the rivals whose changes moved it, and the main rival. Use it for "
             "every 'why' question about a replay or historical race.",
             _obj({"race_id": RACE_ID, "lap": {"type": "integer"},
                   "driver_id": {"type": "string", "description": "Ergast id, e.g. max_verstappen"},
                   "model_id": {"type": "string", "description": "Optional; defaults to the model the page shows"}},
                  ["race_id", "lap", "driver_id"]),
             "GET /api/races/{race_id}/explanation", explanation),
        Tool("get_live_snapshot", "The session being collected right now: every car at its latest completed lap "
             "with position, gap, tyre, stops, each model's win probability, and the per-model explanation of "
             "whichever car the models rate highest. Use this for any question about the race in progress.",
             _obj({}, []), "GET /api/live/snapshot", live_snapshot),
        Tool("get_driver_profile", "A driver's record before this race: starts, seasons, career and recent wins, "
             "podiums and mean finish, and their record at this circuit. Background for introducing a driver or "
             "describing their form. It is NOT a model input - see the rule in your instructions.",
             _obj({"driver_id": {"type": "string", "description": "Ergast id, e.g. max_verstappen"},
                   "race_id": RACE_ID}, ["driver_id"]),
             "GET /api/drivers/{driver_id}/profile", driver_profile),
        Tool("get_model_evaluation", "Held-out test metrics for a model (Brier score, winner pick accuracy, "
             "podium metrics; in-race also by race stage) against baselines.",
             _obj({"task": {"type": "string", "enum": ["preRace", "inRace"]},
                   "model_id": {"type": "string", "description": (
                       "Pre-race: ensemble (default), condlogit, lightgbm, original or expanded. In-race release: "
                       "inrace-condlogit-f0f1-v0.4, inrace-lightgbm-f0f1-v0.4, or "
                       "inrace-ebm-f0f1-v0.4. Use the model id from app context when present."
                   )},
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


# ---------- DeepSeek's in-text tool calls ----------
#
# DeepSeek is meant to return tool calls in the structured `tool_calls` field. Sometimes it writes
# them into `content` instead, in its own markup:
#
#   <｜DSML｜function_calls> <｜DSML｜invoke name="get_prerace_forecast">
#   <｜DSML｜parameter name="race_id" string="true">2026_23</｜DSML｜parameter> ...
#
# Read as an answer, that markup went straight to the chat window. These turn it back into the
# tool calls it describes, or strip it where no tool may be called. The bar characters vary (ASCII
# `|`, full-width `｜`, doubled), so only the `DSML` token and the tag names are relied on.

_DSML_START = re.compile(r"[<＜]\s*[|｜]+\s*DSML", re.IGNORECASE)
_DSML_INVOKE = re.compile(r'invoke\s+name\s*=\s*"([^"]+)"(.*?)(?=invoke\s+name\s*=|\Z)', re.DOTALL)
_DSML_PARAM = re.compile(r'parameter\s+name\s*=\s*"([^"]+)"([^>]*)>(.*?)[<＜]', re.DOTALL)


def dsml_tool_calls(text: str | None, round_number: int) -> list[dict]:
    """Tool calls written as DSML markup in the message text, in the `tool_calls` shape."""
    if not text or not _DSML_START.search(text):
        return []
    calls = []
    for index, invoke in enumerate(_DSML_INVOKE.finditer(text)):
        name, body = invoke.group(1).strip(), invoke.group(2)
        args: dict[str, Any] = {}
        for param in _DSML_PARAM.finditer(body):
            key, attrs, raw = param.group(1).strip(), param.group(2), param.group(3).strip()
            if 'string="true"' in attrs.replace(" ", ""):
                args[key] = raw
            else:
                try:
                    args[key] = json.loads(raw)
                except json.JSONDecodeError:
                    args[key] = raw
        calls.append({
            "id": f"dsml_{round_number}_{index}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        })  # fmt: skip
    return calls


def strip_dsml(text: str | None) -> str:
    """The message text with any DSML block removed: the markup is never an answer."""
    if not text:
        return ""
    match = _DSML_START.search(text)
    return (text[: match.start()] if match else text).strip()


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
    # Keep the log stream ASCII-safe.  Windows terminals commonly use a legacy
    # code page, so names such as Sao Paulo can otherwise make logging itself
    # raise UnicodeEncodeError after an otherwise successful agent request.
    log.info(json.dumps(record, ensure_ascii=True, default=str))


# App context (race, replay lap, driver, model) as one sentence appended to the system prompt
def context_note(context: dict | None) -> str:
    if not context:
        return "The user has no race selected."
    parts = []
    if context.get("raceId"):
        parts.append(f"race {context['raceId']}" + (f" ({context['raceName']})" if context.get("raceName") else ""))
    if context.get("lap"):
        parts.append(f"lap {context['lap']}")
    if context.get("driverId"):
        parts.append(f"selected driver {context['driverId']}")
    if context.get("inRaceModelId"):
        parts.append(f"in-race model {context['inRaceModelId']} (the one the page is drawing)")
    if context.get("preRaceModelId"):
        parts.append(f"pre-race model {context['preRaceModelId']}")
    if context.get("mlFamiliarity") == "familiar":
        parts.append("the viewer is familiar with machine learning: model names and technical terms are fine")
    elif context.get("mlFamiliarity") == "new":
        parts.append(
            "the viewer is new to machine learning: plain words only, and Simple / Complex / More complex "
            "instead of model names"
        )
    if context.get("mode") in GATED_MODES:
        # Stated so the agent can explain a refusal instead of treating it as a broken tool. The
        # rule is enforced by the tools either way; this only tells it what to expect.
        parts.append(
            f"mode {context['mode']}: the tools can only see this race up to lap {context.get('lap', 0)}, "
            "and the result tool is closed for it. Earlier races are open"
        )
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

    @staticmethod
    def key_problem(key: str) -> str:
        """Why this key cannot be used, or "" when it can. Never reports the value, only the shape.

        A key ends up as an HTTP header value, which must be latin-1 with no line break in it. A
        key carrying a stray byte - the shape a `.env` written in the wrong encoding produces -
        therefore blows up inside httpx while it builds the request, long after the file that
        caused it. The viewer got "internal server error" and a 500, which points at this service
        instead of at the one thing actually wrong. Caught here, it is a 503 naming the variable.

        Only what breaks the request locally is checked. A key that is merely wrong still goes to
        DeepSeek and comes back as a 401, because this service does not know what a valid key
        looks like and should not start guessing at a format that can change.
        """
        if not key:
            return "DEEPSEEK_API_KEY is not set"
        try:
            key.encode("latin-1")
        except UnicodeEncodeError:
            return ("DEEPSEEK_API_KEY holds characters that cannot go in an HTTP header, so it was "
                    "mangled on the way in - rewrite .env as UTF-8 and check that line")  # fmt: skip
        if "\r" in key or "\n" in key:
            return "DEEPSEEK_API_KEY has a line break inside it - it was probably pasted across two lines"
        return ""

    # Backs GET /api/agent/status. `configured` means usable, not merely non-empty: a key this
    # service already knows it cannot send is not configuration, and reporting it as such is how
    # a stale process kept answering `configured: true` while every question 500'd.
    def status(self) -> dict:
        problem = self.key_problem(self.api_key())
        status = {"configured": not problem, "model": DEEPSEEK_MODEL, "tools": list(self.tools)}
        if problem:
            status["problem"] = problem
        return status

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
        # Publish the request's gate before any tool can run, and take it down afterwards, so a
        # later question cannot inherit an earlier one's permissions.
        token = _REQUEST.set(dict(context or {}))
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
        finally:
            _REQUEST.reset(token)
        log_question(question, context, "ok", started, result=result)
        return result

    def _say_it_directly(self, messages: list[dict], answer: str, key: str, steps: list, usage: dict) -> str:
        """One tool-free rewrite when the answer says what "the model thinks"; otherwise unchanged."""
        if not MODEL_BELIEF.search(answer):
            return answer
        t0 = time.perf_counter()
        try:
            response = self.chat(
                [*messages, {"role": "assistant", "content": answer}, {"role": "user", "content": REWRITE_DIRECT}],
                None,
                key,
            )
            rewritten = (response["choices"][0]["message"].get("content") or "").strip()
        except (AgentUpstreamError, KeyError, IndexError, TypeError):
            return answer  # the first answer is still a correct answer; wording is not worth a 502
        for k in usage:
            usage[k] += int((response.get("usage") or {}).get(k, 0))
        steps.append({
            "kind": "llm", "title": "Rewrite",
            "summary": "Stated the numbers directly instead of what a model thinks",
            "durationMs": round((time.perf_counter() - t0) * 1000),
        })  # fmt: skip
        return rewritten or answer

    # The tool-calling loop: ask the LLM, run the tools it requests, feed results back, repeat until it answers
    def _answer(self, question: str, context: dict | None, history: list[dict] | None) -> dict:
        key = self.api_key()
        problem = self.key_problem(key)
        if problem:
            raise AgentNotConfigured(problem)
        if not self.limiter.allow():
            raise HTTPException(429, "the agent is busy; try again in a minute")

        # Conversation: system prompt + app context, the last 8 chat turns (capped at 4000 chars), the question
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + context_note(context)}]
        for turn in (history or [])[-8:]:
            if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                messages.append({"role": turn["role"], "content": str(turn["content"])[:4000]})
        messages.append({"role": "user", "content": question})

        # `steps` is returned to the frontend as the visible working flow
        steps: list[dict] = [{"kind": "context", "title": "Read app context", "summary": context_note(context)}]
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        schemas = [tool.schema() for tool in self.tools.values()]
        started = time.perf_counter()
        force_text = False

        # Up to MAX_TOOL_ROUNDS LLM calls; the last one gets no tools, so it must write the answer
        for round_number in range(1, MAX_TOOL_ROUNDS + 1):
            final_round = round_number == MAX_TOOL_ROUNDS
            t0 = time.perf_counter()
            response = self.chat(messages, None if final_round or force_text else schemas, key)
            try:
                message = response["choices"][0]["message"]
            except (KeyError, IndexError, TypeError) as exc:
                raise AgentUpstreamError("DeepSeek returned no message") from exc
            for k in usage:
                usage[k] += int((response.get("usage") or {}).get(k, 0))
            calls = message.get("tool_calls") or []
            # Tool calls written into the text are still tool calls, when tools were on offer.
            if not calls and not (final_round or force_text):
                written = dsml_tool_calls(message.get("content"), round_number)
                if written:
                    calls = written
                    message = {**message, "content": strip_dsml(message.get("content")), "tool_calls": written}
            steps.append({
                "kind": "llm", "title": f"Plan (round {round_number})",
                "summary": (f"Calling {', '.join(c['function']['name'] for c in calls)}" if calls
                            else "Writing the answer"),
                "durationMs": round((time.perf_counter() - t0) * 1000),
            })  # fmt: skip

            # No tool calls means the LLM wrote its final answer
            if not calls:
                # Markup for a tool that could not be called here is dropped, never shown; if it was
                # all there was, this becomes the empty-completion case below.
                answer = strip_dsml(message.get("content"))
                if not answer:
                    # Some reasoning endpoints occasionally exhaust the first completion without
                    # emitting visible `content`. Retry once as a short, tool-free answer instead
                    # of turning a transient empty completion into a broken chat UI.
                    if not force_text and not final_round:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "The previous completion contained no visible answer. Respond now "
                                    "in English with a concise final answer using only the established "
                                    "context. Do not call tools and do not include hidden reasoning."
                                ),
                            }
                        )
                        force_text = True
                        steps[-1]["summary"] = "Empty completion; retrying as a concise text answer"
                        continue
                    raise AgentUpstreamError("DeepSeek returned an empty answer after a text-only retry")
                answer = self._say_it_directly(messages, answer, key, steps, usage)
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
                # A refused or failed tool goes back as its {"error": ...} JSON rather than being
                # dropped: the model has to see that the gate closed, or it simply asks again.
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": _compact(result, MAX_TOOL_OUTPUT_CHARS)})  # fmt: skip
        raise AgentUpstreamError("the agent did not finish")  # unreachable: the last round has no tools
