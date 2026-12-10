"""Race Agent gateway tests. DeepSeek is replaced by a scripted fake, so no network or API key is used."""

import json
from collections import defaultdict

import agent
import main
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

client = TestClient(main.app)


# Helpers to build fake DeepSeek responses (a tool call, or a reply with optional tool calls)
def tool_call(name, args, call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def reply(content=None, calls=None):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"message": message}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


class ScriptedLLM:
    """Returns the scripted replies in order and records what the agent sent."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, messages, tools, api_key):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools, "api_key": api_key})
        return self.replies.pop(0)


# Fixture: set a test key, lift the rate limit, and swap the real DeepSeek call for a ScriptedLLM
@pytest.fixture
def fake_llm(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.delenv("WHYLAP_DEMO_PASSWORD", raising=False)
    monkeypatch.delenv("WHYLAP_DEMO_PASSWORD_SHA256", raising=False)
    monkeypatch.setattr(main.race_agent, "limiter", agent.RateLimiter(1000))

    def install(*replies):
        llm = ScriptedLLM(*replies)
        monkeypatch.setattr(main.race_agent, "chat", llm)
        return llm

    return install


# /api/agent/status shows whether a key is set and lists the tools
def test_status_reports_configuration(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    body = client.get("/api/agent/status").json()
    assert body["configured"] is False
    assert "get_lap_snapshot" in body["tools"]
    monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
    assert client.get("/api/agent/status").json()["configured"] is True


# No API key -> 503 with a clear message
def test_missing_key_is_a_clear_503(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    response = client.post("/api/agent/query", json={"question": "Who led?"})
    assert response.status_code == 503
    assert "DEEPSEEK_API_KEY" in response.json()["detail"]


# Empty or oversized questions are rejected by pydantic (422)
def test_question_is_validated():
    assert client.post("/api/agent/query", json={"question": ""}).status_code == 422
    assert client.post("/api/agent/query", json={"question": "x" * 1001}).status_code == 422


# A tool call runs the real endpoint and is recorded as a step
def test_tool_call_uses_real_endpoint_and_records_flow(fake_llm):
    llm = fake_llm(
        reply(calls=[tool_call("get_lap_snapshot", {"race_id": "2025_24", "lap": 29})]),
        reply("PIA leads at lap 29."),
    )
    response = client.post(
        "/api/agent/query",
        json={"question": "Who leads?", "context": {"raceId": "2025_24", "lap": 29, "driverId": "piastri"}},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "PIA leads at lap 29."
    assert [step["kind"] for step in body["steps"]] == ["context", "llm", "tool", "llm", "answer"]
    tool_step = body["steps"][2]
    assert tool_step["status"] == "ok"
    assert tool_step["endpoint"] == "GET /api/races/2025_24/laps/29"
    assert tool_step["summary"].endswith("drivers")
    assert body["usage"] == {"prompt_tokens": 20, "completion_tokens": 10}

    # the app context reaches the model, and the tool result is what the replay endpoint returns
    system = llm.requests[0]["messages"][0]["content"]
    assert llm.requests[0]["messages"][0]["role"] == "system"
    # The note no longer calls every lap a "replay" lap - the page may be live - so it states the
    # lap, and says what is being withheld only when a mode is given that withholds anything.
    assert "race 2025_24" in system and "lap 29" in system
    tool_message = llm.requests[1]["messages"][-1]
    # One `tool` message per call, tied back to the call by its id.
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_1"
    snapshot = json.loads(tool_message["content"])
    assert snapshot["lap"] == 29 and snapshot["drivers"][0]["position"] == 1
    # replay snapshots never carry outcomes, so the agent cannot leak them through this tool
    assert not {"won", "podium", "FinishPosition", "finishPosition"} & set(snapshot["drivers"][0])


# Endpoint errors go back to the LLM as data, not as a crash
def test_tool_errors_are_returned_to_the_model(fake_llm):
    llm = fake_llm(
        reply(calls=[tool_call("get_lap_snapshot", {"race_id": "1999_01", "lap": 3})]),
        reply("That race is not available."),
    )
    body = client.post("/api/agent/query", json={"question": "Race 1999?"}).json()
    assert body["steps"][2]["status"] == "error"
    # There is no error flag on a `tool` message, so the failure has to survive as the content
    # itself. If it did not, the model would see an empty result and simply ask again.
    tool_message = llm.requests[1]["messages"][-1]
    assert tool_message["role"] == "tool"
    assert "not found" in json.loads(tool_message["content"])["error"]


# get_project_docs returns a knowledge section
def test_project_docs_tool_answers_engineering_questions(fake_llm):
    llm = fake_llm(reply(calls=[tool_call("get_project_docs", {"section": "inrace-model"})]), reply("Logistic."))
    body = client.post("/api/agent/query", json={"question": "How was the in-race model trained?"}).json()
    assert body["steps"][2]["endpoint"] == "agent_knowledge.md#inrace-model"
    content = llm.requests[1]["messages"][-1]["content"]
    assert "Conditional logit" in content and "LightGBM" in content and "EBM" in content


# Unknown tool names and invalid JSON arguments become error results
def test_unknown_tool_and_bad_arguments_do_not_crash(fake_llm):
    fake_llm(
        reply(calls=[tool_call("drop_tables", {}), tool_call("get_lap_snapshot", {"lap": 2}, "call_2")]),
        reply("Sorry."),
    )
    body = client.post("/api/agent/query", json={"question": "?"}).json()
    assert [s["status"] for s in body["steps"] if s["kind"] == "tool"] == ["error", "error"]


# The final round is sent without tools, so the loop always ends with an answer
def test_last_round_is_forced_to_answer(fake_llm):
    loop = [reply(calls=[tool_call("list_races", {"season": 2025})]) for _ in range(agent.MAX_TOOL_ROUNDS - 1)]
    llm = fake_llm(*loop, reply("Here is what I found."))
    body = client.post("/api/agent/query", json={"question": "Loop"}).json()
    assert body["answer"] == "Here is what I found."
    assert llm.requests[-1]["tools"] is None


# A reasoning-capable endpoint can occasionally return a valid envelope with no visible content.
# The gateway retries once as text-only instead of exposing a transient empty completion to users.
def test_empty_completion_retries_as_text_only(fake_llm):
    llm = fake_llm(reply(""), reply("The lap-one probabilities reflect the first completed snapshot."))
    response = client.post("/api/agent/query", json={"question": "Why does lap one look this way?"})
    assert response.status_code == 200
    assert response.json()["answer"].startswith("The lap-one probabilities")
    assert llm.requests[1]["tools"] is None
    assert "no visible answer" in llm.requests[1]["messages"][-1]["content"]


# DeepSeek sometimes writes a tool call into `content` as its own DSML markup instead of returning
# `tool_calls`. Seen in the replay: the chat printed the markup as the answer. It must be run as
# the tool call it describes, and the markup must never reach the user.
DSML_CALL = (
    '<｜DSML｜function_calls> <｜DSML｜invoke name="list_races"> '
    '<｜DSML｜parameter name="season" string="false">2025</｜DSML｜parameter> '
    "</｜DSML｜invoke> </｜DSML｜function_calls>"
)


def test_tool_call_written_as_dsml_text_is_run_as_a_tool_call(fake_llm):
    llm = fake_llm(reply(DSML_CALL), reply("Twenty-four races in 2025."))
    body = client.post("/api/agent/query", json={"question": "How many races in 2025?"}).json()
    assert body["answer"] == "Twenty-four races in 2025."
    tool_steps = [s for s in body["steps"] if s["kind"] == "tool"]
    assert [s["tool"] for s in tool_steps] == ["list_races"]
    assert tool_steps[0]["args"] == {"season": 2025}
    # The model saw its call answered as a real tool call, and no markup was echoed back to it.
    sent = llm.requests[1]["messages"]
    assert sent[-2]["tool_calls"][0]["function"]["name"] == "list_races"
    assert "DSML" not in (sent[-2].get("content") or "")
    assert sent[-1]["role"] == "tool"


def test_dsml_markup_is_never_returned_as_an_answer(fake_llm):
    # Doubled ASCII bars, as the replay chat showed them, and with nothing else in the message:
    # stripped, it is an empty completion and gets the text-only retry.
    markup = DSML_CALL.replace("｜", "||")
    loop = [reply(calls=[tool_call("list_races", {"season": 2025})]) for _ in range(agent.MAX_TOOL_ROUNDS - 1)]
    fake_llm(*loop, reply(markup))
    response = client.post("/api/agent/query", json={"question": "Loop"})
    # The last round may not call tools, so the markup cannot be run; it is not shown either.
    assert response.status_code == 502
    assert "DSML" not in response.text


def test_text_before_dsml_markup_is_kept(fake_llm):
    loop = [reply(calls=[tool_call("list_races", {"season": 2025})]) for _ in range(agent.MAX_TOOL_ROUNDS - 1)]
    fake_llm(*loop, reply("Piastri lost ground to the pit cycle. " + DSML_CALL))
    body = client.post("/api/agent/query", json={"question": "Loop"}).json()
    assert body["answer"] == "Piastri lost ground to the pit cycle."


# DeepSeek failure -> 502
def test_upstream_failure_is_502(fake_llm, monkeypatch):
    def broken(messages, tools, api_key, system=""):
        raise agent.AgentUpstreamError("Claude returned 500")

    monkeypatch.setattr(main.race_agent, "chat", broken)
    response = client.post("/api/agent/query", json={"question": "Who won?"})
    assert response.status_code == 502


# Every section in agent_knowledge.md is offered in the tool's enum
def test_every_knowledge_section_is_reachable():
    sections = agent.knowledge_sections()
    assert {"overview", "inrace-model", "prerace-model", "data", "deployment"} <= set(sections)
    enum = main.race_agent.tools["get_project_docs"].parameters["properties"]["section"]["enum"]
    assert enum == list(sections)


# Fixture: capture the agent's JSON log lines instead of printing them
@pytest.fixture
def agent_log(monkeypatch):
    records = []
    monkeypatch.setattr(agent.log, "info", lambda line: records.append(json.loads(line)))
    return records


# One structured log line per question, with tools and context
def test_each_question_writes_one_log_line(fake_llm, agent_log, monkeypatch):
    fake_llm(reply(calls=[tool_call("get_lap_snapshot", {"race_id": "2025_24", "lap": 29})]), reply("PIA leads."))
    client.post("/api/agent/query", json={"question": "Who leads?", "context": {"raceId": "2025_24", "lap": 29}})
    [record] = agent_log
    assert record["outcome"] == "ok" and record["question"] == "Who leads?"
    assert record["tools"] == [{"tool": "get_lap_snapshot", "endpoint": "GET /api/races/2025_24/laps/29",
                                "status": "ok", "ms": record["tools"][0]["ms"]}]  # fmt: skip
    assert record["rounds"] == 2 and record["usage"] == {"prompt_tokens": 20, "completion_tokens": 10}
    assert "2025_24 lap 29" in record["message"] and record["answer"] == "PIA leads."
    assert "test-key" not in json.dumps(record)

    monkeypatch.delenv("DEEPSEEK_API_KEY")
    client.post("/api/agent/query", json={"question": "Again?"})
    assert agent_log[-1]["outcome"] == "not_configured" and agent_log[-1]["severity"] == "WARNING"


# Failed questions are logged too
def test_failures_are_logged(fake_llm, agent_log, monkeypatch):
    def broken(messages, tools, api_key, system=""):
        raise agent.AgentUpstreamError("Claude returned 500")

    monkeypatch.setattr(main.race_agent, "chat", broken)
    client.post("/api/agent/query", json={"question": "Who won?"})
    assert agent_log[-1]["outcome"] == "error" and "Claude returned 500" in agent_log[-1]["error"]


# WHYLAP_AGENT_LOG=0 disables the log
def test_logging_can_be_turned_off(fake_llm, agent_log, monkeypatch):
    monkeypatch.setattr(agent, "AGENT_LOG", False)
    fake_llm(reply("Hi."))
    client.post("/api/agent/query", json={"question": "Hi"})
    assert agent_log == []


# ---------- the time gate ----------
#
# These call the tools directly rather than through the language model. The point of the gate is
# that it holds whatever the model asks for, so a test that goes through the model would be
# testing the model's manners instead of the limit.


@pytest.fixture
def watching():
    """Put the agent in a mode where a race is being followed, and take it back down after."""

    def enter(race_id="2024_21", lap=30, mode="replay", model="inrace-condlogit-f0f1-v0.4"):
        return agent._REQUEST.set({"raceId": race_id, "lap": lap, "mode": mode, "inRaceModelId": model})

    tokens = []
    yield lambda **kw: tokens.append(enter(**kw))
    for token in reversed(tokens):
        agent._REQUEST.reset(token)


def run(name, args):
    return main.race_agent.tools[name].run(args)


def test_the_result_of_the_race_being_watched_is_withheld(watching):
    watching(race_id="2024_21", lap=30)
    out = run("get_race_results", {"race_id": "2024_21"})
    assert "withheld" in out["error"]
    assert out["visibleThroughLap"] == 30


def test_an_earlier_race_result_is_still_open_because_it_cannot_give_this_one_away(watching):
    """Past form is the whole reason the gate is per race and not a blanket ban."""
    watching(race_id="2024_21", lap=30)
    out = run("get_race_results", {"race_id": "2024_01"})
    assert "error" not in out, "a race that finished before this one started reveals nothing about it"


def test_a_later_race_is_withheld_too(watching):
    watching(race_id="2024_21", lap=30)
    assert "withheld" in run("get_race_results", {"race_id": "2024_22"})["error"]


def test_analysis_mode_has_no_gate_at_all(watching):
    """A finished race being studied is not a spoiler."""
    watching(race_id="2024_21", lap=30, mode="analysis")
    assert "error" not in run("get_race_results", {"race_id": "2024_21"})


def test_a_lap_beyond_the_gate_is_refused_rather_than_quietly_clamped(watching):
    watching(race_id="2024_21", lap=30)
    out = run("get_lap_snapshot", {"race_id": "2024_21", "lap": 55})
    assert "withheld" in out["error"] and "30" in out["error"]


def test_a_lap_at_the_gate_is_allowed(watching):
    watching(race_id="2024_21", lap=30)
    assert "error" not in run("get_lap_snapshot", {"race_id": "2024_21", "lap": 30})


def test_probability_history_is_trimmed_to_the_gate(watching):
    """A history is "up to lap N" by construction, so trimming answers the same question."""
    watching(race_id="2024_21", lap=30)
    out = run(
        "get_driver_probability_history", {"race_id": "2024_21", "driver_id": "max_verstappen", "through_lap": 60}
    )
    assert out["visibleThroughLap"] == 30
    assert max(row["lap"] for row in out["history"]) <= 30


def test_the_agent_reads_the_model_the_page_is_drawing(watching):
    watching(race_id="2024_21", lap=30, model="inrace-condlogit-f0f1-v0.4")
    assert run("get_lap_snapshot", {"race_id": "2024_21", "lap": 30})["modelId"] == "inrace-condlogit-f0f1-v0.4"


def test_without_a_mode_nothing_is_gated_so_existing_callers_are_unaffected():
    assert agent.visible_through_lap() is None
    assert agent.not_yet_visible("2024_21") is None


def test_explanation_tool_returns_plain_shap_and_respects_the_lap_gate(fake_llm):
    fake_llm(
        reply(calls=[tool_call("get_driver_explanation", {"race_id": "2024_20", "lap": 30, "driver_id": "sainz"}),
                     tool_call("get_driver_explanation", {"race_id": "2024_20", "lap": 50, "driver_id": "sainz"},
                               "call_2")]),
        reply("Sainz leads."),
    )  # fmt: skip
    body = client.post(
        "/api/agent/query",
        json={"question": "Why is Sainz favourite?", "context": {"raceId": "2024_20", "lap": 40, "mode": "replay"}},
    ).json()
    seen, withheld = [s for s in body["steps"] if s["kind"] == "tool"]
    assert seen["status"] == "ok" and "chance to win" in seen["preview"]
    assert "withheld" in withheld["preview"] and "chance of winning" not in withheld["preview"]


def test_familiarity_reaches_the_prompt(fake_llm):
    llm = fake_llm(reply("Hi."))
    client.post("/api/agent/query", json={"question": "Hi", "context": {"mlFamiliarity": "new"}})
    assert "new to machine learning" in llm.requests[0]["messages"][0]["content"]


# "The model thinks / predicts" is rewritten once into a direct statement of the numbers
def test_model_belief_phrasing_is_rewritten_directly(fake_llm):
    llm = fake_llm(
        reply("The model thinks Sainz is the favourite: it gives him a 30.9% chance to win."),
        reply("Sainz is the favourite, with a 30.9% chance to win."),
    )
    body = client.post("/api/agent/query", json={"question": "Who is favourite?"}).json()
    assert body["answer"] == "Sainz is the favourite, with a 30.9% chance to win."
    assert llm.requests[1]["tools"] is None
    assert "Rewrite your answer" in llm.requests[1]["messages"][-1]["content"]
    assert [s["title"] for s in body["steps"]][-2:] == ["Rewrite", "Answer"]


def test_a_direct_answer_is_not_rewritten(fake_llm):
    llm = fake_llm(reply("Sainz has a 30.9% chance to win. The LightGBM model was trained on 128 races."))
    body = client.post("/api/agent/query", json={"question": "Who is favourite?"}).json()
    assert body["answer"].startswith("Sainz has a 30.9% chance")
    assert len(llm.requests) == 1


@pytest.mark.parametrize(
    "text, hit",
    [
        ("the model predicts Norris", True),
        ("the More complex model gives Sainz 39%", True),
        ("According to the model, Norris leads", True),
        ("the model's probability moved", True),
        ("both models favour Sainz", True),
        ("Simple: 30.9%, More complex: 39.2%", False),
        ("The conditional logit model was trained on 128 races.", False),
    ],
)
def test_model_belief_pattern(text, hit):
    assert bool(agent.MODEL_BELIEF.search(text)) is hit


# A race with a LightGBM pack only: the explanation tool falls back to it and says so
def test_explanation_tool_falls_back_to_a_model_with_a_pack(monkeypatch):
    calls = []

    def fake(race_id, lap, driver_id, model_id, with_pack):
        calls.append(model_id)
        if "lightgbm" not in model_id:
            raise HTTPException(503, f"no explanations are installed for 2024 round 8 under {model_id}")
        return {"raceId": race_id, "lap": lap, "driverId": driver_id, "modelId": model_id, "plain": ["x"], "shap": {}}

    endpoints = defaultdict(lambda: lambda *a, **k: None, race_explanation=fake)
    tools = agent.build_tools(endpoints)
    token = agent._REQUEST.set({"raceId": "2024_08", "inRaceModelId": "inrace-condlogit-f0f1-v0.4"})
    try:
        out = tools["get_driver_explanation"].run({"race_id": "2024_08", "lap": 10, "driver_id": "leclerc"})
    finally:
        agent._REQUEST.reset(token)
    assert calls == ["inrace-condlogit-f0f1-v0.4", "inrace-lightgbm-f0f1-v0.4"]
    assert out["modelId"] == "inrace-lightgbm-f0f1-v0.4" and "no explanation" in out["note"]
