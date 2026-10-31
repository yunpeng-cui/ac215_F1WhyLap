"""Race Agent gateway tests. DeepSeek is replaced by a scripted fake, so no network or API key is used."""

import json

import agent
from anthropic.types import Message
import main
import pytest
from fastapi.testclient import TestClient

client = TestClient(main.app)


def tool_call(name, args, call_id="call_1"):
    """A `tool_use` block, with the arguments already parsed - the API sends a dict, not a string."""
    return {"type": "tool_use", "id": call_id, "name": name, "input": args}


def reply(content=None, calls=None):
    """One assistant turn, built through the SDK's own model so a shape change fails here first."""
    blocks = []
    if content:
        blocks.append({"type": "text", "text": content, "citations": None})
    blocks.extend(calls or [])
    return Message.model_validate({
        "id": "msg_test", "type": "message", "role": "assistant", "model": agent.CLAUDE_MODEL,
        "content": blocks, "stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    })  # fmt: skip


class ScriptedLLM:
    """Returns the scripted replies in order and records what the agent sent."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, messages, tools, api_key, system=""):
        # `system` is its own parameter now, not messages[0], so it is recorded separately.
        self.requests.append({
            "messages": [dict(m) for m in messages], "tools": tools, "api_key": api_key, "system": system,
        })  # fmt: skip
        return self.replies.pop(0)


@pytest.fixture
def fake_llm(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("WHYLAP_DEMO_PASSWORD", raising=False)
    monkeypatch.delenv("WHYLAP_DEMO_PASSWORD_SHA256", raising=False)
    monkeypatch.setattr(main.race_agent, "limiter", agent.RateLimiter(1000))

    def install(*replies):
        llm = ScriptedLLM(*replies)
        monkeypatch.setattr(main.race_agent, "chat", llm)
        return llm

    return install


def test_status_reports_configuration(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    body = client.get("/api/agent/status").json()
    assert body["configured"] is False
    assert "get_lap_snapshot" in body["tools"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert client.get("/api/agent/status").json()["configured"] is True


def test_missing_key_is_a_clear_503(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    response = client.post("/api/agent/query", json={"question": "Who led?"})
    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]


def test_question_is_validated():
    assert client.post("/api/agent/query", json={"question": ""}).status_code == 422
    assert client.post("/api/agent/query", json={"question": "x" * 1001}).status_code == 422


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
    system = llm.requests[0]["system"]  # its own request parameter now, not messages[0]
    # The note no longer calls every lap a "replay" lap - the page may be live - so it states the
    # lap, and says what is being withheld only when a mode is given that withholds anything.
    assert "race 2025_24" in system and "lap 29" in system
    tool_message = llm.requests[1]["messages"][-1]
    # A tool result is a block inside a user message here, not a message with its own role.
    assert tool_message["role"] == "user"
    assert tool_message["content"][0]["tool_use_id"] == "call_1"
    snapshot = json.loads(tool_message["content"][0]["content"])
    assert snapshot["lap"] == 29 and snapshot["drivers"][0]["position"] == 1
    # replay snapshots never carry outcomes, so the agent cannot leak them through this tool
    assert not {"won", "podium", "FinishPosition", "finishPosition"} & set(snapshot["drivers"][0])


def test_tool_errors_are_returned_to_the_model(fake_llm):
    llm = fake_llm(
        reply(calls=[tool_call("get_lap_snapshot", {"race_id": "1999_01", "lap": 3})]),
        reply("That race is not available."),
    )
    body = client.post("/api/agent/query", json={"question": "Race 1999?"}).json()
    assert body["steps"][2]["status"] == "error"
    results = llm.requests[1]["messages"][-1]["content"]
    assert results[0]["type"] == "tool_result" and results[0]["is_error"] is True
    assert "not found" in json.loads(results[0]["content"])["error"]


def test_project_docs_tool_answers_engineering_questions(fake_llm):
    llm = fake_llm(reply(calls=[tool_call("get_project_docs", {"section": "inrace-model"})]), reply("Logistic."))
    body = client.post("/api/agent/query", json={"question": "How was the in-race model trained?"}).json()
    assert body["steps"][2]["endpoint"] == "agent_knowledge.md#inrace-model"
    assert "logistic regression" in llm.requests[1]["messages"][-1]["content"][0]["content"]


def test_unknown_tool_and_bad_arguments_do_not_crash(fake_llm):
    fake_llm(
        reply(calls=[tool_call("drop_tables", {}), tool_call("get_lap_snapshot", {"lap": 2}, "call_2")]),
        reply("Sorry."),
    )
    body = client.post("/api/agent/query", json={"question": "?"}).json()
    assert [s["status"] for s in body["steps"] if s["kind"] == "tool"] == ["error", "error"]


def test_last_round_is_forced_to_answer(fake_llm):
    loop = [reply(calls=[tool_call("list_races", {"season": 2025})]) for _ in range(agent.MAX_TOOL_ROUNDS - 1)]
    llm = fake_llm(*loop, reply("Here is what I found."))
    body = client.post("/api/agent/query", json={"question": "Loop"}).json()
    assert body["answer"] == "Here is what I found."
    assert llm.requests[-1]["tools"] is None


def test_upstream_failure_is_502(fake_llm, monkeypatch):
    def broken(messages, tools, api_key, system=""):
        raise agent.AgentUpstreamError("Claude returned 500")

    monkeypatch.setattr(main.race_agent, "chat", broken)
    response = client.post("/api/agent/query", json={"question": "Who won?"})
    assert response.status_code == 502


def test_every_knowledge_section_is_reachable():
    sections = agent.knowledge_sections()
    assert {"overview", "inrace-model", "prerace-model", "data", "deployment"} <= set(sections)
    enum = main.race_agent.tools["get_project_docs"].parameters["properties"]["section"]["enum"]
    assert enum == list(sections)


@pytest.fixture
def agent_log(monkeypatch):
    records = []
    monkeypatch.setattr(agent.log, "info", lambda line: records.append(json.loads(line)))
    return records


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

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    client.post("/api/agent/query", json={"question": "Again?"})
    assert agent_log[-1]["outcome"] == "not_configured" and agent_log[-1]["severity"] == "WARNING"


def test_failures_are_logged(fake_llm, agent_log, monkeypatch):
    def broken(messages, tools, api_key, system=""):
        raise agent.AgentUpstreamError("Claude returned 500")

    monkeypatch.setattr(main.race_agent, "chat", broken)
    client.post("/api/agent/query", json={"question": "Who won?"})
    assert agent_log[-1]["outcome"] == "error" and "Claude returned 500" in agent_log[-1]["error"]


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
    out = run("get_driver_probability_history",
              {"race_id": "2024_21", "driver_id": "max_verstappen", "through_lap": 60})
    assert out["visibleThroughLap"] == 30
    assert max(row["lap"] for row in out["history"]) <= 30


def test_the_agent_reads_the_model_the_page_is_drawing(watching):
    watching(race_id="2024_21", lap=30, model="inrace-condlogit-f0f1-v0.4")
    assert run("get_lap_snapshot", {"race_id": "2024_21", "lap": 30})["modelId"] == "inrace-condlogit-f0f1-v0.4"


def test_without_a_mode_nothing_is_gated_so_existing_callers_are_unaffected():
    assert agent.visible_through_lap() is None
    assert agent.not_yet_visible("2024_21") is None
