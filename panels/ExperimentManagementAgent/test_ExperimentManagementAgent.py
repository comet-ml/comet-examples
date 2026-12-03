"""
Tests for the Experiment Management Agent (Ema) panel.

They run the app with Streamlit's AppTest, offline: a fake Comet API stands in
for comet_ml.API, and a scripted LLM streams its answers and tool calls the
way LiteLLM does. The comet-mcp tools are the real ones.

    pip install "comet-mcp>=1.6.0,<2" litellm streamlit plotly pytest
    pytest test_ExperimentManagementAgent.py
"""

import json
import os
import stat
from typing import Any, Dict, Iterator, List, Optional

import litellm
import pytest
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    Delta,
    Function,
    ModelResponseStream,
    StreamingChoices,
)
from streamlit.testing.v1 import AppTest

HERE = os.path.dirname(os.path.abspath(__file__))
APP_NAME = "ExperimentManagementAgent.py"
PAGE = APP_NAME + ":"  # prefix of the app's widget keys
KEY_VAR = "ANTHROPIC_API_KEY"  # for the default model, anthropic/...
SERVER = "https://comet.example.com"

# Three experiments in the project test-ws/test-proj. "c" never logged val_acc.
EXPERIMENTS = {
    "a" * 32: {"name": "run-a", "metrics": {"val_acc": [0.5, 0.7], "loss": [1.0, 0.6]}},
    "b" * 32: {"name": "run-b", "metrics": {"val_acc": [0.6, 0.9], "loss": [0.9, 0.3]}},
    "c" * 32: {"name": "run-c", "metrics": {"loss": [2.0, 1.5]}},
}


class FakeExperiment:
    def __init__(self, key: str) -> None:
        self.id = key
        self.name = EXPERIMENTS[key]["name"]
        self.url = "%s/test-ws/test-proj/%s" % (SERVER, key)


class FakeAPI:
    """The parts of comet_ml.API that the app and the tools used here call."""

    server_url = SERVER
    api_key = None  # so Opik logging stays off

    def get_default_workspace(self) -> str:
        return "test-ws"

    def get_experiment_by_key(self, key: str) -> FakeExperiment:
        return FakeExperiment(key)

    def _get_project_experiments(self, workspace: str, project: str) -> Dict[str, Any]:
        assert (workspace, project) == ("test-ws", "test-proj")
        return {
            key: {"experimentKey": key, "experimentName": info["name"]}
            for key, info in EXPERIMENTS.items()
        }

    def get_metrics_for_chart(
        self, keys: List[str], metrics: List[str], parameters: Any = None, full: bool = False
    ) -> Dict[str, Any]:
        return {
            key: {
                "experimentName": EXPERIMENTS[key]["name"],
                "metrics": [
                    {"metricName": name, "values": values,
                     "steps": list(range(len(values)))}
                    for name, values in EXPERIMENTS[key]["metrics"].items()
                    if name in metrics
                ],
                "params": None,
            }
            for key in keys
            if key in EXPERIMENTS
        }


def text_chunks(text: str) -> List[ModelResponseStream]:
    """Text streamed a few characters at a time."""
    return [
        ModelResponseStream(
            model="test", choices=[StreamingChoices(index=0, delta=Delta(content=text[i:i + 5]))])
        for i in range(0, len(text), 5)
    ]


def tool_chunk(calls: List[Dict[str, Any]]) -> ModelResponseStream:
    return ModelResponseStream(model="test", choices=[StreamingChoices(
        index=0, finish_reason="tool_calls", delta=Delta(tool_calls=[
            ChatCompletionDeltaToolCall(
                id="call-%d" % n, type="function", index=n,
                function=Function(name=call["name"], arguments=json.dumps(call["args"])))
            for n, call in enumerate(calls)]))])


class ScriptedLLM:
    """Stands in for litellm.completion. Each call answers with the next step
    of the script: {"text": ..., "tools": [{"name": ..., "args": {...}}]}."""

    def __init__(self, *steps: Dict[str, Any]) -> None:
        self.steps = list(steps)
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Iterator[ModelResponseStream]:
        assert kwargs.get("stream") is True
        self.calls.append(kwargs)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        chunks = text_chunks(step.get("text") or "")
        if step.get("tools"):
            chunks.append(tool_chunk(step["tools"]))
        return iter(chunks)

    def tool_results(self, call: int) -> List[str]:
        """The tool results the LLM was sent in its call number `call`."""
        return [m["content"] for m in self.calls[call]["messages"] if m["role"] == "tool"]


@pytest.fixture
def app_file(tmp_path: Any) -> str:
    """The panel without its "%pip" line, which only the panel engine reads."""
    with open(os.path.join(HERE, APP_NAME)) as fp:
        code = "".join(line for line in fp if not line.startswith("%"))
    path = tmp_path / APP_NAME
    path.write_text(code)
    return str(path)


@pytest.fixture(autouse=True)
def environment(tmp_path: Any, monkeypatch: Any) -> None:
    import comet_ml
    from comet_mcp.tools import _clear_cache

    monkeypatch.setattr(comet_ml, "API", FakeAPI)
    for var in (KEY_VAR, "OPIK_API_KEY", "COMET_AGENT_MODEL", "OTEL_ENABLED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("COMET_WORKSPACE", "test-ws")
    monkeypatch.setenv("COMET_PROJECT_NAME", "test-proj")
    monkeypatch.setenv("COMET_AGENT_STATE_DIR", str(tmp_path / "state"))
    skills = tmp_path / "skills" / "comet-query"
    skills.mkdir(parents=True)
    (skills / "SKILL.md").write_text("---\nname: comet-query\n---\n\nTEST QUERY GUIDE\n")
    monkeypatch.setenv("COMET_AGENT_SKILLS_DIR", str(tmp_path / "skills"))
    _clear_cache()


def use_llm(monkeypatch: Any, *steps: Dict[str, Any]) -> ScriptedLLM:
    monkeypatch.setenv(KEY_VAR, "test-key")
    llm = ScriptedLLM(*steps)
    monkeypatch.setattr(litellm, "completion", llm)
    return llm


def run(app_file: str) -> AppTest:
    at = AppTest.from_file(app_file, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def ask(at: AppTest, question: str) -> AppTest:
    at.chat_input[0].set_value(question).run()
    assert not at.exception, at.exception
    return at


def agent_state(at: AppTest) -> Dict[str, Any]:
    return at.session_state["comet_agent"][APP_NAME]


def markdown(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_without_an_llm_key_there_is_no_chat_box(app_file: str) -> None:
    at = run(app_file)

    assert not at.chat_input
    assert any("Enter an API key" in c.value for c in at.caption)
    assert at.text_input(key=PAGE + "key:" + KEY_VAR).value == ""
    assert "test-ws" in markdown(at) and "test-proj" in markdown(at)


def test_streamed_answer(app_file: str, monkeypatch: Any) -> None:
    llm = use_llm(monkeypatch, {"text": "Hello, **world**."})

    at = ask(run(app_file), "hi")

    assert "Hello, **world**." in markdown(at)
    history = agent_state(at)["history"]
    assert [(h["role"], h["content"]) for h in history] == [
        ("user", "hi"), ("assistant", "Hello, **world**.")]
    system = llm.calls[0]["messages"][0]["content"]
    assert "Workspace: test-ws" in system and "Project: test-proj" in system


def test_tools_offered(app_file: str, monkeypatch: Any) -> None:
    llm = use_llm(monkeypatch, {"text": "ok"})

    ask(run(app_file), "hi")

    names = [spec["function"]["name"] for spec in llm.calls[0]["tools"]]
    assert len(names) == len(set(names))
    # rank_experiments comes from comet-mcp; the panel adds plot_metrics and
    # read_comet_guide.
    for name in ("rank_experiments", "get_experiment_summary", "list_views",
                 "plot_metrics", "read_comet_guide"):
        assert name in names
    assert "get_session_info" not in names


def test_rank_experiments_then_answer(app_file: str, monkeypatch: Any) -> None:
    llm = use_llm(
        monkeypatch,
        {"text": "Ranking the runs.", "tools": [{"name": "rank_experiments", "args": {
            "workspace": "test-ws", "project_name": "test-proj",
            "metric_names": ["val_acc"]}}]},
        {"text": "run-b is best."},
    )

    at = ask(run(app_file), "Which run has the best val_acc?")

    result = json.loads(llm.tool_results(1)[0])
    assert result["direction"] == "max"
    assert [row["name"] for row in result["experiments"]] == ["run-b", "run-a"]
    assert result["experiments_with_metric"] == 2
    # The text written before the tool call stays, followed by the answer.
    assert agent_state(at)["display"][-1]["content"] == "Ranking the runs.\n\nrun-b is best."
    assert [h["role"] for h in agent_state(at)["history"]] == [
        "user", "assistant", "tool", "assistant"]


def test_plot_metrics_shows_a_chart(app_file: str, monkeypatch: Any) -> None:
    keys = list(EXPERIMENTS)[:2]
    llm = use_llm(
        monkeypatch,
        {"tools": [{"name": "plot_metrics",
                    "args": {"experiment_keys": keys, "metric_names": ["loss"]}}]},
        {"text": "Here is the loss."},
    )

    at = ask(run(app_file), "Plot the loss")

    result = json.loads(llm.tool_results(1)[0])
    assert result["shown"] is True
    assert set(result["summary"]["loss"]) == {"run-a", "run-b"}
    entry = agent_state(at)["display"][-1]
    assert len(entry["figures"]) == 1
    assert len(at.get("plotly_chart")) == 1


def test_failed_tool_is_reported_to_the_llm(app_file: str, monkeypatch: Any) -> None:
    llm = use_llm(
        monkeypatch,
        {"tools": [{"name": "read_comet_guide", "args": {"skill": "no-such-guide"}}]},
        {"text": "That guide doesn't exist."},
    )

    ask(run(app_file), "Read a guide")

    assert "not available" in llm.tool_results(1)[0]


def test_llm_error_drops_the_turn(app_file: str, monkeypatch: Any) -> None:
    use_llm(monkeypatch, RuntimeError("provider is down"))

    at = ask(run(app_file), "hi")

    assert any("provider is down" in e.value for e in at.error)
    assert agent_state(at)["history"] == []
    assert agent_state(at)["display"] == []


def test_interrupted_turn_is_closed(app_file: str, monkeypatch: Any) -> None:
    use_llm(monkeypatch, {"text": "first answer"})
    at = ask(run(app_file), "first")
    state = agent_state(at)
    # A rerun in the middle of a turn leaves a question and a tool call unanswered.
    state["history"] += [
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "x", "type": "function",
            "function": {"name": "list_projects", "arguments": "{}"}}]},
    ]
    state["display"].append({"role": "user", "content": "second"})

    at.run()

    assert [(h["role"], h["content"]) for h in state["history"]][-2:] == [
        ("user", "second"), ("assistant", "(Interrupted before answering.)")]


def test_comet_query_guide_is_in_the_prompt(app_file: str, monkeypatch: Any) -> None:
    llm = use_llm(monkeypatch, {"text": "ok"})

    ask(run(app_file), "hi")

    system = llm.calls[0]["messages"][0]["content"]
    assert "TEST QUERY GUIDE" in system
    assert "Answering well:" not in system


def test_fallback_rules_without_the_guide(
    app_file: str, monkeypatch: Any, tmp_path: Any
) -> None:
    monkeypatch.setenv("COMET_AGENT_SKILLS_DIR", str(tmp_path / "missing"))
    llm = use_llm(monkeypatch, {"text": "ok"})

    ask(run(app_file), "hi")

    system = llm.calls[0]["messages"][0]["content"]
    assert "Answering well:" in system


def test_keys_stay_in_the_environment_not_on_disk(
    app_file: str, monkeypatch: Any, tmp_path: Any
) -> None:
    llm = ScriptedLLM({"text": "answer"})
    monkeypatch.setattr(litellm, "completion", llm)
    at = run(app_file)
    field = PAGE + "key:" + KEY_VAR

    at.text_input(key=field).set_value("sk-test-123").run()
    assert os.environ.get(KEY_VAR) == "sk-test-123"
    assert at.text_input(key=field).value == "sk-test-123"  # still shown (as dots)
    ask(at, "first question")

    files = list((tmp_path / "state").glob("*.json"))
    assert len(files) == 1
    assert stat.S_IMODE(files[0].stat().st_mode) == 0o600
    saved = files[0].read_text()
    assert "sk-test-123" not in saved
    assert "first question" in saved

    # Emptying the field removes the key.
    at.text_input(key=field).set_value("").run()
    assert KEY_VAR not in os.environ


def test_forget_keys(app_file: str, monkeypatch: Any) -> None:
    monkeypatch.setenv(KEY_VAR, "sk-test-123")
    monkeypatch.setenv("OPIK_API_KEY", "opik-test-456")
    at = run(app_file)

    next(b for b in at.button if b.label == "Forget keys").click().run()

    assert KEY_VAR not in os.environ and "OPIK_API_KEY" not in os.environ
    assert at.text_input(key=PAGE + "key:" + KEY_VAR).value == ""


def test_chat_survives_a_new_session(app_file: str, monkeypatch: Any) -> None:
    use_llm(monkeypatch, {"text": "remembered answer"})
    first = ask(run(app_file), "remember me")

    second = run(app_file)  # as after Comet remounts the panel

    assert [d["content"] for d in agent_state(second)["display"]] == [
        "remember me", "remembered answer"]
    assert agent_state(second)["chat_id"] == agent_state(first)["chat_id"]

    next(b for b in second.button if b.label == "New chat").click().run()
    assert agent_state(second)["display"] == []
    assert agent_state(second)["chat_id"] != agent_state(first)["chat_id"]
