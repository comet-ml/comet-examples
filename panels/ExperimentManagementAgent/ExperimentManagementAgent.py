%pip install comet-mcp>=1.6.0,<2

# The panel engine wraps this code in a try: block, where Streamlit would
# display a module docstring, so this header is comments.
#
# Experiment Management Agent (Ema): a Streamlit chat app that answers
# questions about Comet experiments using the comet-mcp tools and the
# comet_ml SDK.
#
# Runs two ways:
#
# * As a Comet Python panel. The "%pip install" line above is for the panel
#   engine. Inside a panel, the tools use the panel's own Comet credentials,
#   and the agent knows which workspace, project and experiments the panel is
#   showing.
# * Locally, without the "%pip" line (see the README), with `streamlit run`,
#   COMET_API_KEY set (or `comet login`), and the LLM provider's key in the
#   environment or Settings.
#
# The LLM is called through LiteLLM, so any provider works: set the model to
# e.g. "anthropic/claude-sonnet-5-5", "openai/gpt-5", "gemini/gemini-2.5-pro".

import datetime
import html
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import comet_ml
import litellm
import plotly.graph_objects as go
import plotly.io
import streamlit as st

# comet-mcp otherwise writes OpenTelemetry traces to ./traces.jsonl forever.
os.environ.setdefault("OTEL_ENABLED", "false")

from comet_mcp import tool_loader  # noqa: F401  (registers the tools)
from comet_mcp.session import session_context
from comet_mcp.utils import registry

DEFAULT_MODEL = os.environ.get("COMET_AGENT_MODEL", "anthropic/claude-sonnet-5-5")
DEFAULT_OPIK_PROJECT = os.environ.get("OPIK_PROJECT_NAME", "experiment-management-agent")
# Settings and chat are saved here, one file per panel, so they survive the
# Comet page refreshing the panel (which can start a new Streamlit session).
STATE_DIR = os.environ.get(
    "COMET_AGENT_STATE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "experiment-management-agent"))
# API keys are not among them: they go in environment variables (see store_key).
SAVED_SETTINGS: Dict[str, Any] = {
    "llm_model": DEFAULT_MODEL,
    "log_to_opik": True, "opik_project": DEFAULT_OPIK_PROJECT,
}
# The environment variable LiteLLM reads each provider's key from. Others are
# asked of LiteLLM, which names them only while they are unset.
PROVIDER_KEY_VARS = {
    "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY", "mistral": "MISTRAL_API_KEY", "groq": "GROQ_API_KEY",
    "cohere": "COHERE_API_KEY", "xai": "XAI_API_KEY", "deepseek": "DEEPSEEK_API_KEY",
    "openrouter": "OPENROUTER_API_KEY", "together_ai": "TOGETHERAI_API_KEY",
}
KEY_FIELDS = ("LLM API key", "Opik API key")
MAX_TOOL_ROUNDS = 15
MAX_TOOL_RESULT_CHARS = 20_000
MAX_CONTEXT_KEYS = 50

# comet-mcp tools that are no use in a chat (server bookkeeping).
SKIPPED_TOOLS = {"get_session_info"}

# comet-mcp keeps one module-level API object; sessions take turns with it.
_MCP_LOCK = threading.Lock()

try:  # comet_ml.views arrived in comet_ml 3.59.0
    from comet_ml import views as comet_views

    if not hasattr(comet_views, "build_view"):
        comet_views = None
except ImportError:
    comet_views = None

try:  # in the panel engine image; optional when running locally
    import opik
except ImportError:
    opik = None

st.set_page_config(page_title="Experiment Management Agent", page_icon="☄️", layout="wide")


# ---------------------------------------------------------------------------
# Comet context
# ---------------------------------------------------------------------------


# The panel engine runs each panel as its own page, and pages can share a
# Streamlit session, so everything this agent keeps is per page: data in
# state(), widget values under wkey(...). (The engine does the same with its
# config, in st.session_state["comet_config_override"][page].)
PAGE = os.path.basename(__file__)


def state() -> Dict[str, Any]:
    """This page's own part of the Streamlit session state."""
    return st.session_state.setdefault("comet_agent", {}).setdefault(PAGE, {})


def wkey(name: str) -> str:
    """A widget key that is unique to this page."""
    return "%s:%s" % (PAGE, name)


def in_comet_panel() -> bool:
    """True when the Comet panel engine is running this page."""
    return "comet_config_override" in st.session_state


def get_api() -> comet_ml.API:
    if "comet_api" not in state():
        state()["comet_api"] = comet_ml.API()
    return state()["comet_api"]


def get_comet_context(api: comet_ml.API) -> Dict[str, Any]:
    """Workspace, project and experiment keys this chat is about."""
    if "comet_context" in state():
        return state()["comet_context"]
    context: Dict[str, Any] = {"workspace": None, "project": None, "keys": []}
    if in_comet_panel():
        for field, getter in (
            ("workspace", api.get_panel_workspace),
            ("project", api.get_panel_project_name),
            ("keys", api.get_panel_experiment_keys),
        ):
            try:
                context[field] = getter()
            except Exception:
                pass
    if not context["workspace"]:
        context["workspace"] = os.environ.get("COMET_WORKSPACE")
        if not context["workspace"]:
            try:
                context["workspace"] = api.get_default_workspace()
            except Exception:
                pass
    if not context["project"]:
        context["project"] = os.environ.get("COMET_PROJECT_NAME")
    # An experiment page's panel gets just that experiment's key; the panel
    # gets no other sign of which page it is on.
    context["experiment"] = None
    if len(context["keys"] or []) == 1:
        try:
            experiment = api.get_experiment_by_key(context["keys"][0])
            context["experiment"] = {"key": context["keys"][0], "name": experiment.name,
                                     "url": experiment.url}
        except Exception:
            context["experiment"] = {"key": context["keys"][0], "name": None, "url": None}
    state()["comet_context"] = context
    return context


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def plot_metrics(
    experiment_keys: List[str], metric_names: List[str], x_axis: str = "step"
) -> Dict[str, Any]:
    """Draw line charts of metrics for experiments in the chat.

    Use this whenever the user asks to see, show, plot or compare curves.
    The chart is shown to the user; you get a short summary back.

    Args:
        experiment_keys: Experiment keys (ids) to plot; at most 20.
        metric_names: Metric names to plot, one chart per metric.
        x_axis: "step", "epoch" or "duration".
    """
    api = get_api()
    keys = experiment_keys[:20]
    results = api.get_metrics_for_chart(keys, metric_names) or {}
    colors: Dict[str, Any] = {}
    if in_comet_panel():
        try:
            colors = api.get_panel_experiment_colors() or {}
        except Exception:
            colors = {}
    x_field = {"step": "steps", "epoch": "epochs", "duration": "durations"}.get(
        x_axis, "steps"
    )
    summary: Dict[str, Any] = {}
    for metric_name in metric_names:
        fig = go.Figure()
        for key, result in results.items():
            name = result.get("experimentName") or key[:9]
            for metric in result.get("metrics", []):
                if metric.get("metricName") != metric_name:
                    continue
                ys = metric.get("values") or []
                xs = metric.get(x_field) or []
                if not any(x is not None for x in xs):
                    xs = list(range(len(ys)))
                color = (colors.get(key) or {}).get("primary")
                fig.add_trace(
                    go.Scatter(x=xs, y=ys, mode="lines", name=name,
                               line=dict(color=color) if color else None)
                )
                if ys:
                    summary.setdefault(metric_name, {})[name] = {
                        "points": len(ys), "last": ys[-1],
                        "min": min(ys), "max": max(ys),
                    }
        fig.update_layout(title=metric_name, xaxis_title=x_axis,
                          margin=dict(l=10, r=10, t=40, b=10), height=350)
        if fig.data:
            state()["pending_figures"].append(fig)
    if not summary:
        return {"shown": False, "message": "No data found for those metrics."}
    return {"shown": True, "summary": summary}


def create_project_view(
    project_name: str,
    view_name: str,
    panels: List[Dict[str, Any]],
    workspace: Optional[str] = None,
) -> Dict[str, Any]:
    """Save a new dashboard view on a project (a write: confirm with the user first).

    Read the project's real metric and parameter names first with
    get_project_logged_item_names. Never overwrites an existing view.

    Each item of panels is a dict with "type" and that type's fields:
    {"type": "line", "metrics": ["loss", "val_loss"], "x": "step"},
    {"type": "scalar", "metric": "val_acc", "aggregation": "max"},
    {"type": "bar", "metric": "val_acc", "aggregation": "last"},
    {"type": "parallel", "params": ["lr"], "metrics": ["val_loss"], "target": "val_loss"}.
    Aggregations: last, first, min, max, mean, median, sum, count.

    Args:
        project_name: The project to add the view to.
        view_name: A view name not yet used in the project.
        panels: The panels, in order (format above).
        workspace: Workspace; defaults to the chat's workspace.
    """
    api = get_api()
    workspace = workspace or get_comet_context(api)["workspace"]
    built = []
    for spec in panels:
        kind = spec.get("type")
        if kind == "line":
            built.append(comet_views.line_panel(spec["metrics"], x=spec.get("x", "step")))
        elif kind == "scalar":
            built.append(comet_views.scalar_panel(
                spec["metric"], aggregation=spec.get("aggregation", "last")))
        elif kind == "bar":
            built.append(comet_views.bar_panel(
                spec["metric"], aggregation=spec.get("aggregation", "last")))
        elif kind == "parallel":
            built.append(comet_views.parallel_panel(
                spec["params"], metrics=spec.get("metrics", ()),
                target=spec.get("target", "")))
        else:
            raise ValueError("Unknown panel type %r" % kind)
    view = comet_views.build_view(
        view_name, sections=[comet_views.Section(view_name, built, columns=2)]
    )
    api.create_view(workspace, project_name, view)
    return {"created": True, "workspace": workspace, "project": project_name,
            "view": view_name, "panels": len(built)}


# ---------------------------------------------------------------------------
# Comet guides: the agent skills in github.com/comet-ml/comet-python-sdk
# ---------------------------------------------------------------------------

# The skills decide what to do; the code that runs is always comet_ml from PyPI.
GUIDES_URL = "https://raw.githubusercontent.com/comet-ml/comet-python-sdk/{ref}/skills/{path}"
GUIDES = {
    "comet-query": "answering questions from experiments and metrics",
    "comet-views": "building dashboard views and Python/JavaScript panels",
    "comet-experiments": "adding Comet tracking to training code; runs and sweeps",
    "comet-registry": "registering, promoting and loading models",
    "comet-ml": "SDK reference: configuration, object model, finding APIs",
}
GUIDE_FILE = re.compile(r"^(SKILL\.md|references/[a-z0-9_-]+\.md)$")
GUIDE_RETRY_SECONDS = 600  # retry failed fetches (e.g. before the repo is public)
_guide_cache: Dict[str, Tuple[float, Optional[str]]] = {}
_guide_lock = threading.Lock()


def guide_text(skill: str, file: str = "SKILL.md") -> Optional[str]:
    """A file of one of Comet's agent skills, without its front matter; None
    if it can't be read. Read from COMET_AGENT_SKILLS_DIR when that is set,
    else from GitHub at the tag matching the installed comet_ml, else main.
    Shared by every session on this panel server."""
    if skill not in GUIDES or not GUIDE_FILE.match(file):
        return None
    path = "%s/%s" % (skill, file)
    local = os.environ.get("COMET_AGENT_SKILLS_DIR")
    text: Optional[str] = None
    if local:
        try:
            with open(os.path.join(local, skill, file)) as fp:
                text = fp.read()
        except OSError:
            return None
    else:
        with _guide_lock:
            cached = _guide_cache.get(path)
        if cached and (cached[1] is not None
                       or time.time() - cached[0] < GUIDE_RETRY_SECONDS):
            return cached[1]
        for ref in (comet_ml.__version__, "main"):
            try:
                with urllib.request.urlopen(GUIDES_URL.format(ref=ref, path=path),
                                            timeout=5) as response:
                    text = response.read().decode("utf-8")
                break
            except Exception:
                continue
        with _guide_lock:
            _guide_cache[path] = (time.time(), text)
    if text and text.startswith("---"):
        # Drop the YAML front matter (name, description, versions).
        end = text.find("\n---", 3)
        if end != -1:
            text = text[end + 4:]
    return text.strip() if text else None


def read_comet_guide(skill: str, file: str = "SKILL.md") -> Dict[str, Any]:
    """Read one of Comet's guides (agent skills) or a file it links to.

    Read the guide that fits before building views or panels (comet-views),
    or for SDK details (comet-ml). Guides: comet-query (answering questions),
    comet-views (views and Python/JavaScript panels), comet-experiments
    (tracking training code), comet-registry (model registry), comet-ml (SDK
    reference).

    Args:
        skill: Guide name, e.g. "comet-views".
        file: "SKILL.md" or a linked file such as "references/javascript-panels.md".
    """
    text = guide_text(skill, file)
    if text is None:
        return {"error": "Guide %s/%s is not available." % (skill, file)}
    return {"skill": skill, "file": file, "text": text}


# comet-mcp (1.6.0 or later) provides the rest, including rank_experiments.
LOCAL_TOOLS: Dict[str, Callable[..., Any]] = {
    "plot_metrics": plot_metrics, "read_comet_guide": read_comet_guide}
if comet_views is not None:  # comet_ml 3.59.0 or later
    LOCAL_TOOLS["create_project_view"] = create_project_view


def local_tool_spec(func: Callable[..., Any]) -> Dict[str, Any]:
    # Reuse comet-mcp's schema generation without registering the function.
    return {"type": "function", "function": {
        "name": func.__name__,
        "description": (func.__doc__ or "").strip(),
        "parameters": registry._generate_input_schema(func)}}


def tool_specs() -> List[Dict[str, Any]]:
    specs = []
    # Read comet-mcp's own tool table: its Tool objects name the schema field
    # differently in mcp 1.x and 2.x, and released comet-mcp (1.4.2) has no
    # public accessor for it.
    for name, info in registry._tools.items():
        if name in SKIPPED_TOOLS:
            continue
        specs.append({"type": "function", "function": {
            "name": name,
            "description": info.get("description") or "",
            "parameters": info["input_schema"]}})
    for func in LOCAL_TOOLS.values():
        specs.append(local_tool_spec(func))
    return specs


def run_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Run a tool; return {"text": ..., "is_error": bool}."""
    if name in LOCAL_TOOLS:
        try:
            result = LOCAL_TOOLS[name](**arguments)
            return {"text": json.dumps(result, indent=2, default=str), "is_error": False}
        except Exception as exc:
            return {"text": "Error calling tool %s: %s" % (name, exc), "is_error": True}
    with _MCP_LOCK:
        session_context._api = get_api()
        session_context._initialized = True
        items = registry.call_tool(name, arguments)
    text = "\n".join(item.get("text", "") for item in items)
    return {"text": text, "is_error": any(item.get("is_error") for item in items)}


# ---------------------------------------------------------------------------
# Opik logging
# ---------------------------------------------------------------------------


def is_jwt(key: Optional[str]) -> bool:
    """A panel's Comet key is a short-lived project JWT, which Opik rejects."""
    return bool(key) and key.startswith("eyJ") and key.count(".") == 2


def default_opik_key() -> Optional[str]:
    """OPIK_API_KEY, else this session's Comet API key unless it is a panel JWT."""
    if os.environ.get("OPIK_API_KEY"):
        return os.environ["OPIK_API_KEY"]
    try:
        key = get_api().api_key
    except Exception:
        return None
    return None if is_jwt(key) else key


def opik_host() -> str:
    """Opik's API on the same server as Comet (OPIK_URL_OVERRIDE wins)."""
    if os.environ.get("OPIK_URL_OVERRIDE"):
        return os.environ["OPIK_URL_OVERRIDE"]
    try:
        from comet_ml.config import get_config

        url = get_config("comet.url_override") or ""
    except Exception:
        url = ""
    parts = urllib.parse.urlparse(url or "https://www.comet.com/")
    return "%s://%s/opik/api" % (parts.scheme or "https", parts.netloc or "www.comet.com")


def get_opik_client(api_key: str, workspace: str, project: str) -> Any:
    """One Opik client per session and settings; None if Opik is unavailable."""
    if opik is None or not api_key or not workspace:
        return None
    settings = (api_key, workspace, project, opik_host())
    if state().get("opik_settings") != settings:
        state()["opik_client"] = opik.Opik(
            project_name=project, workspace=workspace, host=settings[3],
            api_key=api_key, _show_misconfiguration_message=False)
        state()["opik_settings"] = settings
    return state()["opik_client"]


def now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


class TurnLog:
    """Logs one question and its answer to Opik as a trace with LLM and tool
    spans. The turn is collected as it happens and written once at the end,
    since updating just-created traces can lose data with Opik's batching.
    Logging problems are shown in Settings and never break the chat."""

    def __init__(self, client: Any, thread_id: str, question: str,
                 metadata: Dict[str, Any]) -> None:
        self.client = client
        self.thread_id = thread_id
        self.question = question
        self.metadata = metadata
        self.start = now()
        self.spans: List[Dict[str, Any]] = []

    def llm(self, model: str, messages: List[Dict[str, Any]], response: Any,
            start: datetime.datetime) -> None:
        usage = getattr(response, "usage", None)
        provider, _, name = model.rpartition("/")
        self.spans.append(dict(
            name=name or model, type="llm", start_time=start, end_time=now(),
            input={"messages": list(messages)},
            output=assistant_message(response.choices[0].message),
            model=name or model, provider=provider or None,
            usage={"prompt_tokens": usage.prompt_tokens,
                   "completion_tokens": usage.completion_tokens,
                   "total_tokens": usage.total_tokens} if usage else None))

    def tool(self, name: str, arguments: Dict[str, Any], result: Dict[str, Any],
             start: datetime.datetime) -> None:
        self.spans.append(dict(
            name=name, type="tool", start_time=start, end_time=now(),
            input=arguments, output={"result": result["text"]},
            error_info={"exception_type": "ToolError", "message": result["text"][:500],
                        "traceback": ""} if result["is_error"] else None))

    def end(self, answer: Optional[str] = None, error: Optional[Exception] = None) -> None:
        if self.client is None:
            return
        try:
            trace = self.client.trace(
                name="chat", start_time=self.start, end_time=now(),
                input={"question": self.question},
                output={"answer": answer} if error is None else None,
                error_info={"exception_type": type(error).__name__, "message": str(error),
                            "traceback": ""} if error is not None else None,
                thread_id=self.thread_id, metadata=self.metadata, tags=["experiment-management-agent"])
            for span in self.spans:
                self.client.span(trace_id=trace.id, **span)
            self.client.flush(timeout=10)
            state().pop("opik_error", None)
        except Exception as exc:
            state()["opik_error"] = str(exc)


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

# What each tool call is doing, in words, for the progress line. Fields come
# from the call's arguments (see describe_call); unknown tools get their name.
TOOL_ACTIONS = {
    "get_default_workspace": "Finding your default workspace",
    "list_projects": "Listing projects in {workspace}",
    "get_project_details": "Reading project {project}",
    "validate_project": "Checking project {project}",
    "get_project_logged_item_names": "Looking up metric and parameter names in {project}",
    "get_project_tags": "Reading tags in {project}",
    "list_views": "Listing views in {project}",
    "list_experiments": "Listing experiments in {project}",
    "get_all_experiments_summary": "Summarizing experiments in {project}",
    "query_experiments": "Finding experiments where {name} {comparison} {value}",
    "find_tagged_experiments": "Finding experiments tagged {tag}",
    "experiment_spreadsheet": "Making a spreadsheet of {experiments}",
    "get_experiment_details": "Reading details of {experiments}",
    "get_experiment_summary": "Summarizing {experiments}",
    "get_experiment_parameters": "Reading parameters of {experiments}",
    "get_experiment_metric_data": "Reading {metrics} for {experiments}",
    "get_experiment_training_progress": "Checking training progress of {experiments}",
    "get_experiment_output": "Reading console output of {experiments}",
    "get_experiment_code": "Reading code of {experiments}",
    "get_experiment_assets": "Listing assets of {experiments}",
    "analyze_experiment_asset": "Analyzing assets of {experiments}",
    "get_javascript_panel": "Reading a JavaScript panel",
    "create_javascript_panel": "Creating panel {panel_name}",
    "update_javascript_panel": "Updating a JavaScript panel",
    "plot_metrics": "Plotting {metrics} for {experiments}",
    "rank_experiments": "Ranking experiments in {project} by {metrics}",
    "read_comet_guide": "Reading Comet's {skill} guide",
    "create_project_view": "Creating view {view_name}",
}


class _Blank(dict):  # type: ignore[type-arg]
    def __missing__(self, key: str) -> str:
        return "?"


def describe_call(name: str, args: Dict[str, Any], context: Dict[str, Any]) -> str:
    """A short description of a tool call, e.g. "Reading loss for 3 experiments"."""
    template = TOOL_ACTIONS.get(name)
    if template is None:
        return name.replace("_", " ").capitalize()
    keys = args.get("experiment_ids") or args.get("experiment_keys") or (
        [args["experiment_id"]] if args.get("experiment_id") else [])
    if len(keys) == 1:
        experiment = context.get("experiment") or {}
        if keys[0] == experiment.get("key") and experiment.get("name"):
            experiments = experiment["name"]
        else:
            experiments = "experiment %s" % str(keys[0])[:9]
    else:
        experiments = "%d experiments" % len(keys)
    metrics = [str(m) for m in args.get("metric_names") or []]
    fields = _Blank({key: value for key, value in args.items()
                     if isinstance(value, (str, int, float))})
    fields.update(
        workspace=args.get("workspace") or context.get("workspace") or "your workspace",
        project=args.get("project_name") or context.get("project") or "the project",
        experiments=experiments,
        metrics=(", ".join(metrics[:3]) + (" and %d more" % (len(metrics) - 3)
                                           if len(metrics) > 3 else "")) or "metrics",
    )
    return template.format_map(fields)


class Progress:
    """Live feedback inside the answer bubble while a question is answered: a
    status line naming the current step (expand it for finished steps and
    their times) and the text streaming in as the model writes it. Text the
    model writes between tool calls stays, followed by the final answer; once
    done, the status goes and only that text (and any charts) is kept."""

    DRAW_INTERVAL = 0.05  # seconds between redraws of the streaming text

    def __init__(self, context: Dict[str, Any]) -> None:
        self.context = context
        self.started = time.monotonic()
        self.steps = 0
        self.status_slot = st.empty()
        self.status = self.status_slot.status("Thinking...", expanded=False)
        self.figures = st.container()
        self.answer = st.empty()
        self.written: List[str] = []  # text of finished rounds
        self.text = ""  # text of this round so far
        self.drawn_at = 0.0
        self.step = ""
        self.step_started = 0.0

    def thinking(self) -> None:
        self.text = ""
        self.status.update(label="Thinking..." if not self.steps
                           else "Looking at the results (%d step%s so far)..."
                           % (self.steps, "" if self.steps == 1 else "s"),
                           state="running")

    def tool_started(self, name: str, args: Dict[str, Any]) -> None:
        self.steps += 1
        self.step = describe_call(name, args, self.context)
        self.step_started = time.monotonic()
        self.status.update(label="%s..." % self.step, state="running")

    def tool_finished(self, result: Dict[str, Any]) -> None:
        took = time.monotonic() - self.step_started
        if result["is_error"]:
            self.status.markdown(":orange[%s: failed] (%.1fs)" % (self.step, took))
        else:
            self.status.markdown("%s (%.1fs)" % (self.step, took))

    def draw(self, cursor: bool) -> None:
        text = "\n\n".join(self.written + ([self.text.strip()] if self.text.strip() else []))
        if text:
            self.answer.markdown(text + (" ▌" if cursor else ""))
        self.drawn_at = time.monotonic()

    def text_arrived(self, delta: str) -> None:
        self.text += delta
        if time.monotonic() - self.drawn_at >= self.DRAW_INTERVAL:
            self.draw(cursor=True)

    def tool_call_arrived(self) -> None:
        """The model has moved on from writing to calling a tool: drop the cursor."""
        if self.text:
            self.draw(cursor=False)

    def round_finished(self) -> None:
        if self.text.strip():
            self.written.append(self.text.strip())
        self.text = ""
        self.draw(cursor=False)

    def finished(self, entry: Dict[str, Any], index: int) -> None:
        """Turn the live bubble into the finished answer, in place: drop the
        status and show the charts and the whole answer."""
        self.status_slot.empty()
        with self.figures:
            for n, fig in enumerate(entry.get("figures", [])):
                st.plotly_chart(fig, width="stretch", key=wkey("fig-%d-%d" % (index, n)))
        self.answer.markdown(entry["content"])

    def failed(self) -> None:
        self.status.update(label="Stopped by an error", state="error")


def complete(model: str, messages: List[Dict[str, Any]], specs: List[Dict[str, Any]],
             progress: Progress) -> Any:
    """One streamed LLM call: show its text as it arrives, and return the
    whole response, as a non-streamed call would."""
    # LiteLLM reads the provider's key from its environment variable.
    stream = litellm.completion(model=model, messages=messages, tools=specs, stream=True)
    chunks = []
    for chunk in stream:
        chunks.append(chunk)
        if chunk.choices:
            delta = chunk.choices[0].delta
            text = getattr(delta, "content", None)
            if text:
                progress.text_arrived(text)
            elif getattr(delta, "tool_calls", None):
                progress.tool_call_arrived()
    return litellm.stream_chunk_builder(chunks, messages=messages)


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------


# Used when Comet's comet-query guide can't be read (e.g. no network).
FALLBACK_RULES = [
    "- Never invent metric, parameter or experiment names: look them up "
    "(get_project_logged_item_names lists a project's metric and parameter names).",
    "- 'Best' depends on the metric: max for accuracy-like names, min for "
    "loss/error-like names. Say which you used.",
    "- Summaries give max, min and current (last) values; 'final' means the "
    "last value, not the max.",
    "- A metric missing from some runs is information, not zero.",
    "- For more than about 8 runs, summarize in a table instead of listing all.",
]


def system_prompt(context: Dict[str, Any]) -> str:
    keys = context.get("keys") or []
    lines = [
        "You are the Experiment Management Agent, a chat panel inside Comet. "
        "Answer questions about the user's experiments, metrics, parameters, "
        "projects and views by calling your tools.",
        "",
        "Context:",
        "- Workspace: %s" % (context.get("workspace") or "unknown; ask or use get_default_workspace"),
        "- Project: %s" % (context.get("project") or "unknown; ask or use list_projects"),
    ]
    experiment = context.get("experiment")
    if experiment:
        lines.append(
            "- This chat is a panel showing one experiment, usually on that "
            "experiment's own page. 'This experiment', 'this run' or 'it' means "
            "key %s%s%s." % (
                experiment["key"],
                ", named %s" % experiment["name"] if experiment.get("name") else "",
                ", at %s" % experiment["url"] if experiment.get("url") else "")
        )
    elif keys:
        lines.append(
            "- This chat is a panel on the project page, showing %d experiment(s). "
            "'These experiments' or 'the selected runs' means these keys%s: %s"
            % (len(keys), " (first %d)" % MAX_CONTEXT_KEYS if len(keys) > MAX_CONTEXT_KEYS else "",
               ", ".join(keys[:MAX_CONTEXT_KEYS]))
        )
    lines += [
        "",
        "In this panel:",
        "- You can't run code. Where a guide says to write a Python script, use "
        "your tools instead; if no tool fits, say what you can't do.",
        "- Always pass workspace and project explicitly to tools.",
        "- For questions across many experiments (best, worst, top N, compare "
        "runs by a metric, which settings work), call rank_experiments first: one "
        "call covers the whole project. Then use per-experiment tools only for "
        "the few runs you need details on.",
        "- To show curves, call plot_metrics; the user sees the chart, so don't "
        "repeat every number.",
        "- Link experiments you cite with the URL from rank_experiments or "
        "get_experiment_details.",
        "- Use Markdown; keep answers short.",
        "- Before any tool that creates or updates something (views, panels), "
        "describe exactly what you will do and wait for the user to say yes in "
        "a later message.",
        "- More of Comet's guides, read with read_comet_guide when a question "
        "needs them: %s." % "; ".join("%s (%s)" % item for item in GUIDES.items()),
        "",
    ]
    guide = guide_text("comet-query")
    if guide:
        lines += [
            "Comet's guide for answering questions (the comet-query skill) "
            "follows. Follow it; where it differs from the rules above, the "
            "rules above win. Read the files it links with read_comet_guide.",
            "",
            guide,
        ]
    else:
        lines += ["Answering well:"] + FALLBACK_RULES
    return "\n".join(lines)


def assistant_message(message: Any) -> Dict[str, Any]:
    """LiteLLM response message -> history dict."""
    out: Dict[str, Any] = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        out["tool_calls"] = [
            {"id": call.id, "type": "function",
             "function": {"name": call.function.name,
                          "arguments": call.function.arguments or "{}"}}
            for call in message.tool_calls
        ]
    return out


def respond(model: str, log: TurnLog, index: int) -> Dict[str, Any]:
    """Run the tool loop for the latest user message, showing progress in a
    new answer bubble that becomes the answer; return its display entry,
    which will be display item `index`."""
    context = get_comet_context(get_api())
    specs = tool_specs()
    entry: Dict[str, Any] = {"role": "assistant", "content": "", "figures": []}
    state()["pending_figures"] = entry["figures"]

    with st.chat_message("assistant"):
        progress = Progress(context)
        try:
            run_tool_loop(model, context, specs, entry, log, progress)
        except Exception as exc:
            progress.failed()
            log.end(error=exc)
            raise
        progress.finished(entry, index)
    log.end(answer=entry["content"])
    return entry


def run_tool_loop(model: str,
                  context: Dict[str, Any], specs: List[Dict[str, Any]],
                  entry: Dict[str, Any], log: TurnLog, progress: Progress) -> None:
    history: List[Dict[str, Any]] = state()["history"]
    for _ in range(MAX_TOOL_ROUNDS):
        messages = [{"role": "system", "content": system_prompt(context)}]
        messages += history
        start = now()
        progress.thinking()
        response = complete(model, messages, specs, progress)
        log.llm(model, messages, response, start)
        message = response.choices[0].message
        history.append(assistant_message(message))
        progress.round_finished()
        if not message.tool_calls:
            # Keep what the model wrote between tool calls, then the answer.
            entry["content"] = "\n\n".join(progress.written)
            break
        for call in message.tool_calls:
            name = call.function.name
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            start = now()
            progress.tool_started(name, arguments)
            result = run_tool(name, arguments)
            progress.tool_finished(result)
            log.tool(name, arguments, result, start)
            text = result["text"]
            if len(text) > MAX_TOOL_RESULT_CHARS:
                text = text[:MAX_TOOL_RESULT_CHARS] + "\n... (truncated)"
            history.append({"role": "tool", "tool_call_id": call.id, "content": text})
    else:
        progress.written.append("I stopped after %d rounds of tool calls." % MAX_TOOL_ROUNDS)
        entry["content"] = "\n\n".join(progress.written)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


def panel_config() -> Dict[str, Any]:
    """This page's entry in the panel engine's config (empty when run locally)."""
    overrides = st.session_state.get("comet_config_override") or {}
    return overrides.get(PAGE) or {}


def state_path() -> str:
    # The panel's chart id stays the same when the Comet page remounts the
    # panel; the page name and Streamlit session do not.
    panel_id = panel_config().get("COMET_PANEL_INSTANCE_ID") or "local"
    return os.path.join(STATE_DIR, re.sub(r"[^A-Za-z0-9_-]", "_", panel_id) + ".json")


def load_state() -> None:
    """Restore settings and the chat saved by an earlier session of this panel."""
    if state().get("state_loaded"):
        return
    state()["state_loaded"] = True
    try:
        with open(state_path()) as fp:
            saved = json.load(fp)
    except (OSError, ValueError):
        saved = {}
    settings = saved.get("settings") or {}
    for key, default in SAVED_SETTINGS.items():
        st.session_state.setdefault(wkey(key), settings.get(key, default))
    state()["saved_settings"] = dict(settings)
    state().setdefault("history", saved.get("history") or [])
    display = []
    for entry in saved.get("display") or []:
        figures = []
        for fig_json in entry.get("figures") or []:
            try:
                figures.append(plotly.io.from_json(fig_json))
            except Exception:
                pass
        display.append({**entry, "figures": figures})
    state().setdefault("display", display)
    state().setdefault("chat_id", saved.get("chat_id") or uuid.uuid4().hex)


def save_state() -> None:
    """Save settings and the chat for this panel (only the file's owner can read it)."""
    # Streamlit drops the state of widgets not shown this run (e.g. the Opik
    # fields while logging is off), so keep their last saved values.
    settings = dict(state().get("saved_settings") or {})
    settings.update({key: st.session_state[wkey(key)] for key in SAVED_SETTINGS
                     if wkey(key) in st.session_state})
    data = json.dumps({
        "settings": settings,
        "history": state().get("history", []),
        "display": [{**entry, "figures": [fig.to_json() for fig in entry.get("figures", [])]}
                    for entry in state().get("display", [])],
        "chat_id": state().get("chat_id"),
    }, default=str)
    if data == state().get("saved_json"):
        return
    try:
        os.makedirs(STATE_DIR, mode=0o700, exist_ok=True)
        path = state_path()
        tmp = path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fp:
            fp.write(data)
        os.replace(tmp, path)
        state()["saved_json"] = data
        state()["saved_settings"] = settings
    except OSError as exc:
        state()["save_error"] = str(exc)


def close_unfinished_turn() -> None:
    """A rerun stops a turn midway: a new question, or the Comet page
    reloading the panel. Keep the question, note that it went unanswered, and
    drop the partial tool calls, which the LLM would reject in the history."""
    history = state().get("history") or []
    if not history or history[-1]["role"] == "assistant" and not history[-1].get("tool_calls"):
        return
    while history and history[-1]["role"] != "user":
        history.pop()
    if not history:
        return
    note = "(Interrupted before answering.)"
    history.append({"role": "assistant", "content": note})
    state()["display"].append({"role": "assistant", "content": "*%s*" % note, "figures": []})
    save_state()


def new_chat() -> None:
    state()["history"] = []
    state()["display"] = []
    state()["chat_id"] = uuid.uuid4().hex
    save_state()


def llm_key_var(model: str) -> Optional[str]:
    """The environment variable holding the key for this model's provider, or
    None when the provider needs several (e.g. AWS credentials for Bedrock)."""
    try:
        provider = litellm.get_llm_provider(model)[1]
    except Exception:
        return None
    if provider in PROVIDER_KEY_VARS:
        return PROVIDER_KEY_VARS[provider]
    try:
        missing = litellm.validate_environment(model).get("missing_keys") or []
    except Exception:
        missing = []
    return missing[0] if len(missing) == 1 else None


def store_key(widget_key: str, var: str) -> None:
    """Put an entered key in the environment, where LiteLLM, Opik and other
    panels on this panel server find it; an emptied field removes it."""
    value = (st.session_state.get(widget_key) or "").strip()
    if value:
        os.environ[var] = value
    else:
        os.environ.pop(var, None)


def key_field(label: str, var: str, help: str) -> None:
    """A text field showing (as dots) the key in environment variable `var`.
    It is refilled from the environment on every run, so it shows a key
    entered in another panel and goes empty after Forget keys. The key is
    never saved with the chat."""
    widget_key = wkey("key:" + var)
    st.session_state[widget_key] = os.environ.get(var, "")
    st.text_input(label, key=widget_key, autocomplete="off", on_change=store_key,
                  args=(widget_key, var),
                  placeholder="Saved as %s for all your panels" % var, help=help)


def forget_keys(var: Optional[str]) -> None:
    for name in (var, "OPIK_API_KEY"):
        if name:
            os.environ.pop(name, None)


def mask_key_fields() -> None:
    """Show key fields as dots without making them password fields, which
    makes browsers offer saved passwords."""
    selectors = ", ".join('input[aria-label="%s"]' % label for label in KEY_FIELDS)
    st.markdown("<style>%s {-webkit-text-security: disc; text-security: disc;}</style>"
                % selectors, unsafe_allow_html=True)


def env_has_key(model: str) -> bool:
    """True when the environment holds the key LiteLLM needs for this model."""
    try:
        return bool(litellm.validate_environment(model).get("keys_in_environment"))
    except Exception:
        return True  # unknown provider: let the call itself report problems


def show_entry(entry: Dict[str, Any], index: int) -> None:
    with st.chat_message(entry["role"]):
        for n, fig in enumerate(entry.get("figures", [])):
            st.plotly_chart(fig, width="stretch", key=wkey("fig-%d-%d" % (index, n)))
        if entry.get("content"):
            st.markdown(entry["content"])


APP_NAME = "Experiment Management Agent"
BRAND_COLOR = "#5155f5"  # Comet's purple, as in the panel engine's theme


def show_header(context: Dict[str, Any]) -> None:
    """The app's name, then where the chat is looking, as a breadcrumb
    like Comet's own: workspace › project (› experiment)."""
    parts = [context["workspace"] or "no workspace", context["project"] or "no project"]
    if context["experiment"]:
        parts.append(context["experiment"]["name"] or context["experiment"]["key"])
    crumbs = '<span style="color:#8b8d98"> › </span>'.join(
        html.escape(str(part)) for part in parts)
    st.markdown(
        '<div style="line-height:1.3;margin-bottom:0.25rem">'
        '<div style="font-size:0.8rem;font-weight:600;letter-spacing:0.04em;'
        'text-transform:uppercase;color:%s">%s</div>'
        '<div style="font-size:1.35rem;font-weight:600;color:#191a1c">%s</div>'
        '</div>' % (BRAND_COLOR, html.escape(APP_NAME), crumbs),
        unsafe_allow_html=True)


def chat_height() -> int:
    """Height of the scrolling chat area: the panel's height less room for
    the header, the New chat button and the chat box."""
    try:
        panel_height = int(panel_config().get("COMET_PANEL_HEIGHT") or 0)
    except (TypeError, ValueError):
        panel_height = 0
    return max(250, panel_height - 240) if panel_height else 450


def main() -> None:
    load_state()
    close_unfinished_turn()
    state().setdefault("pending_figures", [])
    mask_key_fields()

    try:
        api = get_api()
        context = get_comet_context(api)
    except Exception as exc:
        st.error("Could not connect to Comet: %s" % exc)
        st.stop()

    # Streamlit collapses the sidebar in narrow pages such as panels; open it
    # while the chosen model has no key, since the key is entered there.
    model = st.session_state.get(wkey("llm_model"), DEFAULT_MODEL)
    st.set_page_config(initial_sidebar_state="auto" if env_has_key(model) else "expanded")
    with st.sidebar:
        st.subheader("Settings")
        model = st.text_input("Model (LiteLLM name)", key=wkey("llm_model"))
        key_var = llm_key_var(model)
        if key_var:
            key_field(
                "LLM API key", key_var,
                help="Stored in the %s environment variable of your own panel server, "
                "where every panel you open can use it, until the server stops or you "
                "click Forget keys." % key_var)
        elif not env_has_key(model):
            st.caption("This model's provider needs several credentials (%s); set them "
                       "as environment variables." % ", ".join(
                           litellm.validate_environment(model).get("missing_keys") or []))
        if not in_comet_panel():
            context["workspace"] = st.text_input("Workspace", value=context["workspace"] or "")
            context["project"] = st.text_input("Project", value=context["project"] or "")
        opik_key: Optional[str] = None
        opik_project: Optional[str] = None
        log_to_opik = opik is not None and st.checkbox(
            "Log to Opik", key=wkey("log_to_opik"),
            help="Log each question, answer, LLM call and tool call to Opik.")
        if log_to_opik:
            key_field(
                "Opik API key", "OPIK_API_KEY",
                help="A Comet API key, stored in the OPIK_API_KEY environment variable of "
                "your own panel server. Outside a panel, your Comet API key is used if this "
                "is empty. A panel's own key can't be used for Opik.")
            opik_project = st.text_input("Opik project", key=wkey("opik_project"))
            opik_key = default_opik_key()
            if not opik_key:
                st.caption("Enter an Opik API key to log this chat.")
            elif state().get("opik_error"):
                st.caption("Opik logging failed: %s" % state()["opik_error"])
        st.button("Forget keys", on_click=forget_keys, args=(key_var,),
                  help="Remove the LLM and Opik keys from this panel server's environment.")
        if state().get("save_error"):
            st.caption("Could not save settings: %s" % state()["save_error"])
    save_state()

    show_header(context)
    st.button("New chat", on_click=new_chat)

    has_key = env_has_key(model)
    # The chat scrolls inside this area and follows new text to the bottom.
    chat = st.container(height=chat_height(), autoscroll=True, border=False)
    with chat:
        tip = show_chat(context, has_key)

    if not has_key:
        st.caption("Enter an API key for %s in Settings, in the sidebar, to start "
                   "chatting." % model)
        return
    prompt = st.chat_input("Ask about this experiment" if context["experiment"]
                           else "Ask about your experiments")
    if not prompt:
        return
    tip.empty()
    with chat:
        answer(prompt, model, context, log_to_opik, opik_key, opik_project)


def show_chat(context: Dict[str, Any], has_key: bool) -> Any:
    """Show the chat so far; return the slot holding the tip shown before the
    first question. The slot is always there, even empty, so that elements
    keep their positions between runs: otherwise Streamlit briefly shows a
    faded copy of an old message while an answer is worked out."""
    tip = st.empty()
    if not state()["display"] and has_key:
        if context["experiment"]:
            tip.info("Ask about this experiment, for example: *How did training go?* "
                    "or *Plot its loss.*")
        else:
            tip.info("Ask about your experiments, for example: *Which run has the best "
                    "validation accuracy?* or *Plot the loss for these experiments.*")

    for index, entry in enumerate(state()["display"]):
        show_entry(entry, index)
    return tip


def answer(prompt: str, model: str, context: Dict[str, Any],
           log_to_opik: bool, opik_key: Optional[str], opik_project: Optional[str]) -> None:
    user_entry = {"role": "user", "content": prompt}
    state()["display"].append(user_entry)
    state()["history"].append({"role": "user", "content": prompt})
    show_entry(user_entry, len(state()["display"]) - 1)

    client = None
    if log_to_opik:
        client = get_opik_client(opik_key or "",
                                 os.environ.get("OPIK_WORKSPACE") or context["workspace"] or "",
                                 opik_project or DEFAULT_OPIK_PROJECT)
    log = TurnLog(client, state()["chat_id"], prompt, {
        "model": model, "comet_workspace": context["workspace"],
        "comet_project": context["project"], "experiments_in_panel": len(context["keys"] or []),
        "experiment": context["experiment"], "in_panel": in_comet_panel()})
    try:
        entry = respond(model, log, len(state()["display"]))
    except Exception as exc:
        # Drop the unanswered turn so the history stays valid for the LLM.
        history = state()["history"]
        while history and history[-1]["role"] != "user":
            history.pop()
        history.pop()
        state()["display"].pop()
        save_state()
        st.error("LLM call failed: %s" % exc)
        return
    state()["display"].append(entry)
    save_state()


main()
