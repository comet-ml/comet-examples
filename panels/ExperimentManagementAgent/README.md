### Experiment Management Agent (Ema)

The `ExperimentManagementAgent` panel, Ema for short, is a chat agent for
your experiments. Ask it questions in plain language, such as *Which runs
have the lowest loss?*, *What learning rate did the best run use?* or *Plot
the loss for these experiments*, and it answers from your Comet data, with
tables, charts and links to the experiments. It uses the
[comet-mcp](https://github.com/comet-ml/comet-mcp) tools and any LLM provider
supported by [LiteLLM](https://docs.litellm.ai/docs/providers): enter the
model name and your API key in the panel's sidebar.

<table>
<tr>
<td>
<img src="https://raw.githubusercontent.com/comet-ml/comet-examples/refs/heads/master/panels/ExperimentManagementAgent/experiment-management-agent.png"
     style="max-width: 300px; max-height: 300px;">
</img>
</td>
</tr>
</table>

#### What it does

- **Tools:** every comet-mcp tool, called in the panel itself (no MCP
  server), so they use the panel's own Comet credentials. That includes
  `rank_experiments`, which ranks a whole project's experiments by a metric in
  one call. The panel adds `plot_metrics`, which draws curves in the chat,
  `read_comet_guide`, which reads Comet's agent guides, and
  `create_project_view`, which builds a dashboard view (needs comet_ml 3.59.0
  or later).
- **Context:** the agent knows the panel's workspace, project and the
  experiments it shows. On a project page, "these experiments" means the
  experiments the panel shows. On an experiment page, the panel gets just that
  experiment, so "this run" means that experiment.
- **Changes:** the agent can create views and create or update JavaScript
  panels. It describes each change and waits for your yes before making it.
- **Progress:** while it works, a status line names the current step (expand
  it for the finished steps and their times), and the answer streams in as
  the model writes it.
- **Opik logging:** each question can become an [Opik](https://www.comet.com/docs/opik/)
  trace, with the LLM calls (model, token usage) and tool calls as spans. A
  chat is one Opik thread, and "New chat" starts a new one.

#### Python Panel

To include this panel from the github repo, use this code in a Custom Python Panel:

```
%include https://raw.githubusercontent.com/comet-ml/comet-examples/refs/heads/master/panels/ExperimentManagementAgent/ExperimentManagementAgent.py
```

Or, you can simply [copy the code](https://raw.githubusercontent.com/comet-ml/comet-examples/refs/heads/master/panels/ExperimentManagementAgent/ExperimentManagementAgent.py) into a custom Python Panel.

The code's first line, `%pip install comet-mcp>=1.6.0,<2`, installs comet-mcp
on your panel server, so the panel's first load takes about a minute. LiteLLM
and Opik are already there. The panel server keeps a copy of included code;
use `%include -f URL` once to fetch a newer version.

Then open the sidebar, choose a model (for example
`anthropic/claude-sonnet-5-5`, `openai/gpt-5` or `gemini/gemini-2.5-pro`) and
enter that provider's API key.

#### Comet guides

What the agent does is guided by Comet's agent skills in
[comet-python-sdk](https://github.com/comet-ml/comet-python-sdk); the code it
runs is always `comet_ml` from PyPI.

- The `comet-query` skill (how to answer questions from Comet data) is part of
  the system prompt.
- The `read_comet_guide` tool reads the other skills (`comet-views`,
  `comet-experiments`, `comet-registry`, `comet-ml`) and the files they link,
  when a question needs them.
- Skills come from GitHub at the tag matching the installed comet_ml, else
  `main`, and are cached on the panel server. If they can't be fetched, the
  prompt uses a short set of built-in rules and retries after 10 minutes.
- `COMET_AGENT_SKILLS_DIR=/path/to/comet-python-sdk/skills` reads them from a
  local checkout instead.

#### Keys and saved state

- **API keys** go into environment variables on your panel server: the
  provider's usual variable (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, ...) and
  `OPIK_API_KEY`. Each Comet user has their own panel server, so a key you
  enter is yours alone. Any of your panels can use it, and you enter it once
  until the server restarts. The field keeps showing the key as dots, in
  every panel that uses it. Empty the field, or click "Forget keys", to
  remove it.
- **The chat and the other settings** are saved to disk on your panel server,
  one file per panel, so Comet's page refresh or reopening the view keeps
  them. Keys are never in that file. "New chat" clears the chat.
- The key fields are plain text boxes shown as dots, so the browser doesn't
  offer to save them as passwords.

Python panels written by other people that you open run on your panel
server too, so they could read these variables. Open only panels you trust,
or use "Forget keys" first.

#### Opik logging

"Log to Opik" in the sidebar is on by default. Traces go to the Opik project
`experiment-management-agent` (`OPIK_PROJECT_NAME` or the sidebar field
changes it), in the Comet workspace (or `OPIK_WORKSPACE`), on the same server
as Comet (or `OPIK_URL_OVERRIDE`).

The Opik key is `OPIK_API_KEY` (which the "Opik API key" field sets), else,
when running locally, your Comet API key. Inside a panel, Comet's key is a
short-lived project token, which Opik doesn't accept, so a panel user has to
enter a Comet API key to turn logging on. Until then, the sidebar says so and
nothing is logged. If logging fails, the sidebar shows the error and the chat
carries on.

#### Run locally

The `%pip` line is only for the panel engine, so remove it first:

```bash
pip install "comet-mcp>=1.6.0,<2" litellm streamlit plotly
sed '/^%/d' ExperimentManagementAgent.py > emi.py
export ANTHROPIC_API_KEY=...        # or enter a key in the sidebar
streamlit run emi.py
```

Comet credentials come from `COMET_API_KEY` or `comet login`. Set
`COMET_WORKSPACE` / `COMET_PROJECT_NAME`, or type them in the sidebar.
`COMET_AGENT_MODEL` sets the default model (default
`anthropic/claude-sonnet-5-5`). Saved chats go in
`~/.cache/experiment-management-agent` (`COMET_AGENT_STATE_DIR` changes it).

#### Tests

The tests run the app with Streamlit's `AppTest`, offline: a fake Comet API
stands in for `comet_ml.API`, and a scripted LLM streams answers and tool
calls the way LiteLLM does. The comet-mcp tools are the real ones.

```bash
pip install "comet-mcp>=1.6.0,<2" litellm streamlit plotly pytest
pytest test_ExperimentManagementAgent.py
```

#### Notes

- The panel engine imports `comet_ml` before `%pip install` runs, so the
  panel uses the engine image's comet_ml. View creation turns on by itself
  once that is comet_ml 3.59.0 or later.
- comet-mcp's OpenTelemetry export is off by default here. Otherwise it
  writes `traces.jsonl` to the working directory. Set `OTEL_ENABLED=true` to
  turn it back on.
