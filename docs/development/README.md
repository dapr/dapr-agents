<!--
Copyright 2026 The Dapr Authors
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Development Guide

## Dependencies

This project uses modern Python packaging with `pyproject.toml`. Dependencies are managed as follows:

- Main dependencies are in `[project.dependencies]`
- Test dependencies are in `[project.optional-dependencies.test]`
- Development dependencies are in `[project.optional-dependencies.dev]`

### Working within a virtual environment
Create your python virtual environment:
```bash
uv venv
source .venv/bin/activate
uv sync --active
```

### Generating Requirements Files

If you need to generate requirements files (e.g., for deployment or specific environments):

#### Option 2 - Using uv:
```bash
# Install everything from lock file
uv sync --no-dev # Since dev are added by default

# Generate lock file with all dependencies
uv lock
```

### Installing Dependencies

#### Option 2 - Using uv:
```bash
# Install main package with test dependencies
uv sync --group test

# Install main package with all optional dependencies
uv sync --group vectorstore

# Install in editable mode
uv sync --editable
```

## Local Development

Sometimes you need to work with local changes from other Dapr repositories.

### Using Local Python Dapr Package Changes
If you need to work with local changes to the [python-sdk](https://github.com/dapr/python-sdk),
follow the same steps above and then install your local version.
Since 1.19 the workflow and FastAPI extensions ship inside the core `dapr` package as extras,
and the durabletask client is vendored under `dapr/ext/workflow/_durabletask`, so one editable install covers all of them.
Adjust the path as needed for your setup.

```bash
uv pip install -e "../python-sdk[fastapi,workflow]"
```

You can also update `pyproject.toml` file to point to your local repo instead. For example, instead of:
```
"dapr[fastapi,workflow]>=1.19.1,<1.20.0",
```
You can use:
```
"dapr[fastapi,workflow] @ file:///path/to/python-sdk",
```

### Using Local Dapr Runtime Changes
If you need to make changes relating to Dapr runtime during local development,
for example, those from [dapr](https://github.com/dapr/dapr) or [components-contrib](https://github.com/dapr/components-contrib),
then follow these steps.

Working with local components-contrib changes:
1. Make your changes in components-contrib.
2. In `dapr/dapr`, update the root `go.mod` file to point to your local `components-contrib` repository. The override block is near the bottom to uncomment and adjust the path as needed.

#### Using the Dapr CLI with local dapr/dapr changes:
```bash
cd /cmd/daprd
go build -tags=allcomponents -v
cp daprd  ~/.dapr/bin/daprd
```

Once copied, the binary at `~/.dapr/bin/daprd` becomes the version used by `dapr run`.
Adjust this path as needed for your local setup.
Running `dapr version` should show the runtime as `edge`, which confirms your local build is being used.


## Command Mapping

| pip/pip-tools command | uv equivalent |
|----------------------|---------------|
| `pip-compile pyproject.toml` | `uv lock` |
| `pip-compile --all-extras` | `uv lock` (automatic) |
| `pip install -r requirements.txt` | `uv sync` |
| `pip install -e .` | `uv sync --editable` |
| `pip install -e ".[dev]"` | `uv sync --extra=dev` |
| `pip install -e ".[test,dev]"` | `uv sync --all-extras` |

## Testing

The project uses pytest for testing. To run tests:

```bash
# Run all tests
uv run pytest

# Run specific test file
uv run pytest tests/test_random_orchestrator.py

# Run tests with coverage
uv run pytest --cov=dapr_agents
```

### Built Wheel Verification

The `package` job in [the build workflow](../../.github/workflows/build.yaml) checks that built distributions install and import without relying on the development environment.

It first installs the local core wheel without optional extras and verifies its public imports. It then installs both explicit local wheel paths to check core together with the repository's separately packaged extension, currently `dapr-agents-ext-drasi`.

Both stages resolve dependencies from wheel metadata, run `uv pip check`, compare installed versions with the built wheels, and verify import locations. The checks use the job's Python 3.11 interpreter in a fresh environment outside the checkout, with Python isolated mode preventing `PYTHONPATH` and current-directory fallback.

The environment is reused between stages and removed on success or failure. The workflow records total verification time, including dependency installation.

Builds use the actual `setuptools_scm` version. Fork runs fetch upstream release tags into the job's checkout so version discovery has the necessary history; no tags are pushed to the fork and no package version is overridden.

### Integration Tests

> Note: we do not use `pytest-docker-compose` intentionally here because it is not compatible with Python2,
and requires an old version of pyyaml < version6, but the rest of our project requires >6 for this pkg.

Requires Dapr CLI to be installed.

```
# Install test dependencies
uv sync --group test

# Set API key (required)
export OPENAI_API_KEY=your_key_here

# Run all integration tests
uv run pytest tests/integration/quickstarts/ -v -m integration

# Run specific test file
uv run pytest tests/integration/quickstarts/test_01_dapr_agents_fundamentals.py -v

# Run specific test func
uv run pytest -m integration -v tests/integration/quickstarts/test_01_dapr_agents_fundamentals.py::TestHelloWorldQuickstart::test_01_llm_client

# Run with coverage
uv run pytest tests/integration/quickstarts/ -v -m integration --cov=dapr_agents
```

> Note: Parallel execution can be enabled with pytest-xdist using -n auto or -n <num>. Example: `pytest -n auto -m integration`.

To use an existing venv to speed up local development time, then you can update the quickstarts to set `create_venv` to `True` as a parameter in `run_quickstart_script`. Alternatively, you can set the env var setting: `USE_EXISTING_VENV=true`.

### Integration Tests with Ollama (No API Key Needed)

You can run integration tests locally using [Ollama](https://ollama.com/) instead of OpenAI. This is free, runs entirely on your machine, and is the same setup used in CI on every pull request.

#### Prerequisites

1. **Install Ollama**:
   ```bash
   # macOS
   brew install ollama

   # Linux
   curl -fsSL https://ollama.com/install.sh | sh
   ```

2. **Start Ollama and pull the model**:
   ```bash
   ollama serve    # Start the server (skip if already running)
   ollama pull qwen3:0.6b   # ~523MB download, cached after first pull
   ```

3. **Ensure Dapr is initialized**:
   ```bash
   dapr init
   ```

#### Running the Tests

```bash
# Install test dependencies
uv sync --group test

# Run all Ollama-compatible E2E tests
OLLAMA_ENDPOINT=http://localhost:11434/v1 \
OLLAMA_MODEL=qwen3:0.6b \
OPENAI_API_KEY=ollama \
uv run pytest -m "integration and ollama" -v --timeout=300 \
  tests/integration/quickstarts/

# Run a single test (e.g., the simplest LLM client test)
OLLAMA_ENDPOINT=http://localhost:11434/v1 \
OLLAMA_MODEL=qwen3:0.6b \
OPENAI_API_KEY=ollama \
uv run pytest -m "integration and ollama" -v -k test_01_llm_client --timeout=300 \
  tests/integration/quickstarts/
```

#### How It Works

When `OLLAMA_ENDPOINT` is set, the test framework:

1. Returns a dummy `"ollama"` API key instead of requiring `OPENAI_API_KEY`
2. Swaps the Dapr `llm-provider.yaml` component to use `conversation.openai` pointing at the Ollama endpoint
3. Resolves `{{OLLAMA_MODEL}}` and `{{OLLAMA_ENDPOINT}}` in the component YAML via the existing env-template resolver

Tests marked with `@pytest.mark.ollama` are the subset validated to work with small local models. These include basic LLM calls, agent tool calling, memory, durable agents, workflows, and hot-reload config change tests.

#### Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OLLAMA_ENDPOINT` | Yes | — | Ollama OpenAI-compatible endpoint (e.g., `http://localhost:11434/v1`) |
| `OLLAMA_MODEL` | No | `qwen3:0.6b` | Ollama model to use |
| `OPENAI_API_KEY` | Yes | — | Set to `ollama` (dummy value, required by test fixtures) |

#### Using a Different Model

Any Ollama model with tool-calling support works. Larger models give more reliable results:

```bash
# Use a larger model for more reliable tool calling
ollama pull qwen2.5:3b
OLLAMA_ENDPOINT=http://localhost:11434/v1 \
OLLAMA_MODEL=qwen2.5:3b \
OPENAI_API_KEY=ollama \
uv run pytest -m "integration and ollama" -v --timeout=300 \
  tests/integration/quickstarts/
```

#### CI Workflow

The `E2E Tests (Ollama)` GitHub Actions workflow (`.github/workflows/ci-e2e-ollama.yaml`) runs these same tests automatically on every pull request using `qwen3:0.6b` with `--reruns 2` for flaky-tolerance.

## Code Quality

The project uses several tools to maintain code quality:

```bash
# Run linting
uv run flake8 dapr_agents tests ext --ignore=E501,F401,W503,E203,E704

# Run code formatting
uv run ruff format

# Run type checking
uv run mypy --config-file mypy.ini

## Run all combined
uv run ruff format && uv run flake8 dapr_agents tests ext --ignore=E501,F401,W503,E203,E704 && uv run mypy --config-file mypy.ini && uv run pytest tests -m "not integration" && DAPR_AGENTS_REQUIRE_DRASI=1 uv run pytest ext -m "not integration"
```

## Git Hooks

This project uses the pre-commit framework to run fast quality checks before committing and unit tests before pushing code to GitHub.

### Installation

1. Install pre-commit framework (if not already installed):
   ```bash
   uv pip install pre-commit
   # or
   pip install pre-commit
   ```

2. Install the git hooks:
   ```bash
   pre-commit install --hook-type pre-commit --hook-type pre-push
   ```

3. (Optional) Run both stages manually on all files to verify setup:
   ```bash
   pre-commit run --all-files --hook-stage pre-commit
   pre-commit run --all-files --hook-stage pre-push
   ```

### What Gets Checked

When you run `git commit`, the following checks run automatically:

1. **File hygiene** - Trailing whitespace, end-of-file fixes
2. **YAML validation** - Check component config files
3. **Code formatting** - Ruff auto-formats code
4. **Linting** - Flake8 checks for code issues
5. **Type checking** - MyPy validates types

When you run `git push`, the following checks run automatically:

1. **Formatting verification** - Ruff checks formatting without changing files
2. **Core unit tests** - Pytest runs tests in `tests/`, excluding integration tests
3. **Drasi extension tests** - Pytest runs tests in `ext/` in a separate session, excluding integration tests

These checks mirror the CI/CD pipeline, catching issues before they reach GitHub.

### Running Hooks Manually

```bash
# Run all pre-commit hooks without committing
pre-commit run --all-files --hook-stage pre-commit

# Run all pre-push hooks without pushing
pre-commit run --all-files --hook-stage pre-push
# Or use the Makefile shortcut
make hooks-run

# Run pre-push hooks PLUS integration tests (slower)
make hooks-run-all

# Run individual checks (same commands as before)
uv run ruff format
uv run flake8 dapr_agents tests ext --ignore=E501,F401,W503,E203,E704
uv run mypy --config-file mypy.ini
uv run pytest tests -m "not integration"
DAPR_AGENTS_REQUIRE_DRASI=1 uv run pytest ext -m "not integration"
```

### Skipping Hooks (Emergency Only)

If you absolutely must push without running hooks:

```bash
git push --no-verify
```

**Note:** Use sparingly - CI will still catch issues, but this defeats the purpose of local validation.

### Troubleshooting

**"Hook failed to run"**
- Ensure dependencies are installed: `uv sync --group dev --group test`

**"Tests are failing"**
- Run tests locally to see details: `uv run pytest tests -m "not integration" -v`
- Fix failing tests before pushing

**"First run is slow"**
- First-time execution downloads and prepares pre-commit hook environments
- Subsequent runs reuse cached hook environments, but still run the configured checks

**Performance**
- Runtime depends on the environment and test suite; pre-push hooks run both unit-test suites
- `make hooks-run-all` also runs integration tests and requires their prerequisites
- Python formatting, linting, type checking, and tests run across their configured paths rather than only staged files

## Development Workflow

### Option 1 - Using pip:
1. Install development dependencies:
   ```bash
   uv sync --group test --extra drasi
   ```

2. Run tests before making changes:
   ```bash
   uv run pytest tests -m "not integration"
   ```

3. Make your changes

4. Run code quality checks:
   ```bash
   uv run flake8 dapr_agents tests ext --ignore=E501,F401,W503,E203,E704
   uv run ruff format
   uv run mypy --config-file mypy.ini
   ```

5. Run tests again:
   ```bash
   uv run pytest tests -m "not integration"
   DAPR_AGENTS_REQUIRE_DRASI=1 uv run pytest ext -m "not integration"
   ```

6. Submit your changes

## To run pre-commit hooks
```bash
pre-commit run --all-files
```

## To run the Metadata Schema Generator
TODO(@casperGN): to pls add in when we should run this, when it gets ran in CI, how to avoid local versions from getting committed, etc.
```
uv run python scripts/generate_metadata_schema.py --version X.X.X
```

## Design/Behavioral Decisions

### DurableAgent Durability
   Scenarios:
   1. every time we run the same app instance any inflight workflow will be resumed.
   1.1 caveat here is wf will continue but you will not get the result.
   2. every time i have a .run() or invoke new workflow via curl or pubsub then a new workflow instance id will be created. If there is an inflight workflow already then it will be resumed, and the new one will be created.
   3. Trace ID = workflow ID and make the tracing pick up from where it left off.

### Internal class structuring/setup
When to use Pydantic vs dataclasses:
- Use Pydantic for:
  - Data crossing trust boundaries or is persisted: API payloads, pub/sub messages, workflow and activity payloads, persisted state (workflow state, timeline messages, trigger/broadcast schemas, tool records, etc.).
  - Schemas requiring coercion, validation, or versioned migrations.
- Use dataclasses for:
  - Agent construction knobs you pass in code (ie agent config classes).
  - Dependency injection of services/stores/policies and behavior hooks.

Mental model:
- Think “config vs data”:
  - Config you wire at construction time → dataclasses.
  - Data the system processes/persists at runtime → Pydantic.

### Changing workflow code
A workflow is replayed from its history every time it makes progress, and an instance can live
across upgrades (an approval can wait for days). If a change makes the code schedule different
activities, timers or child workflows, or schedule them in a different order, runs that started
on the old code fail to replay after the upgrade.

The agents' workflows (`agent_workflow`, `orchestration_workflow`, `on_broadcast`) are
registered as named versions in `DurableAgent.register_workflows`. Each instance replays on the
version it started on; new instances run the latest. Instances started before versioning was
introduced carry no version and run the latest one. Versions and patches need Dapr runtime 1.17
or later, and `DurableAgent` refuses to start on an older one.

- **Small change: a patch.** Branch on a unique id. New instances take the new path, replaying
  instances that never saw the patch take the old one. `agent_workflow` and
  `orchestration_workflow` start with one:

  ```python
  if not ctx.is_patched("history-conversation"):
      return (yield from self._agent_workflow_legacy(ctx, message))
  ...  # the new body
  ```

  Never reuse, rename or reorder a patch id. The `is_patched` line is permanent: once a run has
  recorded the patch, deleting the check makes Dapr stall that run.
- **Larger change: a new version.** Add the new body as its own method, without the
  original's decorators. The runner and the pub/sub routes start the workflow by name, so new
  runs get the latest version; a second `@workflow_entry` breaks the runner's entry lookup, and
  a second `@message_router` adds a duplicate subscription. Append it to the versions in
  `register_workflows`, for example
  `(("v1", self.agent_workflow), ("v2", self.agent_workflow_v2))`. Keep v1, and the activity
  behaviour it relies on, until its instances are gone. Instances started before versioning was
  introduced carry no version, so they would replay on v2: use a patch until they have finished.
- **Activities are not versioned.** Replay checks an activity's name and position, not its
  input, and an activity scheduled by old code that runs after an upgrade receives the old
  input. Change inputs additively (new optional fields), and keep a removed activity registered
  while old instances may still schedule it.
- **Keep activity inputs under 2 MB.** Dapr's Scheduler refuses an activity whose input is over
  2,097,152 bytes, and the run then waits for ever instead of failing, whatever the sidecar's
  `--max-body-size`. `tool/results.py` keeps the tool results of a turn below that.
- **Removing old code.** Delete the old branch of a patch once `dapr workflow list` shows no
  instance started before the patch, and keep the `is_patched` line. Remove a version once no
  instance runs on it. During a rolling upgrade, a new instance can stall on a replica that still
  runs the old code; it continues once the rollout finishes.

**The `history-conversation` patch.** Fresh runs rebuild their conversation from their own
workflow history; runs that started before the patch keep the state-store record. Their code is
the `_*_legacy` methods in `durable.py` and `durable_executor.py`, the `record_initial_entry` and
`save_tool_results` activities, `LegacyExecutorRunRecorder` and the state layer
(`AgentWorkflowEntry`, `StateModelBundle`, the `get_state`/`save_state` family). An activity
used by both paths routes an old-shaped input to its `_legacy` body on a key only the new input
carries (`history_len` or `stream_context`). A rebuilt conversation arrives as one gRPC
message, so raise the workflow gRPC receive limit (`WorkflowGrpcOptions`) when a run's history
can exceed the 4 MB default. Once no run started before the patch remains,
delete all of that and the old-path tests (each `*_history.py` test module then replaces the
module it mirrors), and keep the two `is_patched` lines and every activity name.

See [Workflow versioning](https://docs.dapr.io/developing-applications/building-blocks/workflow/workflow-versioning/)
in the Dapr docs.


### Using the env-template resolver

For Dapr component files that reference environment variables (e.g., `{{OPENAI_API_KEY}}` or `${{OPENAI_API_KEY}}`), use the helper to render a temporary resources folder and pass it to Dapr:
```bash
dapr run --resources-path $(quickstarts/resolve_env_templates.py quickstarts/01-dapr-agents-fundamentals/components) -- python 03_durable_agent.py
```

The helper scans only `.yaml`/`.yml` files (non-recursive), replaces placeholders with matching env var values, writes processed files to a temp directory, and prints that directory path.
