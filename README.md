# ResearchPilot AI

ResearchPilot AI is a command-line research assistant built for the Xiarch
Bharat AI Agentic Engineer Intern assessment. Given a natural-language goal, it
asks a Groq model to create a validated task plan, runs the selected research
tools through LangGraph, evaluates task outcomes, recovers from transient
failures, and produces a source-linked Markdown and JSON report.

## Problem statement

Research often involves several dependent steps: finding current sources,
reading pages, performing calculations, and keeping track of incomplete work.
ResearchPilot models these actions as an ordered plan, executes registered
tools with bounded retries, and reports which evidence was gathered and which
tasks failed.

## Features

- Groq structured planning with task IDs, supported tool names, and dependency
  validation.
- LangGraph orchestration with shared typed state.
- Tavily web search, safe webpage extraction, and AST-based arithmetic.
- Dependency checks, task evaluation, bounded retry and step limits.
- Timestamped execution logs with credential redaction.
- Validated reports with source URLs, fact/interpretation labels, task outcomes,
  retry history, limitations, and final status.
- Markdown and JSON reports saved under outputs/reports/.

## Technology stack

- Python 3.12
- Groq through LangChain Groq for planning and report analysis
- LangGraph for workflow orchestration
- Pydantic for validated plans, tool results, and reports
- Tavily for web search
- Requests and BeautifulSoup for reading pages
- Pytest for offline unit and workflow tests

## Architecture

The CLI passes the user's goal to the Groq planner. The planner returns an
ordered plan; LangGraph routes each task to the tool named in that task.
Shared state tracks dependencies, results, attempt history, retries, and run
status. The evaluator accepts only valid, useful tool outputs, retries
recognized transient failures within the configured limit, and leaves failed
tasks marked as failed. At the end, the report generator analyzes successful
tool evidence, validates citations and execution status, then renders and saves
Markdown and JSON.

See the [architecture diagram](docs/architecture.md) and the
[design decisions](docs/design_decisions.md).

## Installation

Run these commands in Windows PowerShell from the project directory:

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    Copy-Item .env.example .env

The commands use the virtual environment's Python directly, so activation is
not required.

## Environment configuration

Open .env and set the service keys:

    GROQ_API_KEY=your_groq_key
    GROQ_MODEL=openai/gpt-oss-120b
    TAVILY_API_KEY=your_tavily_key
    MAX_TOOL_RETRIES=2
    DATABASE_PATH=researchpilot.db

GROQ_API_KEY and TAVILY_API_KEY are required by the CLI configuration. The
DATABASE_PATH setting is reserved for future persistence; SQLite persistence
is not implemented. The .env file is excluded by .gitignore. Never place real
keys in source files, transcripts, or assessment screenshots.

## Run the application

Set the source directory on Python's import path, then pass a goal:

    $env:PYTHONPATH = (Join-Path (Get-Location) "src")
    .\.venv\Scripts\python.exe .\app.py "Research recent evidence about urban heat and summarize the main findings"

If the goal argument is omitted, the CLI prompts for it. Set a different
maximum number of tool attempts with --max-steps; the supported range is 1 to 100
and the default is 30.

Example goals:

- Research current evidence about urban heat and summarize the key sources.
- Find sources on a topic, read the sources, and compare their reported
  findings.
- Calculate 19 * 3.

Generated reports are saved with unique names in outputs/reports/. The CLI
prints the Markdown report and structured JSON after execution. Exit status is
0 for completed runs and 1 when the run is partial, failed, or cannot produce a
report.

## How planning and execution work

The planner generates between 1 and 12 ordered tasks. Each task names one
registered tool and may depend only on earlier tasks. The plan is validated
before any tools run. The graph then:

1. Prints the generated plan.
2. Selects each task's tool using its required_tool field.
3. Builds bounded tool inputs from the task, goal, and successful dependency
   results.
4. Evaluates each result and records the attempt.
5. Retries recognized transient failures up to MAX_TOOL_RETRIES, skips tasks
   whose dependencies failed, and stops at the execution-step limit.
6. Generates the final structured report.

## Available tools

- Web search uses Tavily and returns normalized titles, URLs, snippets, and
  relevance scores.
- Web reader fetches a dependency-produced HTTP(S) URL, validates redirects,
  extracts readable page text, and applies a content limit.
- Calculator evaluates explicit arithmetic expressions using a restricted AST
  allowlist. It does not execute Python code.

## Failure recovery

Each attempt is recorded with a UTC timestamp, task ID, selected tool, attempt
number, status, error, and recovery decision. Timeouts and selected network or
provider failures may be retried; permanent errors and invalid results fail the
task. Dependents of failed tasks are not run. Reports distinguish completed,
partial, and failed runs and never count failed tasks as successful.

## Reports

The report generator analyzes actual successful tool output with structured
LLM analysis. Findings distinguish sourced facts, agent interpretations, and
direct tool results. Citations must refer to URLs and completed tasks present
in execution state. If analysis is unavailable or citations cannot be
validated, the report falls back to direct tool results and records that
limitation. Partial reports retain completed-task findings and identify
missing work.

## Testing

The test suite uses deterministic mocked LLM responses and tools; it does not
require live API keys:

    $env:PYTHONPATH = (Join-Path (Get-Location) "src")
    .\.venv\Scripts\python.exe -m pytest -q

## Limitations

- Live Groq and Tavily behavior depends on valid credentials, service
  availability, and network access; the automated suite uses mocks.
- Calculator expressions must be explicit in the goal or planned task. The
  agent does not infer a formula from unstructured webpage text.
- Web reader handles one URL per task; the plan must contain suitable reader
  tasks for additional pages.
- LLM-generated claims can still be mistaken even when citations point to
  observed sources. The report preserves attribution and provenance but does
  not independently fact-check the source.
- SQLite persistence, human approval, a frontend, and live API end-to-end
  verification are not implemented.
