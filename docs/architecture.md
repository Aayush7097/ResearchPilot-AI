# ResearchPilot AI architecture

The graph handles planning and tool execution. After the graph reaches a
terminal state, the CLI passes its recorded results to the report generator.
The report generator uses structured Groq analysis when successful evidence is
available, validates the result against observed tasks and sources, then saves
Markdown and JSON files.

## Workflow diagram

```mermaid
flowchart LR
    User[User goal] --> CLI[PowerShell CLI]

    subgraph Graph[LangGraph workflow]
        Planner[Groq structured planner] -->|Validated task plan| Executor[Task executor]
        State[(Shared typed agent state)]
        Executor -->|Task result and attempt| State
        State -->|Plan, dependencies, prior results| Executor
        Executor --> Search[Web search]
        Executor --> Reader[Web reader]
        Executor --> Calculator[Safe calculator]
        Search -->|Tavily results| Executor
        Reader -->|Extracted page| Executor
        Calculator -->|Numeric result| Executor
        State --> Evaluator[Task evaluator]
        Evaluator -->|Transient error: bounded retry| Executor
        Evaluator -->|Task complete, failed, blocked, or limit reached| State
    end

    CLI --> Planner
    State -->|Terminal execution state| CLI
    CLI --> Report[Structured report generator]
    Report -->|Evidence analysis| Groq[Groq report analysis]
    Groq -->|Validated findings and observations| Report
    Report --> Markdown[Markdown report]
    Report --> JSON[JSON report]
    Markdown --> Files[outputs/reports/]
    JSON --> Files
```

The tools are selected from each task's required_tool value. The web reader
uses URLs returned by successful dependencies; the calculator accepts an
explicit arithmetic expression. The evaluator validates tool-specific output,
records recovery decisions, and routes retries only for recognized transient
failures. Failed dependencies block dependent tasks, and a configured attempt
limit prevents unbounded execution.

The shared state records the original goal, validated plan, current task,
completed and failed tasks, tool results, timestamped execution history,
retry counts, and terminal status. Reports use only successful task evidence
for findings. If report analysis is unavailable or cites an unobserved source,
the generator falls back to direct tool results and records the limitation.

## Exported diagram

[Open the SVG architecture diagram](architecture.svg).
