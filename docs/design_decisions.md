# Design decisions

ResearchPilot AI addresses a common research workflow: turn a broad question
into smaller steps, gather source material, perform explicit calculations, and
report both findings and incomplete work. This is a suitable agentic
engineering project because it requires planning, tool selection, dependency
tracking, and recovery while remaining inspectable from a command line.

The application uses a Groq-backed structured planner to generate a validated
task plan, then LangGraph to orchestrate execution. A typed shared state holds
the user's goal, plan, task statuses, dependencies, tool outputs, attempts,
retry counts, and final status. Keeping planner, executor, evaluator, tools,
and report generation in separate modules makes each boundary testable.

The executor dispatches only to registered tools named by the generated
plan. Tavily handles search, Requests and BeautifulSoup extract webpage text,
and a restricted AST calculator handles explicit arithmetic. The reader
consumes URLs returned by successful dependencies, so task ordering has a
concrete role. The evaluator validates outputs and determines whether to
retry, continue, block dependent work, or terminate. Retry and execution-step
limits bound recovery; execution events record each attempt and decision.

This design favors traceability and safe, narrow tools over unrestricted
autonomy. Pydantic schemas validate plans and reports; test-time dependency
injection allows deterministic workflow tests without live APIs. Reports
preserve observed source URLs and distinguish sourced facts, tool results,
and agent interpretations. Failed tasks remain failed, and partial runs retain
their available findings.

Current limitations include reliance on external Groq and Tavily availability
for live research, possible model errors, one URL per reader task, and
calculator input limited to explicit expressions. The automated tests mock
external services, so they do not establish live API behavior. Persistence,
human approval, concurrent task execution, and a user interface are not
implemented.

With more development time, I would add live-service contract tests behind
opt-in credentials, persistent run storage, richer source-quality checks,
per-domain retrieval controls, and human review for consequential outputs.
I would also measure answer quality against a curated evaluation set and
improve observability with structured log export.
