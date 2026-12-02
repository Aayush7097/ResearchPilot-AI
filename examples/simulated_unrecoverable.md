# Simulated execution: unrecoverable failure

This transcript uses a deterministic mock search tool that always raises a
permanent invalid-request error. Retries are enabled, but the evaluator
classifies this error as non-transient and terminates the task immediately.
No live API is called.

    2026-12-01T10:10:00+00:00 | task_id=run | tool=planner | attempt=0 | status=planned | error=none | recovery=none | message=[plan] generated execution plan
    2026-12-01T10:10:00+00:00 | task_id=find-sources | tool=web_search | attempt=0 | status=planned | error=none | recovery=none | message=1/1: Find authoritative sources. (depends on: none)
    2026-12-01T10:10:01+00:00 | task_id=find-sources | tool=web_search | attempt=1 | status=running | error=none | recovery=none | message=Task 1/1 attempt started
    2026-12-01T10:10:01+00:00 | task_id=find-sources | tool=web_search | attempt=1 | status=failure | error=RuntimeError: permanent invalid request | recovery=none | message=Tool attempt finished
    2026-12-01T10:10:01+00:00 | task_id=find-sources | tool=web_search | attempt=1 | status=failure | error=RuntimeError: permanent invalid request | recovery=terminate_task | message=Task evaluation failed
    2026-12-01T10:10:01+00:00 | task_id=run | tool=workflow | attempt=0 | status=failed | error=RuntimeError: permanent invalid request | recovery=terminate | message=finished with status: failed

The task is recorded as failed, retry count remains zero, and final run status
is failed.
