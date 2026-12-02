# Simulated execution: failure followed by recovery

This transcript uses a deterministic mock calculator. Its first invocation
raises a simulated transient timeout; its second invocation delegates to the
safe calculator. No live API is called.

    2026-12-01T10:05:00+00:00 | task_id=run | tool=planner | attempt=0 | status=planned | error=none | recovery=none | message=[plan] generated execution plan
    2026-12-01T10:05:00+00:00 | task_id=calculate-product | tool=calculator | attempt=0 | status=planned | error=none | recovery=none | message=1/1: Calculate 19 * 3. (depends on: none)
    2026-12-01T10:05:01+00:00 | task_id=calculate-product | tool=calculator | attempt=1 | status=running | error=none | recovery=none | message=Task 1/1 attempt started
    2026-12-01T10:05:01+00:00 | task_id=calculate-product | tool=calculator | attempt=1 | status=failure | error=TimeoutError: simulated temporary calculator failure | recovery=none | message=Tool attempt finished
    2026-12-01T10:05:01+00:00 | task_id=calculate-product | tool=calculator | attempt=1 | status=failure | error=TimeoutError: simulated temporary calculator failure | recovery=retry 1/1 | message=Transient failure; retry scheduled
    2026-12-01T10:05:02+00:00 | task_id=calculate-product | tool=calculator | attempt=2 | status=running | error=none | recovery=none | message=Task 1/1 attempt started
    2026-12-01T10:05:02+00:00 | task_id=calculate-product | tool=calculator | attempt=2 | status=success | error=none | recovery=none | message=Tool attempt finished
    2026-12-01T10:05:02+00:00 | task_id=calculate-product | tool=calculator | attempt=2 | status=completed | error=none | recovery=continue | message=Task evaluation succeeded
    2026-12-01T10:05:02+00:00 | task_id=run | tool=workflow | attempt=0 | status=completed | error=none | recovery=terminate | message=finished with status: completed

Attempt history is failure, then success. One retry was used, and the final
structured result is {"expression": "19 * 3", "result": 57} with status
completed.
