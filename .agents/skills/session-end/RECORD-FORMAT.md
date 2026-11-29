# Session record format

One file per session: `.scratch/sessions/<YYYY-MM-DD-HHMM>-<agent>.md`, named from the start time, so the folder sorts by time and two agents working at once never write the same file.

```markdown
# 2026-11-24 17:40: <goal in a few words>

Started: 2026-11-24T17:40:12+05:30
Ended: 2026-11-24T19:05:40+05:30
Duration: 1h 25m
Agent: <tool> (<model>)
Status: open | closed

## Goal

One sentence: what this session set out to do.

## Done

- One checkable win per line, each with its proof: a commit hash, a path, a resolved ticket, a passing test command.

## Open

- What is unfinished or blocked, and why, in one line each.

## Next

1. One action the reader can start in under two minutes.
2. Up to four more, in order.
```

Rules:

- Times come from the clock (`date -Iseconds`, or `python3 -c "import datetime; print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'))"`), never from memory or an estimate.
- `Done` points at durable homes. A decision is an ADR, a term is in `CONTEXT.md`, work is a commit or ticket. The record links to them and never restates them.
- `Status: open` with no `Ended` line marks a session that is still running, or one that ended without `/session-end`.
