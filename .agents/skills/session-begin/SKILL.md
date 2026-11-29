---
name: session-begin
description: Start a work session. Records the start time, reports where the workspace stands, and picks the one next action. Use when the user opens a session, says "where was I", "what next", or "let's start".
---

Open a session record, read the workspace's state, and hand the user one next action they can start in under two minutes.

## Steps

1. **Apply the reading style.** If `.agents/skills/i-have-adhd/SKILL.md` exists, read it and follow its rules for every reply in this session.

2. **Open the record.** Read the clock with a command. Create `.scratch/sessions/<YYYY-MM-DD-HHMM>-<agent>.md` in the format of [`../session-end/RECORD-FORMAT.md`](../session-end/RECORD-FORMAT.md), filling only the title date, `Started`, `Agent` and `Status: open`. Done when the file exists with a clock-read start time.

3. **Read the state.** The workspace is the only source; a memory of earlier chats is not one. Read each of these that exists:
   - The newest three closed records in `.scratch/sessions/`, above all the latest `## Next`.
   - Every other record still at `Status: open`. These are sessions that ended without `/session-end`.
   - `git status` and `git log --oneline` since the latest record's `Ended` time.
   - The open tickets under `.scratch/`. For a `/wayfinder` map, that means its frontier: open, unblocked, unclaimed tickets.
   - The newest file in `.scratch/handoffs/`.
   - A `labkit:bootstrap` marker in `CONTEXT.md`.
   - `labkit doctor`, if the command exists.

   Done when every source is read or known to be absent.

4. **Pick one next action.** Take the first of these that applies:
   1. What the user said they want this session.
   2. Uncommitted work, or a record still `open` from a session that didn't close. Recover it first: commit it, finish it, or log it as open.
   3. The first item of the latest record's `## Next`.
   4. The first frontier ticket of a wayfinder map.
   5. A `ready-for-agent` or `ready-for-human` ticket.
   6. `/grill-with-docs` if `CONTEXT.md` is still the bootstrap stub.

   Turn it into a first step small enough to start in two minutes, and give a time estimate in concrete units for the whole task.

5. **Report.** Put the next action first, as a single line. After it, add a status block of five lines or fewer:
   - The last session: date, duration, and what it finished.
   - What is in flight.
   - Anything broken or unclosed.

   End by asking one question: does the user take this task, or name another, and how long do they have?

6. **Record the goal.** Once the user confirms a goal, write it into the record's `## Goal`. If they gave a time budget, pick work that fits inside it and say so.
