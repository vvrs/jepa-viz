---
name: session-end
description: Close a work session. Records the end time and duration, what got done with proof, what is open, and the next actions, so the next session starts warm in any agent. Use when the user says they are stopping, done for the day, or "wrap up".
---

Close this session's record so the next session, in whichever agent, can start from it without this chat.

## Steps

1. **Read the clock** with a command, as [`RECORD-FORMAT.md`](RECORD-FORMAT.md) says.

2. **Find this session's record.** Use the one `/session-begin` created in this conversation. If there isn't one, use the newest record in `.scratch/sessions/` still at `Status: open`. If none is open, create a record and write `Started: unknown (no /session-begin)`. Done when you hold one record path.

3. **Collect the evidence.** The session's output is what the workspace can show:
   - `git log` since `Started`
   - `git status` and `git diff --stat` for uncommitted work
   - the tickets whose `Status:` changed
   - ADRs and `CONTEXT.md` terms added
   - commands that passed or failed

   Done when every claim you are about to write has a proof you can point at.

4. **Move knowledge to its home.** A decision made in conversation but not written down goes in an ADR (`/domain-modeling`). The same goes for a new term, which belongs in `CONTEXT.md`. A ticket that was finished, blocked or claimed gets its `Status:` updated. Done when nothing worth keeping is only in this chat.

5. **Write the record** in the format of [`RECORD-FORMAT.md`](RECORD-FORMAT.md): `Ended`, `Duration`, `Goal` if it is still empty, `Done`, `Open`, and `Next`, then `Status: closed`. `Next` item 1 is an action someone can start in under two minutes, cold, in a fresh session.

6. **Offer the commit.** List the uncommitted files, including the record, and ask whether to commit them. Commit only on a yes.

7. **Report.** Lead with what now works, in concrete terms. Then give the session's duration and the path to the record. End with `Next` item 1 as its own line.
