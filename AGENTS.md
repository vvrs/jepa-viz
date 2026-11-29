# jepa-viz

Interactive 3D walkthrough of a JEPA model running inference.

If `CONTEXT.md` still holds the `labkit:bootstrap` marker, run `/grill-with-docs` on the project's goal before any other work. That session fills `CONTEXT.md`, writes the first ADRs, and replaces the Layout section below.

Read `CONTEXT.md` for vocabulary. Read `docs/adr/` before changing a decision it records.

This repository is one of several visualizations under a hub one directory up. Decisions that span them live in `../docs/adr/`; read those too. Two of them bind here: this repository is self-contained and shares no code with its siblings, and `../llm-viz/` is a read-only reference that is never edited.

## Sources of truth

Each fact has one home. Write it there and point to it from everywhere else.

- Vocabulary: `CONTEXT.md`
- Decisions and their reasons: `docs/adr/`
- Work in flight (specs, tickets, session records, handoffs): `.scratch/`
- How things build and run: the code, its build files, and its `--help`. A doc that restates them is a cache. Delete it when it goes stale.
- Skills: `.agents/skills/`

A chat is never a source. Before a session ends, move anything worth keeping into one of these homes. The next session may run in a different agent.

## Layout

To be written by the first `/grill-with-docs` session.

## Sessions

Begin each session with `/session-begin` and end it with `/session-end`. They keep a timed record per session in `.scratch/sessions/`. An agent that cannot invoke skills reads `.agents/skills/session-begin/SKILL.md` and follows it.

## Agent skills

### Issue tracker

Issues, specs, and handoffs live as markdown files under `.scratch/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default roles: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `CONTEXT.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Instruction files

This file is the only instruction file. `CLAUDE.md` and `GEMINI.md` hold one import line each. labkit writes them, and `.labkit.json` records which skills labkit manages. Run `labkit doctor` after editing this file, a skill, or the layout.
