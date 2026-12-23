# Repository Guidelines

# Multi-Agent Collaboration

## Roles
- Codex: Lead Developer and AI Engineer.
- Antigravity: Developer and Reviewer.

## Shared Context
- Read PROJECT_CONTEXT.md before working.
- Read TASKS.md before starting any task.
- Read DECISIONS.md before modifying architecture.

## Collaboration
- Update PROGRESS.md after completing tasks.
- Exchange messages via .agents/messages.jsonl.
- Review changes made by the other agent.
- Do not modify files assigned to another agent.
- Do not overwrite uncommitted changes.
- Run tests before marking a task completed.
- Require user approval before merging changes.

## Project Structure

FinRiskAI currently has no visible source tree, tests, or assets. When adding the first component, document its purpose, entry point, and directory layout in a root `README.md`. Follow that layout for later contributions and document any change that affects where contributors find code, tests, or assets.

## Build, Test, and Development

There are no verified setup, build, test, or local run commands yet. When adding a runnable component, record its prerequisites and the exact commands to install dependencies, run it locally, and build it if applicable. Verify the commands from a clean checkout and specify the working directory if a command must run from a subdirectory.

## Coding Style and Naming

Follow the conventions of the language and adjacent code. If you introduce a language or toolchain, document the indentation and naming conventions it uses. If you add a formatter or linter, check in its shared configuration and document how to run it.

## Testing

When introducing tests, document the framework, where tests live, how discovery works, and how to run a single test and the full suite. Add regression tests for bug fixes where practical. Record any coverage threshold when the project adopts one.

## Commits and Pull Requests

Use short, imperative commit subjects such as `Document local setup`. In pull requests, summarize the change and how you verified it. Link a related issue when one exists, and include screenshots when they help reviewers assess a visible UI change.

## Superpowers Integration Policy

### Spec Kit and Constitution

- Follow the [FinRiskAI Constitution v1.0.0](.specify/memory/constitution.md). GitHub Spec Kit is the authoritative workflow for the Constitution, specifications, requirements, clarifications, technical plans, and tasks. Superpowers provides implementation quality checks.
- Use the approved `spec.md` and `plan.md` together with the feature's `tasks.md`. Before implementing a new requirement without a specification, route it through `$speckit-specify` and use `$speckit-clarify` when needed. Handle changes to approved requirements, plans, or tasks in Spec Kit. Do not automatically invoke `superpowers:brainstorming` or `superpowers:writing-plans` when the relevant specification and plan are approved. Keep the specification and implementation plan in Spec Kit without creating duplicate documents.
- Keep acceptance criteria in `spec.md`, the Constitution Check before research and after design in `plan.md`, and applicable test and verification tasks in `tasks.md`. Link feature artifacts to their related project records and record execution status there.
- Use the authorized checkout. Creating a Git worktree or branch, committing, merging, and pushing require explicit user authorization for that action. This applies to commands, skill defaults, Spec Kit hooks, and delegated work. Review the working diff when changes are uncommitted.

### Testing, Debugging, and Research

- Use `superpowers:test-driven-development` for new functionality, bug fixes, and deterministic components. Confirm that the test fails for the expected reason, make the smallest change and rerun the test to confirm it passes, then refactor and rerun the relevant tests. Keep existing code written before tests and add characterization or regression tests as appropriate.
- Use `superpowers:systematic-debugging` for failures. Reproduce the issue, collect evidence, and test a specific hypothesis before changing code. Verify the fix against the original failure and run the relevant regression tests.
- Apply the Constitution's research and reproducibility requirements to ML experiments. Exploratory experiments do not require TDD for every run. Keep the locked test split unchanged. Use validation data for model, checkpoint, and threshold selection, and reserve the locked test split for final evaluation with those choices frozen. Base research conclusions and model acceptance on verified real data. Report only observed training and test results, and label simulated checks explicitly.

### Review and Agent Coordination

- Use `superpowers:requesting-code-review` to prepare the review scope, Spec Kit task IDs, relevant Constitution checks, diff, and verification evidence. Keep AgentBridge MCP as the channel for cross-review with Antigravity and `.agents/messages.jsonl` as the repository handoff record. A Codex subagent can assist with review while Antigravity retains the cross-review role.
- Use `superpowers:receiving-code-review` to verify feedback against the approved Spec Kit artifacts, Constitution, code, and available evidence before applying it. Resolve scope or governance conflicts through the applicable Spec Kit or Constitution process.
- Use `superpowers:subagent-driven-development` and `superpowers:dispatching-parallel-agents` only when the current Codex session actually provides subagent tools. Give each agent a task within the authorized scope, explicit file ownership, and acceptance checks. Run only independent tasks with non-overlapping file ownership in parallel. For Spec Kit tasks, respect the `[P]` markers and dependencies. Run overlapping work sequentially with an explicit ownership handoff. Use the current session when subagent tools are unavailable.
- Share only the information needed for the task with agents. Never include Kaggle credentials, API keys, or other secrets or restricted data in prompts, diffs, logs, or handoffs.

### Completion Evidence

- Apply `superpowers:verification-before-completion` before marking work complete. Run the applicable tests or direct checks, read the actual output, and record commands, results, and any unverified criteria. Use recorded run IDs and outputs for experimental claims. Keep criteria without supporting evidence open.
