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
