# Copilot Instructions

## Project Overview

- **Python**: 3.12+
- **Package Manager**: uv
- **CLI Framework**: cyclopts
- **Layout**: `src/` layout (`src/fairkl/`)
- **Testing**: pytest
- **Docs**: MyST (prose, notebooks) and Zensical + mkdocstrings (API reference)

## Build & Test Commands

```bash
uv run poe install        # Install all deps (uv sync --all-groups) + pre-commit hooks
uv run poe test           # Run the unit tests (what a pull request runs)
uv run poe test-all       # Run every tier of tests
uv run poe format         # Auto-fix: ruff format . && ruff check --fix .
uv run poe lint           # Lint code: ruff check .
uv run poe typecheck      # Type check: ty check src/fairkl scripts
uv run poe precommit      # Run pre-commit on all files
uv run poe docs           # Build the site (MyST + Zensical) and check its links
uv run poe docs-serve     # Build it, then serve it at :8000
```

## Before Every Commit — Mandatory Checklist

**All four checks must pass before any commit.** CI runs them on the entire repo (`ruff check .`), not just `src/fairkl/`, so always run the commands below from the repo root.

```bash
# 1. Tests — zero failures required
uv run poe test

# 2. Lint — run on the ENTIRE repo (includes tests/ and scripts/)
uv run --group lint ruff check .

# 3. Format check — run on the ENTIRE repo
uv run --group lint ruff format --check .

# 4. Type check — the package and scripts/
uv run --group typecheck ty check src/fairkl scripts
```

> **Common pitfall**: Running `ruff check src/fairkl/` instead of `ruff check .` misses import-sorting errors in `tests/` and `scripts/`. The CI workflow runs `ruff check .`. Always use `.` (repo root), not a subdirectory.

## Key Directories

| Path | Purpose |
|------|---------|
| `src/fairkl/` | Main package source code |
| `tests/` | Test suite |
| `docs/` | Documentation (MyST and Zensical) |
| `notebooks/` | Jupyter notebooks |
| `scripts/` | Example scripts |

## Behavioral Guidelines

### Do Not Nitpick
- Ignore style issues that linters/formatters catch (formatting, import order, quote style)
- Don't suggest changes to code you weren't asked to modify
- Match existing patterns even if you'd do it differently

### Always Propose Tests
When implementing features or fixing bugs:
1. Write a test that verifies the expected behavior
2. Implement the change
3. Verify the test passes

### Never Suggest Without a Proposal
Bad: "You should add validation here"
Good: "Add validation here. Proposed implementation:"
```python
if value < 0:
    raise ValueError("Value must be non-negative")
```

### Simplicity First
- No abstractions for single-use code
- No speculative features beyond what was asked
- If 200 lines could be 50, propose the simpler version

### Surgical Changes
- Only modify lines directly related to the request
- Don't refactor adjacent code
- Don't add docstrings/comments to code you didn't change
- Remove only imports/functions that YOUR changes made unused

## Plans

Plans and design documents go in `.plans/` (gitignored, never committed). Track work via GitHub issues, not committed plan files.

## PR Review Comments

When addressing PR review comments, always resolve each review thread after fixing it via the GitHub GraphQL API (`resolveReviewThread` mutation). Do not leave addressed comments unresolved. See the "Pull Request Review Comments" section in `AGENTS.md` for the exact GraphQL queries and workflow.

## Code Review

For all code review tasks, follow the guidance in `/CODE_REVIEW.md`.
