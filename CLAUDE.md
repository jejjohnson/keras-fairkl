# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Fairness-constrained kernel learning for Keras 3. HSIC/MMD penalties, exact and approximate kernels, and fair models.

## Common Commands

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

### Running a single test

```bash
uv run pytest tests/test_example.py::TestClass::test_method -v
```

### Pre-commit checklist (all four must pass)

```bash
uv run poe test                               # Tests
uv run --group lint ruff check .              # Lint — ENTIRE repo, not just src/fairkl/
uv run --group lint ruff format --check .     # Format — ENTIRE repo
uv run --group typecheck ty check src/fairkl scripts  # Typecheck
```

**Critical**: Always lint/format with `.` (repo root), not `src/fairkl/`. CI runs `ruff check .` which includes `tests/` and `scripts/`.

## Architecture

### Package structure

All implementation lives in `src/fairkl/`. The public API is re-exported through `src/fairkl/__init__.py`.

### Key directories

| Path | Purpose |
|------|---------|
| `src/fairkl/` | Main package source code |
| `tests/` | Test suite |
| `docs/` | Documentation (MyST prose and notebooks, Zensical API reference) |
| `notebooks/` | Jupyter notebooks |
| `scripts/` | Example scripts |

## Documentation Examples

Example notebooks live in `docs/notebooks/` as jupytext percent-format `.py` files. The workflow:

1. Write the `.py` source (jupytext percent format)
2. Execute locally via `jupytext --to notebook --execute foo.py -o foo.ipynb`
3. Commit both the `.py` source and the executed `.ipynb` (which contains inline figure outputs)
4. MyST renders the pre-executed `.ipynb` with its saved outputs; list it in `docs/myst.yml`

Figures render inline via `plt.show()` — do **not** use `savefig` or commit separate PNG files. The `.ipynb` cell outputs are the single source of rendered figures.

See `.github/instructions/docs-examples.instructions.md` for full standards.

## Coding Conventions

- Google-style docstrings
- `dataclasses` or `attrs` for data containers
- Type hints on all public functions and methods
- Pure functions where possible; side effects isolated and explicit
- Surgical changes only — don't refactor adjacent code or add docstrings to unchanged code

## Plans

Plans and design documents go in `.plans/` (gitignored, never committed). Track work via GitHub issues instead.

## PR Review Comments

When addressing PR review comments, always resolve each review thread after fixing it via the GitHub GraphQL API (`resolveReviewThread` mutation). Do not leave addressed comments unresolved. To obtain the required `threadId`, first list the pull request's review threads via the GitHub GraphQL API (see the "Pull Request Review Comments" section in `AGENTS.md` for a minimal query and end-to-end workflow).

## Code Review

Follow the guidance in `/CODE_REVIEW.md` for all code review tasks.
