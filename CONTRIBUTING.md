# Contributing

## Branches and environments

```
feature/* ──PR──▶ dev ──PR──▶ homolog ──PR──▶ main
                  (development)  (staging)      (production)
hotfix/*  ──PR──────────────────────────────▶ main, then main ──PR──▶ homolog
```

- `dev` receives day-to-day work (directly or from `feature/*` branches) and Dependabot updates.
- `homolog` is the staging environment: it only receives pull requests from `dev` (or a hotfix / back-merge).
- `main` is production: it only receives pull requests from `homolog` or `hotfix/*`.
- The `branch flow` check fails any pull request that skips a step.
- Promote with a **merge commit** (not squash), so the history of each change is kept.

## Checks that must pass before a merge

| Workflow | Job | What it checks |
|---|---|---|
| ci | lint and format | `ruff check` and `ruff format --check` |
| ci | tests | pytest with at least 85% coverage, evals |
| ci | branch flow | the promotion order above |
| security | secret scan (gitleaks) | secrets in the whole git history |
| security | codeql | SAST, `security-extended` queries |
| security | sast (semgrep) | Semgrep rules pinned to a commit; fails on ERROR findings |
| security | dependency audit | known vulnerabilities in dependencies (pip-audit) |
| security | dependency review | new vulnerable or GPL/AGPL dependencies in a pull request |
| security | container | hadolint, SBOM (Syft) and image vulnerabilities (Grype) |

## Before committing

```bash
pip install pre-commit && pre-commit install   # ruff, gitleaks and basic file checks on every commit
```
