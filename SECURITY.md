# Security policy

## Reporting a vulnerability

Please do not open a public issue. Use **Security > Report a vulnerability** on this repository
(GitHub private vulnerability reporting). I answer within 5 business days and will tell you
when a fix is published.

## What is checked automatically

Every push and pull request to `dev`, `homolog` and `main` runs the `security` workflow:
secret scanning (gitleaks), SAST (CodeQL and Semgrep), dependency audit, dependency review on
pull requests and, when there is a Dockerfile, Dockerfile lint, SBOM and image scan. Results
are in the **Security > Code scanning** tab. OpenSSF Scorecard runs weekly on `main`.

This is a study project with synthetic data; it is not meant to run in production as is.
