---
description: "Python diagnostics, typing, lint validation, and test expectations for repository-generated and maintained Python code"
applyTo: "**/*.py"
---

# Python Diagnostics and Validation

- Treat Pylance/Pyright diagnostics as an observable quality gate, not optional style noise.
- Before editing a Python file, check diagnostics for the touched file and nearby symbols so a baseline is explicit.
- After substantive edits, immediately recheck Pylance diagnostics for every touched Python file.
- Resolve real diagnostics rather than suppressing them broadly. Do not add `# type: ignore`, `# pyright: ignore`, or new `type: ignore` comments merely to hide a useful warning.
- A narrow cast or dtype narrowing is appropriate when a third-party library or pandas/numpy stub is incomplete. Preserve runtime behavior and add an assertion or test when the narrowing matters.
- Prefer runtime-narrowed APIs and explicit types over broad `Any` usage:
  - use `isinstance` for nullable or union values;
  - use pandas `DatetimeTZDtype` for timezone-aware dtype checks;
  - use `cast(...)` only at a known third-party or dataframe boundary;
  - use series/axis labels instead of numeric axis literals when pandas overloads are ambiguous.
- Prefer the narrowest executable validation first:
  - the affected pytest test or test file;
  - a focused Pylance diagnostic recheck;
  - then the full repository pytest suite before a Python change is committed.
- Do not use terminal/CLI linter results as the only source of truth when Pylance diagnostics are available in VS Code.
- Never use an linter-only cleanup to change data semantics, DST handling, provenance, physical bounds, or DVC behavior. Revert or repair any edit that changes runtime behavior outside the diagnostic fix.
- Keep third-party stub workarounds local to the owning function or module. Do not introduce workspace-wide ignores or disable Pylance diagnostics.
