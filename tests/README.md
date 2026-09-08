# Test suite

The default suite is deterministic and does not call an external API, start
Docker, mutate a live Oracle schema, or require CUDA:

Install the `dev` profile before running the suite. It includes test, lint,
type-check, and evaluation dependencies:

```powershell
py -3.12 scripts/bootstrap.py --profile dev --models none
```

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Stateful and expensive layers are opt-in:

```powershell
.\.venv\Scripts\python.exe -m pytest --run-integration -m integration
.\.venv\Scripts\python.exe -m pytest --run-gpu --run-integration -m "gpu or integration"
.\.venv\Scripts\python.exe -m pytest --run-eval -m eval
.\.venv\Scripts\python.exe -m pytest --run-external -m external
.\.venv\Scripts\python.exe -m pytest --run-slow -m slow
```

Markers can be combined. A test carrying multiple opt-in markers requires all
of their corresponding flags. The old `test_*.py` scripts in the repository
root are intentionally excluded by `testpaths = ["tests"]`; several of them
are manual live diagnostics that call the configured LLM or database.

Use a disposable Oracle schema/project for integration tests. Never point
write-capable tests at production data.
