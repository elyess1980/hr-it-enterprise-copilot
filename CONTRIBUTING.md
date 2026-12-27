# Contributing to HR-IT-Enterprise-Copilot

Thank you for considering a contribution! This project is maintained by elyess1980.

## How to contribute

1. **Fork the repository** and create your branch from `main`.
2. **Install dependencies** with `uv`:
   ```powershell
   uv sync --all-extras
   ```
3. **Make your changes** and follow the existing code style.
4. **Run the tests**:
   ```powershell
   uv run pytest
   ```
5. **Lint and format**:
   ```powershell
   uv run ruff check . && uv run ruff format --check .
   uv run mypy .
   ```
6. **Run evaluations**:
   ```powershell
   uv run python -m evals.suites.llm_as_judge --min-pass-rate 0.8
   ```
7. **Open a pull request** describing what you changed and why.

## Code style

- Type hints on all functions; Pydantic V2 models.
- Async I/O everywhere; no blocking calls in request handlers.
- Ruff for lint and format, line length 100.

## Reporting issues

Open an issue on GitHub with a clear title, steps to reproduce (if a bug), and your environment.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.