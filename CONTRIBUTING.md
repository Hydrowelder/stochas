# Contributing to stochas

Thanks for your interest in stochas. Bug reports, questions, documentation fixes and code are all welcome. For a question or an idea, start a thread in [Discussions](https://github.com/Hydrowelder/stochas/discussions). For a bug, open an [issue](https://github.com/Hydrowelder/stochas/issues) with your stochas version and a short script that shows it. For a larger change, please open an issue or discussion first, so the approach can be agreed before you spend time on it.

## Setting up

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Hydrowelder/stochas.git
cd stochas
uv sync --locked --group dev
uv tool install pre-commit
pre-commit install --hook-type pre-commit --hook-type pre-push
```

Install both hook types. The commit hooks lint, format and type check, and keep `uv.lock` and `requirements.txt` in step with `pyproject.toml`. The push hooks run the tests the way CI does, with [act](https://github.com/nektos/act), and check the changelog when a version tag is pushed.

## Checking your change

Run these before opening a pull request. CI runs the same checks.

```bash
uv run --group dev pytest
pre-commit run --all-files
```

A few things the checks enforce:

- Ruff must pass for formatting and linting, and `ty` must pass for types. Fix a type error at its cause rather than suppressing it.
- A bug fix or a change in behavior needs a test. Tests sit under `tests/`, and the examples in the user guides are run as tests too.

## Documentation and the changelog

A new feature needs a guide page in `docs/user-guides/`. Code in a guide lives in a runnable `*.py` file next to the page and is included with `--8<--`, so the examples are tested by being run.

Describe any change a user can see in the pull request, in a line or two. The maintainer adds it to `CHANGELOG.md`, which lists each release under its version and date.

## Style

- Use American English in code, comments and docs.
- Prefer a Pydantic `BaseModel` for a class, then a dataclass. Use a plain class only for a framework subclass, a protocol or an exception.

## Pull requests

Changes reach `main` through a pull request that needs an approval, and commits must be signed. Branch from `main`, keep each pull request to one change, and say in the description what changed and why. The pull request template has a checklist for the points above.

If a large part of a contribution was written with a generative AI tool, please say so in the pull request. You are responsible for what you submit, which means you have read it and run it, and you can explain and maintain it.

## License

By contributing, you agree that your contribution is licensed under the project's [Apache License 2.0](LICENSE.txt).
