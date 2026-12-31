# Contributing

Thanks for helping. This project is a set of building blocks that people read
and copy, so clear code and clear explanations matter as much as features.

## Set up

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
make install   # installs every package and the git pre-commit hooks
make demo      # check that the API starts (no keys or services needed)
```

No setup on your computer? Open the project in GitHub Codespaces (the button
in the [README](README.md#quick-start-no-api-keys-needed)). It installs uv and
every package for you; run `make install` there too to add the git hooks. The
setup lives in [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json),
and also works with the VS Code "Dev Containers" extension.

## Checks

Run these before you open a pull request. CI runs the same checks
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) and also builds the
Docker image.

```bash
make lint        # ruff: code rules and docstring rules
make fmt         # format the code (CI only checks: uv run ruff format --check .)
make typecheck   # mypy in strict mode
make test        # pytest; no API keys, Docker or internet needed
make pre-commit  # everything that runs on each commit
```

Tests use pydantic-ai's fake `test` model, SQLite and a fake Redis, so they
run offline. Add a test for each behaviour you add or fix: `tests/unit/` for
one part on its own, `tests/integration/` for a full HTTP call.

## Writing style

Anyone who opens a file should quickly understand **what it is, when to use
it, how to use it, and how to change it**.

- **Plain words, short sentences.** Explain a technical term the first time
  it appears in a file, for example "embedding (a list of numbers that
  captures the meaning of a text)".
- **Describe what the code does now.** No history ("it used to..."); that
  belongs in git.
- **Only mention what we ship.** Something we don't ship may appear only as a
  clearly labelled "you could add" example.
- **Comments say why, not what.** No decorative banner comments.

**Docstrings** use the Google style (`Args:`, `Returns:`, `Raises:`,
`Example:`). `make lint` checks this.

- The main file of a building block starts with a one-line summary, then
  `What it is:`, `When to use it:`, `How to use it:` (a short example) and
  `How to change it:`. Small files need only a few lines.
- A function or class starts with one sentence saying what it does
  ("Return...", "Delete..."). Add `Args:`/`Returns:`/`Raises:` only when the
  name and type hints don't already say it, and an `Example:` on entry points
  other folders call.

```python
async def delete(self, ids: list[str]) -> None:
    """Delete the chunks with these ids. Ids that don't exist are ignored."""
```

**Folder READMEs.** Each building-block folder in `src/genai_template/` has a
README with these five headings, in this order: `What it is`,
`When to use it`, `How to use it` (a tiny example that really works),
`How to swap or extend it`, `Files in this folder`. Keep it short (about a
page), and link related folders with relative links.
[`vectorstore/README.md`](src/genai_template/vectorstore/README.md) is a good
model.

## Adding something new

- **A provider for an existing block** (another vector store, embedding model
  or MCP transport): follow "How to swap or extend it" in that folder's
  README. Usually you write one class that matches the existing interface, add
  its name to the setting in [`settings.py`](src/genai_template/settings.py),
  and add a branch in [`containers.py`](src/genai_template/containers.py).
  Document every new setting in [`.env.example`](.env.example).
- **An LLM provider** needs no code if pydantic-ai supports it: add its
  extra to `pyproject.toml` if it needs one, and an example to `.env.example`.
- **A new agent:** follow the steps at the top of `containers.py` (also
  summarised in [agents/](src/genai_template/agents/README.md)).
- **A new building block:** a new folder in `src/genai_template/` with an
  `__init__.py`, a main module with the full docstring, a README using the
  template, tests, and a row in the building-blocks table in the main
  [README](README.md). Wire it up in `containers.py`.
- **A database change:** edit `persistence/models.py`, then
  `make migration msg="what changed"`, and check the generated file (see the
  [migrations how-to](src/genai_template/persistence/migrations/README.md)).

## Commits and pull requests

- One topic per pull request. Small is easier to review.
- Commit messages start with a short type, for example `feat:`, `fix:`,
  `docs:`, `test:` or `chore:`, then a plain sentence:
  `fix: stop retrying 401 errors from the LLM`.
- Say in the pull request what changed and why, and how you checked it. The
  pull request form has a short checklist for this.
- Update the README of any folder you change, and `.env.example` for any
  setting you add.
- Found a security problem? Do not open an issue; follow
  [SECURITY.md](SECURITY.md).
