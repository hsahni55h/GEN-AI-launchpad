# Prompts

Load prompt text by name, pick the right version, and fill in its placeholders.

## What it is

A **prompt** is the text you send to the LLM, such as an agent's instructions.
Here prompts are not written inside Python code. They live as YAML files in the
top-level [`prompts/`](../../../prompts/README.md) folder, so they can be
reviewed and changed like any other file.

A **prompt store** gives you a prompt by name (for example `"system/qa_agent"`).
It picks the newest version unless you ask for one, and fills in its
`{{ placeholders }}` using Jinja2 (a template language). Filling in runs in a
sandbox, so a template can't run code, and a placeholder you don't pass in is
an error, not silent empty text.

The app uses a combined store with two sources:

- **YAML files** (the main copy, kept in git).
- **Database overrides** (optional): rows in the `prompt_versions` table. If a
  prompt is in the database, that copy wins, so you can change a prompt in
  production without a deploy.

## When to use it

Whenever code needs a prompt. Agents get the store as `ctx.deps.prompt_store`.
Keep the database overrides off unless you need to change prompts without a
deploy; the YAML files are enough for most projects.

## How to use it

This is how the QA agent loads its instructions (`agents/qa_agent.py`):

```python
system_prompt = await ctx.deps.prompt_store.render("system/qa_agent")
```

Pass placeholder values as keyword arguments, and pick a version if you need to:

```python
store = container.prompt_store()
text = await store.render("user/qa_user_template", user_message="What is our refund policy?")
template = await store.get("system/qa_agent", version="v1")
versions = await store.list_versions("system/qa_agent")  # oldest first: v9 before v10
```

Settings (in `.env`):

```bash
PROMPT_STORE__YAML_DIR=prompts       # folder with the YAML files, from the project root
PROMPT_STORE__HOT_RELOAD=true        # re-read files when you edit them (dev)
PROMPT_STORE__DB_ENABLED=false       # also check the database for overrides
```

Hot reload needs the `watchdog` package, which comes with the dev dependencies
(`uv sync`). Database overrides need the database tables (`make migrate`).

How to write a prompt file (the YAML fields, versions, placeholders) is
explained in [prompts/README.md](../../../prompts/README.md).

## How to swap or extend it

- **Add a prompt:** add a YAML file under `prompts/` and call it by name. No
  code change is needed.
- **Load prompts from somewhere else** (another database, a prompt
  management service): write a class with the three `PromptStore` methods from
  `store.py` (`get`, `list_versions`, `render`); no base class is needed. Use
  `render_prompt()` from `rendering.py` to fill in the text safely. Then build
  it in `build_prompt_store()` or in the `prompt_store` provider in
  `containers.py`.
- **Change the database table:** it is `PromptVersion` in
  `persistence/models.py` (see [persistence](../persistence/README.md)); only
  rows with `is_active=True` are read.

## Files in this folder

| File | What it does |
|---|---|
| `composite.py` | The store the app uses: database overrides first, then YAML files (`build_prompt_store()`). |
| `yaml_store.py` | Reads the YAML files into memory, and reloads them on change if hot reload is on. |
| `db_store.py` | Reads active prompt overrides from the `prompt_versions` table. |
| `store.py` | The `PromptStore` contract and `version_sort_key()`, the rule for finding the newest version. |
| `rendering.py` | `render_prompt()`: fills in placeholders in a Jinja2 sandbox. |
| `models.py` | The `PromptTemplate` and `PromptMetadata` data shapes. |
| `__init__.py` | Marks the folder as a package and lists the files above. |
