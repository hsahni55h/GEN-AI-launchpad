# Prompt files

How to write the prompt files in this folder. The code that loads them is
explained in [src/genai_template/prompts](../src/genai_template/prompts/README.md).

## Folder layout

```
prompts/
├── system/                    # instructions for an agent
│   └── qa_agent.yaml
└── user/                      # templates for the user's message
    └── qa_user_template.yaml
```

The store reads every `*.yaml` file under this folder (or the folder set in
`PROMPT_STORE__YAML_DIR`), including sub-folders.

## What a prompt file looks like

```yaml
name: system/my_prompt        # the name code uses; without it, the file path is used
version: v1                   # v1, v2, ... the newest one is used by default
template: |                   # the prompt text, with {{ placeholders }}
  You are a helpful assistant for {{ company }}.
model_hints:                  # optional: suggested LLM settings
  temperature: 0.1
  max_tokens: 2048
metadata:                     # optional: notes for people
  author: your-name
  description: What this prompt is for
  tags: [example]
  created_at: "2024-01-01T00:00:00Z"
```

Only `template` is really needed: `name` defaults to the file path
(`system/my_prompt.yaml` becomes `system/my_prompt`) and `version` defaults to
`v1`. Nothing applies `model_hints` automatically; read them when you build an
agent if you want to use them.

## Adding a prompt

1. Create a YAML file in `system/` or `user/` with the fields above.
2. Use it by name in your code:
   `await ctx.deps.prompt_store.render("system/my_prompt", company="Acme")`.
3. With `PROMPT_STORE__HOT_RELOAD=true`, edits are picked up without a restart.
   Otherwise restart the app.

## Versions

- To change a prompt and keep the old one, add a second file (for example
  `qa_agent_v2.yaml`) with the same `name` and a new `version`.
- The newest version is used unless code asks for one:
  `render("system/qa_agent", version="v1")`. Versions are compared naturally,
  so `v10` is newer than `v9`.
- When database overrides are on (`PROMPT_STORE__DB_ENABLED=true`), an active
  row in the `prompt_versions` table wins over the file, so a prompt can be
  changed in production without a deploy.

## Placeholders

Templates use Jinja2 (a template language):

- `{{ variable }}` inserts a value.
- `{% if condition %}...{% endif %}` adds text only in some cases.
- `{% for item in items %}...{% endfor %}` repeats text for each item.

Pass values when you render: `render(name, variable=value)`. A variable that is
used but not passed in is an error. For an optional one, wrap it in
`{% if variable is defined %}...{% endif %}`, as `user/qa_user_template.yaml`
does with `context`. Templates run in a sandbox, so they can't call Python code.
