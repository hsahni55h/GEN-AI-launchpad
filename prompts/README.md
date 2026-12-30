# Prompts Directory

This directory contains all prompt templates used by agents in the application.

## Structure

```
prompts/
├── system/          # System prompts (agent instructions)
│   └── qa_agent.yaml
├── user/            # User message templates
│   └── qa_user_template.yaml
└── README.md
```

## YAML Schema

Every prompt YAML file follows this schema:

```yaml
name: <category>/<prompt_name>    # Unique identifier (matches file path)
version: v1                        # Semantic version (v1, v2, ...)
template: |                        # Jinja2 template string
  Your prompt text here.
  Use {{ variable }} for dynamic content.
model_hints:                       # Optional: suggested model settings
  temperature: 0.1
  max_tokens: 2048
  model: gpt-4o
metadata:                          # Optional: metadata for management
  author: your-name
  description: What this prompt does
  tags: [category, version]
  created_at: "2024-01-01T00:00:00Z"
```

## Versioning Conventions

- Increment `version` field when making changes: `v1` → `v2` → `v3`
- The prompt store always serves the **latest version** unless a specific version is requested
- Old versions remain available for rollback
- In production, the DB store can override YAML prompts without a code deploy

## Adding a New Prompt

1. Create a YAML file in the appropriate subdirectory (`system/` or `user/`)
2. Follow the schema above
3. The YAML store auto-discovers new files (hot-reload in dev mode)
4. Reference it by name in your agent: `prompt_store.render("system/your_prompt")`

## Template Variables

Use Jinja2 syntax for dynamic content:

- `{{ variable }}` — insert a variable
- `{% if condition %}...{% endif %}` — conditionals (for an optional variable, use `{% if name is defined %}`: a variable that is used but not passed in is an error)
- `{% for item in list %}...{% endfor %}` — loops

Variables are passed when calling `prompt_store.render(name, variable=value)`.
