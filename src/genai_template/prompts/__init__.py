"""Prompt store: loads prompt text by name, with versions, and fills it in.

Prompts live as YAML files in the top-level prompts/ folder, so they can be
reviewed and changed without touching Python code.

- composite.py: the store the app uses (database overrides first, then files).
- yaml_store.py: reads the YAML files, optionally reloading them on change.
- db_store.py: reads prompt overrides from a database table.
- store.py: the PromptStore contract and the version ordering rule.
- rendering.py: fills in {{ placeholders }} safely.
- models.py: the PromptTemplate data shape.
"""
