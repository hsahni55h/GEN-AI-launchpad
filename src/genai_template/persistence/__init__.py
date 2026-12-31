"""Persistence: the database the app saves conversations and prompts in.

- database.py: opens the connection pool and hands out database sessions.
- models.py: the tables (conversations, messages, prompt_versions).
- migrations/: Alembic scripts that create and update those tables (make migrate).
"""
