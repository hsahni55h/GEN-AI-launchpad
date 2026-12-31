"""LLM: builds the AI model the agents use and makes every call to it reliable.

The model is chosen with one setting, LLM__MODEL="provider:model"
(for example "openai:gpt-4o" or "anthropic:claude-sonnet-4-5").

- factory.py: builds the model from the LLM__ settings (start here).
- reliable_model.py: wraps the model with a timeout, retries and clear errors.
- retry.py: decides which failures are retried and how long to wait.
- errors.py: turns provider failures into the app's own errors.
"""
