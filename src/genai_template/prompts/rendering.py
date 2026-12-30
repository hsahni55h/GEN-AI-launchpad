"""Fills in prompt templates safely.

Prompts are Jinja2 templates, e.g. "You are a {{ role }}". Some prompts can be
edited at runtime (the database store), so a template must be treated like
untrusted input.

A normal Jinja2 Environment lets a template reach into Python itself. For
example, this template runs a shell command on the server:

    {{ cycler.__init__.__globals__.os.popen('id').read() }}

So we always use Jinja2's SandboxedEnvironment. It blocks access to Python
internals like __init__ and __globals__ and raises a SecurityError instead.

We also use StrictUndefined: if a template uses a variable that nobody passed
in, rendering fails loudly instead of quietly inserting an empty string. For a
variable that is truly optional, write `{% if name is defined %}`.
"""

from __future__ import annotations

from jinja2 import BaseLoader, StrictUndefined
from jinja2.sandbox import SandboxedEnvironment

# One shared environment is fine: it holds no per-render state.
_ENVIRONMENT = SandboxedEnvironment(
    loader=BaseLoader(),
    autoescape=False,  # prompts are plain text, not HTML
    undefined=StrictUndefined,
)


def render_prompt(template_text: str, **variables: object) -> str:
    """Fill in a prompt template's {{ placeholders }} with the given values.

    Args:
        template_text: The raw template text, e.g. "Hello {{ name }}".
        **variables: The values for the placeholders.

    Returns:
        The finished prompt text.

    Raises:
        jinja2.exceptions.SecurityError: If the template tries to reach unsafe
            Python internals.
        jinja2.exceptions.UndefinedError: If the template uses a variable that
            was not passed in.
    """
    return _ENVIRONMENT.from_string(template_text).render(**variables)
