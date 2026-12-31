"""Fill in prompt templates safely.

Prompts are Jinja2 templates (a text format with {{ placeholders }}), e.g.
"You are a {{ role }}". Database prompts can be edited at runtime, so a
template is treated as untrusted. A normal Jinja2 setup would let a template
reach Python internals and even run shell commands, for example:

    {{ cycler.__init__.__globals__.os.popen('id').read() }}

So rendering uses Jinja2's SandboxedEnvironment, which blocks that and raises
a SecurityError. It also uses StrictUndefined: a variable nobody passed in is
an error instead of silent empty text. For an optional variable, write
`{% if name is defined %}` in the template.
"""

from __future__ import annotations

from jinja2 import BaseLoader, StrictUndefined
from jinja2.sandbox import SandboxedEnvironment

# One shared environment is safe to reuse: it keeps no state between renders.
_ENVIRONMENT = SandboxedEnvironment(
    loader=BaseLoader(),
    autoescape=False,  # prompts are plain text, not HTML
    undefined=StrictUndefined,
)


def render_prompt(template_text: str, **variables: object) -> str:
    """Fill in the {{ placeholders }} of a prompt template and return the text.

    Example:
        render_prompt("Hello {{ name }}", name="Ada")  # -> "Hello Ada"

    Raises:
        jinja2.exceptions.SecurityError: If the template tries to reach unsafe
            Python internals.
        jinja2.exceptions.UndefinedError: If the template uses a variable that
            was not passed in.
    """
    return _ENVIRONMENT.from_string(template_text).render(**variables)
