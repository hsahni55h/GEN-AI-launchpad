"""Memory package — conversation persistence and session state management.

Public API:
    ConversationManager  — the main entry point for all conversation operations
    Session              — typed session object with computed properties
    Summarizer           — type alias for the summarizer callable

Everything else (ConversationRepo, SessionCache, token_utils) is internal to
this package.  Application code should only import from this module.
"""

from genai_template.memory.manager import ConversationManager, Summarizer
from genai_template.memory.session import Session

__all__ = ["ConversationManager", "Session", "Summarizer"]
