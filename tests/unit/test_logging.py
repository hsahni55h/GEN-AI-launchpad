"""Tests for the logging setup (observability/logging.py)."""

from __future__ import annotations

import io
import warnings
from typing import Any

import pytest

from genai_template.observability import logging as logging_module
from genai_template.observability.logging import get_logger, setup_logging
from genai_template.settings import Settings


def test_dev_logging_lets_the_console_renderer_format_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """logger.exception in dev must not trigger structlog's "Remove format_exc_info" warning.

    With `rich` installed, ConsoleRenderer uses its own exception formatter.
    A fake formatter stands in for it here, so the test doesn't need rich.
    """

    def pretty(sio: Any, exc_info: Any) -> None:
        sio.write("PRETTY TRACEBACK")

    monkeypatch.setattr(logging_module, "_dev_exception_formatter", lambda: pretty)
    out = io.StringIO()
    setup_logging(Settings(ENV="dev"), stream=out)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            raise ZeroDivisionError("boom")
        except ZeroDivisionError:
            get_logger("test").exception("Something failed")

    assert "PRETTY TRACEBACK" in out.getvalue()


def test_json_logging_keeps_the_traceback_as_text() -> None:
    out = io.StringIO()
    setup_logging(Settings(ENV="test"), stream=out)

    try:
        raise ZeroDivisionError("boom")
    except ZeroDivisionError:
        get_logger("test").exception("Something failed")

    assert '"exception": "Traceback' in out.getvalue()
    assert "ZeroDivisionError: boom" in out.getvalue()


def test_dev_tracebacks_never_show_local_variables() -> None:
    """Local variables can hold secrets such as API keys, so dev logs leave them out."""
    pytest.importorskip("rich")
    out = io.StringIO()
    setup_logging(Settings(ENV="dev"), stream=out)

    api_key = "secret-" + "value-123"  # joined at run time, so not in the source line
    try:
        raise ZeroDivisionError(f"boom {len(api_key)}")
    except ZeroDivisionError:
        get_logger("test").exception("Something failed")

    assert "ZeroDivisionError" in out.getvalue()
    assert "secret-value-123" not in out.getvalue()
