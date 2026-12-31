"""Tests for the tracing switch (PHOENIX__ENABLED).

Tracing is off unless switched on, and when off nothing is exported, so there
are no "connection refused" errors from a Phoenix server that isn't running.
"""

from __future__ import annotations

import importlib
import logging

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

from genai_template.main import create_app
from genai_template.observability import tracing
from genai_template.observability.tracing import setup_tracing, shutdown_tracing, start_span
from genai_template.settings import PhoenixSettings, Settings


def test_tracing_is_off_by_default() -> None:
    assert PhoenixSettings().enabled is False


def test_importing_main_does_not_build_the_app() -> None:
    """main.py only defines create_app(); importing it starts nothing."""
    main = importlib.import_module("genai_template.main")
    assert not hasattr(main, "app")


def test_app_with_tracing_off_starts_no_exporter(caplog: pytest.LogCaptureFixture) -> None:
    """With tracing off, no exporter is created and spans go nowhere, quietly."""
    caplog.set_level(logging.DEBUG)

    app = create_app(Settings(ENV="dev", AUTH__MODE="dev", llm={"model": "test"}))
    with start_span("test-span", {"key": "value"}) as span:
        assert not span.is_recording()

    assert tracing._tracer_provider is None
    assert not isinstance(trace.get_tracer_provider(), TracerProvider)
    assert not getattr(app, "_is_instrumented_by_opentelemetry", False)
    assert "export" not in caplog.text.lower()


def test_tracing_turns_on_with_one_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """PHOENIX__ENABLED=true builds an exporter (without sending anything yet)."""
    # OpenTelemetry lets the global provider be set only once per process, so
    # keep this test from changing it for the other tests.
    monkeypatch.setattr(trace, "set_tracer_provider", lambda provider: None)
    settings = Settings.model_validate({"phoenix": {"enabled": True}})
    try:
        provider = setup_tracing(settings)
        assert isinstance(provider, TracerProvider)
    finally:
        shutdown_tracing()
