"""Test-wide fixtures."""
import pytest


@pytest.fixture(autouse=True)
def _private_trace_file(tmp_path, monkeypatch):
    """Send trace records of every test to a temporary file, never to the real logs/traces.jsonl."""
    import formbuddy.trace as trace

    monkeypatch.setattr(trace, "TRACE_FILE", tmp_path / "traces.jsonl")
