import pytest


@pytest.fixture(autouse=True)
def _no_real_result_sharing(monkeypatch, tmp_path_factory):
    """Tests never send results to the real server and never touch ~/.sdcwatch."""
    monkeypatch.setenv("SDCWATCH_TELEMETRY", "0")
    monkeypatch.delenv("SDCWATCH_TELEMETRY_URL", raising=False)
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.setenv("SDCWATCH_HOME", str(tmp_path_factory.mktemp("sdcwatch_home")))
