"""Result sharing: when it is on, what it sends, and that it never breaks a check."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from sdcwatch import telemetry
from sdcwatch.cli import main
from sdcwatch.healthcheck import run_check


@pytest.fixture
def env(monkeypatch, tmp_path):
    for name in ("SDCWATCH_TELEMETRY", "SDCWATCH_TELEMETRY_URL", "DO_NOT_TRACK", "CI"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SDCWATCH_HOME", str(tmp_path))
    monkeypatch.setattr(telemetry, "DEFAULT_URL", None)
    return monkeypatch


@pytest.fixture(scope="module")
def rep():
    return run_check(seconds=0.2, size=32, dtype="fp32", backend="torch", device_type="cpu")


@pytest.fixture
def server():
    got = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1/report", got
    srv.shutdown()


def test_order_of_switches(env):
    assert telemetry.decide() == (False, "default")
    assert telemetry.enabled(flag=True) is True
    telemetry.write_config(notice_shown=True)  # written by 0.3.1 to 0.3.3, which shared by default
    assert telemetry.enabled() is False
    telemetry.write_config(telemetry=True)
    assert telemetry.enabled() is True
    telemetry.write_config(telemetry=False)
    assert telemetry.enabled() is False
    assert telemetry.enabled(flag=True) is True
    env.setenv("SDCWATCH_TELEMETRY", "1")
    assert telemetry.enabled() is True
    env.setenv("DO_NOT_TRACK", "1")
    assert telemetry.enabled(flag=True) is False
    env.delenv("DO_NOT_TRACK")
    env.setenv("SDCWATCH_TELEMETRY", "0")
    assert telemetry.enabled(flag=True) is False  # the env opt-out always wins


def test_a_default_check_sends_prints_and_stores_nothing(env, server, capsys, tmp_path):
    url, got = server
    env.setattr(telemetry, "DEFAULT_URL", url)
    assert main(["check", "--device", "cpu", "--seconds", "0.2", "--size", "32"]) == 0
    out, err = capsys.readouterr()
    assert got == [] and "hare" not in out + err
    assert list(tmp_path.iterdir()) == []  # not even an install ID


def test_turning_it_on_shares_each_check(env, rep, server):
    url, got = server
    env.setattr(telemetry, "DEFAULT_URL", url)
    assert main(["telemetry", "on"]) == 0
    assert "HTTP 204" in telemetry.maybe_share(rep)
    assert got == [telemetry.build_payload(rep)]


def test_opt_out_sends_nothing(env, rep, server):
    url, got = server
    env.setattr(telemetry, "DEFAULT_URL", url)
    assert main(["telemetry", "off"]) == 0
    assert telemetry.maybe_share(rep) is None
    env.setenv("DO_NOT_TRACK", "1")
    assert telemetry.maybe_share(rep, flag=True) is None
    assert got == []


def test_explicit_share_reports_status(env, rep, server):
    url, got = server
    env.setenv("SDCWATCH_TELEMETRY_URL", url)
    assert "HTTP 204" in telemetry.maybe_share(rep, flag=True)
    assert len(got) == 1


def test_a_dead_server_never_breaks_the_check(env, rep, capsys):
    env.setattr(telemetry, "DEFAULT_URL", "http://127.0.0.1:9/v1/report")
    env.setenv("SDCWATCH_TELEMETRY", "1")
    assert telemetry.maybe_share(rep, timeout=0.5) is None
    assert "not affected" in telemetry.maybe_share(rep, flag=True, timeout=0.5)


def test_status_command(env, capsys):
    assert main(["telemetry"]) == 0
    out = capsys.readouterr().out
    assert "OFF (default)" in out and "telemetry on" in out
    assert main(["telemetry", "on"]) == 0
    out = capsys.readouterr().out
    assert "ON" in out and "telemetry off" in out
    assert main(["telemetry", "off"]) == 0
    assert "OFF" in capsys.readouterr().out
