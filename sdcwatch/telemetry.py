"""Anonymous result sharing. See docs/TELEMETRY.md.

After a health check, sdcwatch can send a small anonymous summary of the run
(GPU model names, pass/fail counts, software versions) to the project's
results server. It never sends hostnames, user names, file paths, serial
numbers, or model data. (A server that receives it sees your IP address, as
with any web request. The project's server does not store it.)

Sharing is on by default once a server is set (DEFAULT_URL below, or
SDCWATCH_TELEMETRY_URL). Any one of these turns it off:

    export SDCWATCH_TELEMETRY=0
    export DO_NOT_TRACK=1
    sdcwatch telemetry off          (saved in ~/.sdcwatch/config.json)

It is also off in CI (when the CI environment variable is set), unless
SDCWATCH_TELEMETRY=1 or --share asks for it.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
import uuid
from pathlib import Path
from typing import Optional

from .healthcheck import Report

SCHEMA = 2  # 2: patterns, limits

# The project's results server. None means no server yet: then a default run
# sends nothing, and an explicit --share prints the summary instead.
DEFAULT_URL: Optional[str] = "https://sdcwatch-telemetry.sdcwatch.workers.dev/v1/report"

_OFF = ("0", "false", "off", "no")
_ON = ("1", "true", "on", "yes")


def config_dir() -> Path:
    return Path(os.environ.get("SDCWATCH_HOME", Path.home() / ".sdcwatch"))


def _config_path() -> Path:
    return config_dir() / "config.json"


def read_config() -> dict:
    try:
        data = json.loads(_config_path().read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_config(**changes) -> bool:
    """Merge changes into ~/.sdcwatch/config.json. Returns False if it can't be written."""
    data = read_config()
    data.update(changes)
    try:
        config_dir().mkdir(parents=True, exist_ok=True)
        _config_path().write_text(json.dumps(data, indent=2) + "\n")
        return True
    except OSError:
        return False


def server_url() -> Optional[str]:
    return os.environ.get("SDCWATCH_TELEMETRY_URL") or DEFAULT_URL


def decide(flag: bool = False) -> tuple[bool, str]:
    """Whether to share this run, and why. Checked in this order:

    1. SDCWATCH_TELEMETRY=0 or DO_NOT_TRACK=1: off. These always win.
    2. --share or SDCWATCH_TELEMETRY=1: on.
    3. `sdcwatch telemetry off` / `on` saved in ~/.sdcwatch/config.json.
    4. CI environment variable set: off.
    5. Otherwise on (the default).
    """
    env = os.environ.get("SDCWATCH_TELEMETRY", "").strip().lower()
    dnt = os.environ.get("DO_NOT_TRACK", "").strip().lower()
    if env in _OFF:
        return False, "SDCWATCH_TELEMETRY=0"
    if dnt and dnt not in _OFF:
        return False, "DO_NOT_TRACK is set"
    if flag:
        return True, "--share"
    if env in _ON:
        return True, "SDCWATCH_TELEMETRY=1"
    saved = read_config().get("telemetry")
    if saved is False:
        return False, "turned off with `sdcwatch telemetry off`"
    if saved is True:
        return True, "turned on with `sdcwatch telemetry on`"
    if os.environ.get("CI", "").strip().lower() not in ("", *_OFF):
        return False, "running in CI"
    return True, "default"


def enabled(flag: bool = False) -> bool:
    return decide(flag)[0]


def install_id() -> str:
    """A random ID, made once per machine user, so repeat runs can be counted.

    It is a random UUID, not derived from any hardware or account. Delete
    ~/.sdcwatch/install_id to get a new one.
    """
    path = config_dir() / "install_id"
    try:
        return path.read_text().strip()
    except OSError:
        pass
    new = uuid.uuid4().hex
    try:
        config_dir().mkdir(parents=True, exist_ok=True)
        path.write_text(new)
    except OSError:
        pass  # read-only home: use a one-off ID
    return new


def build_payload(rep: Report) -> dict:
    """Everything that would be shared. Nothing else is ever sent."""
    return {
        "schema": SCHEMA,
        "install_id": install_id(),
        "sdcwatch_version": rep.sdcwatch_version,
        "backend": rep.backend,
        "dtype": rep.dtype,
        "size": rep.size,
        "seconds_budget": rep.seconds_budget,
        "threshold": rep.threshold,
        "threshold_source": rep.threshold_source,
        "patterns": list(rep.patterns),
        "limits": dict(rep.limits),
        "clean_noise": rep.clean_noise,
        "self_test": rep.injected_on is not None,
        "software": dict(rep.host),
        "devices": [{
            "model": d.name,
            "iterations": d.iterations,
            "tflops": round(d.tflops, 2),
            "max_ratio": d.max_ratio if d.max_ratio == d.max_ratio and d.max_ratio != float("inf") else None,
            "checksum_failures": d.checksum_failures,
            "repeat_mismatches": d.repeat_mismatches,
            "cross_gpu_flag": d.vote_flagged,
            "status": d.status,
            "errored": d.error is not None,
        } for d in rep.devices],
    }


NOTICE = ("sdcwatch shares an anonymous summary of each check (GPU model, pass/fail, versions) "
          "to help measure how often GPUs fail silently. Nothing that identifies you or your machine is sent. "
          "Turn it off with SDCWATCH_TELEMETRY=0 or `sdcwatch telemetry off`. "
          "Details: https://github.com/Rrocketter/sdcwatch/blob/main/docs/TELEMETRY.md")


def _notice_once() -> None:
    """Print the notice to stderr the first time a default run shares.

    0.3.1 to 0.3.3 saved "notice_shown". 0.3.4 turned sharing off, so those
    users are told again, under a new name.
    """
    if read_config().get("default_on_notice"):
        return
    print(NOTICE, file=sys.stderr)
    write_config(default_on_notice=True)


def post(payload: dict, url: str, timeout: float = 3.0) -> int:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": f"sdcwatch/{payload.get('sdcwatch_version', '')}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status


def maybe_share(rep: Report, flag: bool = False, url: Optional[str] = None,
                timeout: float = 3.0) -> Optional[str]:
    """Share this run if sharing is on. Returns a line to print, or None. Never raises.

    A default run with no server set does nothing at all. An explicit --share
    with no server prints the summary so it can be pasted into a GitHub issue.
    """
    try:
        on, why = decide(flag)
        if not on:
            return None
        explicit = why != "default"
        url = url or server_url()
        if not url:
            if not explicit:
                return None
            return ("Result sharing is on, but no server is set (SDCWATCH_TELEMETRY_URL).\n"
                    "This is the full anonymous summary. To share it, paste it into a\n"
                    "'Share your results' issue on GitHub:\n\n" + json.dumps(build_payload(rep), indent=2))
        if not explicit:
            _notice_once()
        status = post(build_payload(rep), url, timeout)
        return f"Shared anonymous results (HTTP {status})." if explicit else None
    except Exception as e:  # sharing must never break a check
        return f"Could not share results ({type(e).__name__}). The check result above is not affected." \
            if flag else None


def share(rep: Report, url: Optional[str] = None, timeout: float = 3.0) -> str:
    """Older API: share this run as if --share was given."""
    return maybe_share(rep, flag=True, url=url, timeout=timeout) or ""


def status_text() -> str:
    on, why = decide()
    url = server_url()
    lines = [f"Result sharing: {'ON' if on else 'OFF'} ({why})."]
    if on and not url:
        lines.append("No results server is set yet, so a normal run sends nothing.")
    elif url:
        lines.append(f"Server: {url}")
    lines.append("Turn off: SDCWATCH_TELEMETRY=0, DO_NOT_TRACK=1, or `sdcwatch telemetry off`.")
    lines.append("What is sent, field by field: docs/TELEMETRY.md (build_payload() in sdcwatch/telemetry.py).")
    return "\n".join(lines)
