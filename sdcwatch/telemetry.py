"""Opt-in result sharing. Off unless you turn it on. See docs/TELEMETRY.md.

When it is on, sdcwatch builds a small anonymous summary of a health check
(GPU model names, pass/fail counts, software versions) and either sends it to
SDCWATCH_TELEMETRY_URL or, if no URL is set, prints it so you can paste it into
a GitHub issue. It never sends hostnames, user names, file paths, serial
numbers, or model data. (A server that receives it sees your IP address, as
with any web request.)

Turn it on for one run with `sdcwatch check --share`, or for every run with
SDCWATCH_TELEMETRY=1. SDCWATCH_TELEMETRY=0 always wins and turns it off.
"""
from __future__ import annotations

import json
import os
import urllib.request
import uuid
from pathlib import Path
from typing import Optional

from .healthcheck import Report

SCHEMA = 2  # 2: patterns, limits
CONFIG_DIR = Path(os.environ.get("SDCWATCH_HOME", Path.home() / ".sdcwatch"))


def enabled(flag: bool = False) -> bool:
    env = os.environ.get("SDCWATCH_TELEMETRY", "").strip().lower()
    if env in ("0", "false", "off", "no"):
        return False
    return flag or env in ("1", "true", "on", "yes")


def install_id() -> str:
    """A random ID, made once per machine user, so repeat runs can be counted.

    It is a random UUID, not derived from any hardware or account. Delete
    ~/.sdcwatch/install_id to get a new one.
    """
    path = CONFIG_DIR / "install_id"
    try:
        return path.read_text().strip()
    except OSError:
        pass
    new = uuid.uuid4().hex
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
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


def share(rep: Report, url: Optional[str] = None, timeout: float = 3.0) -> str:
    """Send the payload, or print it if no URL is set. Never raises."""
    payload = build_payload(rep)
    text = json.dumps(payload, indent=2)
    url = url or os.environ.get("SDCWATCH_TELEMETRY_URL")
    if not url:
        return ("Result sharing is on, but no server is set (SDCWATCH_TELEMETRY_URL).\n"
                "This is the full anonymous summary. To share it, paste it into a\n"
                "'Share your results' issue on GitHub:\n\n" + text)
    try:
        req = urllib.request.Request(url, data=text.encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return f"Shared anonymous results with {url} (HTTP {resp.status})."
    except Exception as e:
        return f"Could not share results ({type(e).__name__}). The check result above is not affected."
