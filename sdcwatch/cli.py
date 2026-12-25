"""Command line: `sdcwatch check`, `sdcwatch selftest`, `sdcwatch burnin`, `sdcwatch replay`, `sdcwatch telemetry`."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .healthcheck import PATTERNS as PATTERN_NAMES


def _pattern_list(text: str) -> list:
    names = list(PATTERN_NAMES) if text.strip() == "all" else [t.strip() for t in text.split(",") if t.strip()]
    bad = [n for n in names if n not in PATTERN_NAMES]
    if bad or not names:
        raise argparse.ArgumentTypeError(f"unknown pattern {', '.join(bad) or text!r} "
                                         f"(use all, or a comma-separated list of {', '.join(PATTERN_NAMES)})")
    return list(dict.fromkeys(names))


def _add_check_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--seconds", type=float, default=120.0, help="time budget for the whole check (default 120)")
    p.add_argument("--quick", action="store_true", help="15 second check")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32", "all"], default=None,
                   help="number format, or all to check every one in the same run "
                        "(default bf16 with the Triton backend, fp32 with the torch backend)")
    p.add_argument("--size", type=int, default=None, help="matrix size (default 2048 on GPU, 256 on CPU)")
    p.add_argument("--backend", choices=["auto", "triton", "torch"], default="auto")
    p.add_argument("--device", choices=["cuda", "cpu", "mps"], default=None,
                   help="device type (default: the GPUs PyTorch sees; the CPU is only tested with --device cpu)")
    p.add_argument("--gpus", default=None, help="comma-separated GPU indices to check (default: all visible)")
    p.add_argument("--threshold", type=float, default=None,
                   help="checksum limit in fp32 noise units (default: 8x the clean noise measured at the start, at most 8)")
    p.add_argument("--patterns", type=_pattern_list, default=None, metavar="LIST",
                   help="input patterns: all, or a comma-separated list of " + ", ".join(PATTERN_NAMES)
                   + " (default: random)")
    p.add_argument("--json", metavar="PATH", default=None, help="also write the full report as JSON")


def _run(args, inject_on=None):
    from .backends import get_backend
    from .healthcheck import format_report, run_check
    seconds = 15.0 if args.quick else args.seconds
    dtype = args.dtype or ("bf16" if get_backend(args.backend, args.device).name == "triton" else "fp32")
    gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else None
    rep = run_check(seconds=seconds, size=args.size, dtype=dtype, backend=args.backend,
                    device_type=args.device, devices=gpus, threshold=args.threshold, inject_on=inject_on,
                    patterns=args.patterns)
    print(format_report(rep))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rep.to_dict(), fh, indent=2)
        print(f"Report written to {args.json}")
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sdcwatch", description="Find GPUs that compute wrong answers silently.")
    ap.add_argument("--version", action="version", version=f"sdcwatch {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("check", help="run the active health check on every GPU")
    _add_check_args(pc)
    pc.add_argument("--share", action="store_true",
                    help="share an anonymous summary of this run (see docs/TELEMETRY.md)")

    ps = sub.add_parser("selftest", help="flip one bit on purpose and confirm the check catches it")
    _add_check_args(ps)
    ps.add_argument("--inject-gpu", type=int, default=None, help="device to corrupt (default: the first)")

    pb = sub.add_parser("burnin", help="run check cycles for hours, as for a new node")
    pb.add_argument("--hours", type=float, default=1.0, help="how long to run (default 1); the last cycle finishes")
    pb.add_argument("--cycle-minutes", type=float, default=5.0, help="length of one check cycle (default 5)")
    pb.add_argument("--sizes", default="1024,2048,4096",
                    help="matrix sizes, one per cycle in turn (default 1024,2048,4096)")
    pb.add_argument("--dtype", choices=["bf16", "fp16", "fp32", "all"], default="all")
    pb.add_argument("--patterns", type=_pattern_list, default=None, metavar="LIST", help="input patterns (default: all)")
    pb.add_argument("--backend", choices=["auto", "triton", "torch"], default="auto")
    pb.add_argument("--device", choices=["cuda", "cpu", "mps"], default=None,
                    help="device type (default: the GPUs PyTorch sees; the CPU is only tested with --device cpu)")
    pb.add_argument("--gpus", default=None, help="comma-separated GPU indices (default: all visible)")
    pb.add_argument("--keep-going", action="store_true", help="do not stop at the first failing cycle")
    pb.add_argument("--jsonl", metavar="PATH", default=None, help="append one JSON line per cycle to this file")
    pb.add_argument("--json", metavar="PATH", default=None, help="write the summary as JSON")

    pr = sub.add_parser("replay", help="rerun matmul inputs saved from a real job on every GPU")
    pr.add_argument("path", help="folder written by sdcwatch.Capture (subfolders are read too)")
    pr.add_argument("--seconds", type=float, default=120.0,
                    help="time for the repeated runs, shared by all captures (default 120)")
    pr.add_argument("--device", choices=["cuda", "cpu", "mps"], default=None,
                    help="device type (default: the GPUs PyTorch sees; the CPU is only tested with --device cpu)")
    pr.add_argument("--gpus", default=None, help="comma-separated GPU indices (default: all visible)")
    pr.add_argument("--json", metavar="PATH", default=None, help="also write the full report as JSON")
    pr.set_defaults(backend="auto")

    pt = sub.add_parser("telemetry", help="show or change anonymous result sharing (status, on, off)")
    pt.add_argument("action", choices=["status", "on", "off"], nargs="?", default="status")

    args = ap.parse_args(argv)

    if args.cmd == "telemetry":
        from . import telemetry
        if args.action in ("on", "off"):
            if not telemetry.write_config(telemetry=args.action == "on", notice_shown=True):
                print(f"sdcwatch: could not write {telemetry.config_dir() / 'config.json'}", file=sys.stderr)
                return 2
        print(telemetry.status_text())
        return 0

    try:
        from .hardware import resolve_device
        args.device = resolve_device(args.device, args.backend)  # before any output: no accelerator, no check
        if args.cmd == "burnin":
            from .burnin import format_cycle, format_summary, run_burnin
            sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
            gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else None
            print(f"sdcwatch {__version__} burn-in: {args.hours:g} h, {args.cycle_minutes:g} min cycles, "
                  f"sizes {', '.join(map(str, sizes))}, dtype {args.dtype}. Ctrl-C stops it with a summary.")
            summary = run_burnin(args.hours, args.cycle_minutes * 60, sizes, args.dtype, args.patterns, args.backend,
                                 args.device, gpus, args.keep_going, args.jsonl,
                                 on_cycle=lambda rec, rep: print(format_cycle(rec, rep), flush=True))
            print(format_summary(summary))
            if args.json:
                with open(args.json, "w") as fh:
                    json.dump(summary.to_dict(), fh, indent=2)
            return 1 if not summary.ok else (130 if summary.interrupted else 0)

        if args.cmd == "replay":  # never shared: captures and their results stay on this machine
            from .replay import format_replay, run_replay
            code = 2
            try:
                gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else None
                rep = run_replay(args.path, args.seconds, args.device, gpus)
                code = rep.exit_code or 2  # until the end, so that a report that cannot be written is not a pass
                print(format_replay(rep))
                if args.json:
                    with open(args.json, "w") as fh:
                        json.dump(rep.to_dict(), fh, indent=2)
                return rep.exit_code
            except Exception as e:  # exit code 1 only ever means that a GPU failed
                print(f"sdcwatch: {type(e).__name__ + ': ' if not isinstance(e, RuntimeError) else ''}{e}", file=sys.stderr)
                return code

        if args.cmd == "selftest":
            from .backends import get_backend
            from .healthcheck import device_label
            devs = get_backend(args.backend, args.device).devices()
            if args.gpus:
                keep = {int(g) for g in args.gpus.split(",")}
                devs = [d for d in devs if d.index in keep]
            target = args.inject_gpu if args.inject_gpu is not None else (devs[0].index if devs else 0)
            if args.seconds == 120.0 and not args.quick:
                args.quick = True
            rep = _run(args, inject_on=target)
            flagged = [d.index for d in rep.devices if d.status == "fail"]
            hit = next((d for d in rep.devices if d.index == target), None)
            groups = list(rep.limits)
            missed = [g for g in groups if hit is None or not hit.by_pattern.get(g, {}).get("checksum_failures")]
            where_run = device_label(rep.device_type, target)
            cpu_note = " No GPU was tested." if rep.device_type == "cpu" else ""
            by_repeat = hit is not None and hit.repeat_mismatches > 0
            if flagged == [target] and not missed:
                tests = "checksum" + (" and repeat test" if by_repeat else "")
                where = f" in all {len(groups)} patterns" if len(groups) > 1 else ""
                print(f"\nSelf-test PASSED: the flipped bit was caught by the {tests}{where} on {where_run}, "
                      f"and no other device was flagged.{cpu_note}")
                return 0
            if flagged == [target]:
                print(f"\nSelf-test FAILED: {where_run} was flagged, but the checksum missed the flipped bit "
                      f"in {', '.join(missed)} (only the repeat test caught it). "
                      "Please report this with the output above.")
                return 1
            print("\nSelf-test FAILED: the check did not flag exactly the corrupted device.")
            return 1

        rep = _run(args)
        from . import telemetry
        line = telemetry.maybe_share(rep, flag=args.share)
        if line:
            print()
            print(line)
        return 0 if rep.ok else 1
    except RuntimeError as e:
        print(f"sdcwatch: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
