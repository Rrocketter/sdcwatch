# Result sharing (telemetry)

sdcwatch sends nothing anywhere by default.

## Why it exists

Almost no data on how often GPUs fail silently is public, because the companies that have it do not want to talk about their fleets. If enough people share anonymous health check results, we can publish real failure rates by GPU model and age. That helps everyone pick hardware and plan checks.

## How to turn it on

- For one run: `sdcwatch check --share`
- For every run: `export SDCWATCH_TELEMETRY=1`
- To force it off, even with `--share`: `export SDCWATCH_TELEMETRY=0`
- To see the current setting: `sdcwatch telemetry`

There is no collection server yet. When sharing is on and `SDCWATCH_TELEMETRY_URL` is not set, sdcwatch prints the full summary instead of sending it, so you can read it and paste it into a GitHub issue yourself.

## What a shared summary contains

This is the complete list. The code that builds it is `build_payload()` in `sdcwatch/telemetry.py`.

| Field | Example | Why |
|---|---|---|
| `schema` | `1` | Format version |
| `install_id` | `3f2a...` | A random UUID stored in `~/.sdcwatch/install_id`, so repeat runs from one machine are not double counted. Not derived from hardware or accounts. Delete the file to reset it. |
| `sdcwatch_version`, `backend`, `dtype`, `size`, `seconds_budget`, `threshold` | `0.1.0`, `triton`, `bf16`, `2048`, `120`, `8` | How the check was run |
| `self_test` | `false` | So deliberate bit flips are not counted as real faults |
| `software` | python, torch, triton, CUDA versions, OS name, CPU architecture | Failures can depend on drivers and libraries |
| `devices[]` | GPU model name, runs, TFLOP/s, worst ratio, checksum and repeat failure counts, whether the cross-GPU vote flagged it, pass or fail, whether it errored | The actual result |

## What it never contains

Hostnames, user names, IP addresses, file paths, GPU serial numbers or UUIDs, environment variables, model weights, or any of your data. A server that receives a POST sees the sender's IP address, as with any web request. The project will not store it.
