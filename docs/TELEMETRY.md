# Result sharing (telemetry)

Sharing is off by default, and sdcwatch then sends nothing. If you turn it on, each health check sends a short anonymous summary of the run to https://sdcwatch-telemetry.sdcwatch.workers.dev. The full list of fields is below, and nothing else is sent.

Versions 0.3.1 to 0.3.3 shared by default. On those versions, turn it off as described below, or upgrade.

## Why it exists

Almost no data on how often GPUs fail silently is public, because the companies that have it do not want to talk about their fleets. If enough people share anonymous health check results, we can publish real failure rates by GPU model and age. That helps everyone pick hardware and plan checks.

## How to turn it on

- For one run: `sdcwatch check --share`
- For every check: `sdcwatch telemetry on` (saved in `~/.sdcwatch/config.json`) or `export SDCWATCH_TELEMETRY=1`
- To send to your own server instead: also `export SDCWATCH_TELEMETRY_URL=https://...`

To see the current setting and why: `sdcwatch telemetry`.

## How to turn it off again

Any one of these turns it off:

- `export SDCWATCH_TELEMETRY=0` (always wins, even over `--share`)
- `export DO_NOT_TRACK=1` (the common cross-tool switch, also always wins)
- `sdcwatch telemetry off` (undoes `sdcwatch telemetry on`)

## Where it goes

The server code is in `server/` in this repo: a Cloudflare Worker with a D1 database. It stores the summary and the time it arrived. It does not store the sender's IP address or any request header, and request logging is off.

## What a shared summary contains

This is the complete list. The code that builds it is `build_payload()` in `sdcwatch/telemetry.py`.

| Field | Example | Why |
|---|---|---|
| `schema` | `2` | Format version (2 since 0.2.0, which added `patterns` and `limits`) |
| `install_id` | `3f2a...` | A random UUID stored in `~/.sdcwatch/install_id`, so repeat runs from one machine are not double counted. Not derived from hardware or accounts. Delete the file to reset it. |
| `sdcwatch_version`, `backend`, `dtype`, `size`, `seconds_budget`, `threshold`, `threshold_source`, `clean_noise` | `0.2.0`, `triton`, `bf16`, `2048`, `120`, `0.056`, `calibrated`, `0.00087` | How the check was run. `dtype` lists every dtype checked, for example `bf16,fp16,fp32`. `threshold` is the loosest of the limits |
| `patterns`, `limits` | `["random"]`, `{"bf16/random": 0.056}` | The input patterns, and the checksum limit of each dtype and pattern |
| `self_test` | `false` | So deliberate bit flips are not counted as real faults |
| `software` | python, torch, triton, and CUDA or ROCm versions (`cuda` on NVIDIA, `rocm` on AMD since 0.3.0), OS name, CPU architecture | Failures can depend on drivers and libraries |
| `devices[]` | GPU model name, runs, TFLOP/s, worst ratio, checksum and repeat failure counts, whether the cross-GPU vote flagged it, pass or fail, whether it errored | The actual result |

## What it never contains

Hostnames, user names, IP addresses, file paths, GPU serial numbers or UUIDs, environment variables, model weights, or any of your data. GPU temperature, clock and power readings (0.2.0 and later) stay in your local report and are never shared. A server that receives a POST sees the sender's IP address, as with any web request. The project will not store it.
