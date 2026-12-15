# Contributing

Thanks for looking. Bug reports, results from real hardware, and new backends are the most useful contributions right now.

## Set up

```bash
git clone https://github.com/Rrocketter/sdcwatch && cd sdcwatch
pip install -e ".[dev]"
```

## Run the tests

On any machine (CPU, a few seconds; the Triton tests are skipped):

```bash
python -m pytest -q
```

The Triton kernel on CPU, through the Triton interpreter (about a minute):

```bash
TRITON_INTERPRET=1 python -m pytest -q
```

On an NVIDIA GPU (real kernels):

```bash
python -m pytest -q
sdcwatch selftest --quick
```

CI runs the first two on every push. The container workflow builds the Docker image and runs the self-test inside it when the package or the Dockerfile changes.

To test 0.2.0 on GPUs before a release, run `scripts/run_v020_gpu_check.sh`. It writes one results file.

## Add a backend for new hardware

1. Subclass `Backend` in `sdcwatch/backends/base.py`. You need four methods: `devices()`, `prepare(w)`, `checked_matmul(x, w, state, fault)`, and optionally `synchronize(device)`.
2. `checked_matmul` returns the output and the worst checksum ratio in fp32 noise units. Clean runs must stay well below 1. It must also apply the `InjectedFault` when one is passed, so `sdcwatch selftest` works on your hardware.
   Optionally, also implement `checked_matmul_into(x, w, state, res, slot, fault)`. It writes the ratio into `res[slot]` on the device without waiting for it, so the health check can read many runs with one sync. If you change one of the two methods, change the other too.
3. Register it in `get_backend()` in `sdcwatch/backends/__init__.py`.
4. Add tests next to the ones in `tests/test_healthcheck.py`.

## Ground rules

- Keep the health check read-only and root-free. See `docs/DESIGN.md` section 11.
- Anything that sends data off a machine must be opt-in and listed in `docs/TELEMETRY.md`.
- Every new detector needs a fault-injection test showing it catches something, and a clean-run test showing it does not raise false alarms.
