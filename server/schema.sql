-- sdcwatch telemetry tables. Safe to run more than once.

CREATE TABLE IF NOT EXISTS runs (
  id               INTEGER PRIMARY KEY,
  received_at      TEXT NOT NULL,        -- ISO 8601 UTC, set by the server
  install_id       TEXT NOT NULL,
  sdcwatch_version TEXT,
  backend          TEXT,
  dtype            TEXT,
  size             INTEGER,
  seconds_budget   REAL,
  self_test        INTEGER NOT NULL DEFAULT 0,
  gpu_count        INTEGER NOT NULL DEFAULT 0,
  failed_gpus      INTEGER NOT NULL DEFAULT 0,  -- status fail, not errored
  errored_gpus     INTEGER NOT NULL DEFAULT 0,
  os               TEXT,
  arch             TEXT,
  torch            TEXT,
  cuda             TEXT,
  rocm             TEXT,
  payload          TEXT NOT NULL          -- raw JSON as received
);

CREATE TABLE IF NOT EXISTS devices (
  id                INTEGER PRIMARY KEY,
  run_id            INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  model             TEXT,
  status            TEXT,
  iterations        INTEGER,
  tflops            REAL,
  max_ratio         REAL,
  checksum_failures INTEGER,
  repeat_mismatches INTEGER,
  cross_gpu_flag    INTEGER NOT NULL DEFAULT 0,
  errored           INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_runs_received_at ON runs(received_at);
CREATE INDEX IF NOT EXISTS idx_runs_install_id ON runs(install_id);
CREATE INDEX IF NOT EXISTS idx_devices_model ON devices(model);
CREATE INDEX IF NOT EXISTS idx_devices_run_id ON devices(run_id);
