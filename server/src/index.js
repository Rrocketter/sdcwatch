// sdcwatch anonymous results collector.
// Stores opt-in health check summaries in D1 and shows a private dashboard.
// It never stores the sender's IP address or any request header, and it
// does not log requests.

const MAX_BODY = 64 * 1024;
const MAX_DEVICES = 128;
const DOCS_URL = "https://github.com/Rrocketter/sdcwatch/blob/main/docs/TELEMETRY.md";

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const { pathname } = url;
    const method = request.method;
    try {
      if (pathname === "/v1/report" && method === "POST") return await handleReport(request, env);
      if (pathname === "/dashboard" && (method === "GET" || method === "HEAD")) {
        return await withAuth(request, env, async () => html(renderDashboard(await getStats(env))));
      }
      if (pathname === "/dashboard.json" && (method === "GET" || method === "HEAD")) {
        return await withAuth(request, env, async () => json(await getStats(env)));
      }
      if (pathname === "/" && (method === "GET" || method === "HEAD")) {
        return text(`This is the sdcwatch anonymous results collector. What it receives and why: ${DOCS_URL}\n`);
      }
      return text("Not found\n", 404);
    } catch (e) {
      return text("Server error\n", 500);
    }
  },
};

// ---------- responses ----------

function text(body, status = 200, headers = {}) {
  return new Response(body, {
    status,
    headers: { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-store", ...headers },
  });
}

function json(obj, status = 200) {
  return new Response(JSON.stringify(obj, null, 2), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store", "X-Robots-Tag": "noindex" },
  });
}

function html(body) {
  return new Response(body, {
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Robots-Tag": "noindex",
      "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'",
      "Referrer-Policy": "no-referrer",
    },
  });
}

// ---------- POST /v1/report ----------

async function handleReport(request, env) {
  const declared = Number(request.headers.get("Content-Length"));
  if (declared > MAX_BODY) return text("Body too large\n", 413);

  const ctype = (request.headers.get("Content-Type") || "").toLowerCase();
  if (!ctype.startsWith("application/json")) return text("Expected application/json\n", 400);

  const raw = await readLimited(request, MAX_BODY);
  if (raw === null) return text("Body too large\n", 413);

  let body;
  try {
    body = JSON.parse(raw);
  } catch {
    return text("Body is not valid JSON\n", 400);
  }

  const v = validate(body);
  if (v.error) return text(v.error + "\n", 400);

  const { run, devices } = v;
  const stmts = [
    env.DB.prepare(
      `INSERT INTO runs (received_at, install_id, sdcwatch_version, backend, dtype, size, seconds_budget,
         self_test, gpu_count, failed_gpus, errored_gpus, os, arch, torch, cuda, rocm, payload)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    ).bind(
      new Date().toISOString(), run.install_id, run.sdcwatch_version, run.backend, run.dtype, run.size,
      run.seconds_budget, run.self_test, run.gpu_count, run.failed_gpus, run.errored_gpus,
      run.os, run.arch, run.torch, run.cuda, run.rocm, JSON.stringify(body)
    ),
  ];
  // A D1 batch runs in one transaction, in order, so max(id) is the run inserted above.
  for (const d of devices) {
    stmts.push(
      env.DB.prepare(
        `INSERT INTO devices (run_id, model, status, iterations, tflops, max_ratio,
           checksum_failures, repeat_mismatches, cross_gpu_flag, errored)
         VALUES ((SELECT max(id) FROM runs), ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      ).bind(d.model, d.status, d.iterations, d.tflops, d.max_ratio,
             d.checksum_failures, d.repeat_mismatches, d.cross_gpu_flag, d.errored)
    );
  }
  await env.DB.batch(stmts);
  return new Response(null, { status: 204 });
}

// Read the body, but stop once it passes the limit. Returns null if too big.
async function readLimited(request, limit) {
  if (!request.body) return "";
  const reader = request.body.getReader();
  const chunks = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > limit) {
      await reader.cancel();
      return null;
    }
    chunks.push(value);
  }
  const all = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    all.set(c, off);
    off += c.byteLength;
  }
  return new TextDecoder().decode(all);
}

const isObj = (x) => x !== null && typeof x === "object" && !Array.isArray(x);
const str = (x, max = 64) => (typeof x === "string" ? x.slice(0, max) : typeof x === "number" ? String(x).slice(0, max) : null);
const num = (x) => (typeof x === "number" && Number.isFinite(x) ? x : null);
const int = (x) => (Number.isInteger(x) ? x : null);
const flag = (x) => (x === true ? 1 : 0);

function validate(b) {
  if (!isObj(b)) return { error: "Body must be a JSON object" };
  if (!Number.isInteger(b.schema) || b.schema < 2) return { error: "schema must be an integer >= 2" };
  if (typeof b.install_id !== "string" || !/^[A-Za-z0-9]{8,64}$/.test(b.install_id)) {
    return { error: "install_id must be 8 to 64 letters or digits" };
  }
  if (!Array.isArray(b.devices)) return { error: "devices must be an array" };
  if (b.devices.length > MAX_DEVICES) return { error: `devices may hold at most ${MAX_DEVICES} entries` };
  if (!b.devices.every(isObj)) return { error: "every entry in devices must be an object" };

  const sw = isObj(b.software) ? b.software : {};
  const devices = b.devices.map((d) => ({
    model: str(d.model, 128),
    status: str(d.status, 16),
    iterations: int(d.iterations),
    tflops: num(d.tflops),
    max_ratio: num(d.max_ratio),
    checksum_failures: int(d.checksum_failures),
    repeat_mismatches: int(d.repeat_mismatches),
    cross_gpu_flag: flag(d.cross_gpu_flag),
    errored: flag(d.errored),
  }));
  const run = {
    install_id: b.install_id,
    sdcwatch_version: str(b.sdcwatch_version, 32),
    backend: str(b.backend, 32),
    dtype: str(b.dtype, 64),
    size: int(b.size),
    seconds_budget: num(b.seconds_budget),
    self_test: flag(b.self_test),
    gpu_count: devices.length,
    failed_gpus: devices.filter((d) => d.status === "fail" && !d.errored).length,
    errored_gpus: devices.filter((d) => d.errored).length,
    os: str(sw.os, 32),
    arch: str(sw.arch ?? sw.machine, 32), // the client sends "machine"
    torch: str(sw.torch, 64),
    cuda: str(sw.cuda, 32),
    rocm: str(sw.rocm, 32),
  };
  return { run, devices };
}

// ---------- auth ----------

async function withAuth(request, env, handler) {
  const key = env.DASHBOARD_KEY;
  if (!key) return text("Dashboard is not configured (DASHBOARD_KEY is not set)\n", 503);
  if (!(await passwordOk(request.headers.get("Authorization"), key))) {
    return text("Unauthorized\n", 401, { "WWW-Authenticate": 'Basic realm="sdcwatch dashboard", charset="UTF-8"' });
  }
  return handler();
}

async function passwordOk(header, key) {
  if (!header || !header.startsWith("Basic ")) return false;
  let decoded;
  try {
    decoded = new TextDecoder().decode(Uint8Array.from(atob(header.slice(6).trim()), (c) => c.charCodeAt(0)));
  } catch {
    return false;
  }
  const i = decoded.indexOf(":");
  if (i < 0) return false;
  return safeEqual(decoded.slice(i + 1), key);
}

// Compare SHA-256 digests byte by byte, so timing does not depend on where they differ.
async function safeEqual(a, b) {
  const enc = new TextEncoder();
  const [ha, hb] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(a)),
    crypto.subtle.digest("SHA-256", enc.encode(b)),
  ]);
  const x = new Uint8Array(ha), y = new Uint8Array(hb);
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0;
}

// ---------- stats ----------

async function getStats(env) {
  const weekAgo = new Date(Date.now() - 7 * 864e5).toISOString();
  const q = (sql, ...args) => env.DB.prepare(sql).bind(...args);
  const real = "r.self_test = 0";
  const res = await env.DB.batch([
    q(`SELECT
         (SELECT COUNT(DISTINCT install_id) FROM runs) AS installs_total,
         (SELECT COUNT(DISTINCT install_id) FROM runs WHERE received_at >= ?1) AS installs_7d,
         (SELECT COUNT(*) FROM runs) AS runs_total,
         (SELECT COUNT(*) FROM runs WHERE received_at >= ?1) AS runs_7d,
         (SELECT COUNT(*) FROM devices) AS gpus_checked,
         (SELECT COUNT(*) FROM devices d JOIN runs r ON r.id = d.run_id
            WHERE ${real} AND d.status = 'fail' AND d.errored = 0) AS gpu_failures,
         (SELECT COUNT(*) FROM devices d JOIN runs r ON r.id = d.run_id
            WHERE ${real} AND d.errored = 1) AS gpu_errors`, weekAgo),
    q(`SELECT d.model, COUNT(DISTINCT d.run_id) AS runs, COUNT(*) AS devices,
              SUM(d.status = 'fail' AND d.errored = 0) AS failures, SUM(d.errored) AS errored
       FROM devices d JOIN runs r ON r.id = d.run_id WHERE ${real}
       GROUP BY d.model ORDER BY devices DESC LIMIT 200`),
    q(`SELECT sdcwatch_version AS version, COUNT(*) AS runs, COUNT(DISTINCT install_id) AS installs
       FROM runs GROUP BY sdcwatch_version ORDER BY runs DESC LIMIT 100`),
    q(`SELECT os, arch, COUNT(*) AS runs, COUNT(DISTINCT install_id) AS installs
       FROM runs GROUP BY os, arch ORDER BY runs DESC LIMIT 100`),
    q(`SELECT backend, COUNT(*) AS runs, COUNT(DISTINCT install_id) AS installs
       FROM runs GROUP BY backend ORDER BY runs DESC LIMIT 100`),
    q(`SELECT received_at AS time, substr(install_id, 1, 8) AS install, sdcwatch_version AS version,
              backend, gpu_count AS gpus, failed_gpus, errored_gpus, self_test
       FROM runs ORDER BY id DESC LIMIT 50`),
    q(`SELECT d.model, r.received_at AS time, d.status, d.errored, d.checksum_failures,
              d.repeat_mismatches, d.cross_gpu_flag
       FROM devices d JOIN runs r ON r.id = d.run_id
       WHERE ${real} AND (d.status = 'fail' OR d.errored = 1)
       ORDER BY d.id DESC LIMIT 50`),
  ]);
  const rows = (i) => res[i].results || [];
  return {
    generated_at: new Date().toISOString(),
    totals: rows(0)[0],
    by_model: rows(1).map((m) => {
      const checked = m.devices - m.errored;
      return { ...m, failure_rate: checked > 0 ? m.failures / checked : null };
    }),
    by_version: rows(2),
    by_os_arch: rows(3),
    by_backend: rows(4),
    recent_runs: rows(5).map((r) => ({ ...r, self_test: !!r.self_test, result: runResult(r) })),
    recent_failures: rows(6).map((f) => ({ ...f, errored: !!f.errored, cross_gpu_flag: !!f.cross_gpu_flag })),
  };
}

function runResult(r) {
  const parts = [];
  if (r.failed_gpus) parts.push(`fail (${r.failed_gpus})`);
  if (r.errored_gpus) parts.push(`error (${r.errored_gpus})`);
  const res = parts.length ? parts.join(", ") : "pass";
  return r.self_test ? `self test: ${res}` : res;
}

// ---------- HTML ----------

function esc(v) {
  if (v === null || v === undefined) return "";
  return String(v).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

const pct = (x) => (x === null || x === undefined ? "n/a" : (x * 100).toFixed(2) + "%");
const yesno = (b) => (b ? "yes" : "no");

function table(title, cols, rows) {
  const head = cols.map((c) => `<th>${esc(c[0])}</th>`).join("");
  const body = rows.length
    ? rows.map((r) => "<tr>" + cols.map((c) => `<td>${esc(c[1](r))}</td>`).join("") + "</tr>").join("\n")
    : `<tr><td colspan="${cols.length}" class="none">No data yet</td></tr>`;
  return `<h2>${esc(title)}</h2>\n<div class="wrap"><table><thead><tr>${head}</tr></thead><tbody>\n${body}\n</tbody></table></div>`;
}

function renderDashboard(s) {
  const t = s.totals || {};
  const cards = [
    ["Unique installs", t.installs_total],
    ["Installs, last 7 days", t.installs_7d],
    ["Total runs", t.runs_total],
    ["Runs, last 7 days", t.runs_7d],
    ["GPUs checked", t.gpus_checked],
    ["GPU failures (no self tests)", t.gpu_failures],
    ["GPU errors (no self tests)", t.gpu_errors],
  ].map(([k, v]) => `<div class="card"><div class="num">${esc(v ?? 0)}</div><div class="lbl">${esc(k)}</div></div>`).join("");

  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>sdcwatch results</title>
<style>
:root { color-scheme: light dark; --bg: #fff; --fg: #1a1a1a; --mute: #666; --line: #ddd; --card: #f5f5f5; }
@media (prefers-color-scheme: dark) { :root { --bg: #111; --fg: #e6e6e6; --mute: #999; --line: #333; --card: #1c1c1c; } }
body { background: var(--bg); color: var(--fg); font: 15px/1.45 system-ui, sans-serif; margin: 0 auto; padding: 1.5rem; max-width: 1100px; }
h1 { margin: 0 0 .2rem; font-size: 1.5rem; } h2 { margin-top: 2rem; font-size: 1.1rem; }
.sub { color: var(--mute); margin: 0 0 1rem; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: .6rem; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: .7rem; }
.num { font-size: 1.5rem; font-weight: 600; } .lbl { color: var(--mute); font-size: .85rem; }
.wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: .9rem; }
th, td { text-align: left; padding: .35rem .6rem; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { color: var(--mute); font-weight: 600; } .none { color: var(--mute); }
</style></head><body>
<h1>sdcwatch results</h1>
<p class="sub">Generated ${esc(s.generated_at)} UTC. Times are UTC. Failure rates leave out self tests and errored GPUs.</p>
<div class="cards">${cards}</div>
${table("By GPU model (no self tests)", [
  ["Model", (r) => r.model], ["Runs", (r) => r.runs], ["Devices", (r) => r.devices],
  ["Failures", (r) => r.failures], ["Errored", (r) => r.errored], ["Failure rate", (r) => pct(r.failure_rate)],
], s.by_model)}
${table("Recent failures (no self tests)", [
  ["Time", (r) => r.time], ["Model", (r) => r.model], ["Status", (r) => (r.errored ? "error" : r.status)],
  ["Checksum failures", (r) => r.checksum_failures], ["Repeat mismatches", (r) => r.repeat_mismatches],
  ["Cross-GPU flag", (r) => yesno(r.cross_gpu_flag)],
], s.recent_failures)}
${table("By sdcwatch version", [["Version", (r) => r.version], ["Runs", (r) => r.runs], ["Installs", (r) => r.installs]], s.by_version)}
${table("By OS and arch", [["OS", (r) => r.os], ["Arch", (r) => r.arch], ["Runs", (r) => r.runs], ["Installs", (r) => r.installs]], s.by_os_arch)}
${table("By backend", [["Backend", (r) => r.backend], ["Runs", (r) => r.runs], ["Installs", (r) => r.installs]], s.by_backend)}
${table("Last 50 runs", [
  ["Time", (r) => r.time], ["Install", (r) => r.install], ["Version", (r) => r.version],
  ["Backend", (r) => r.backend], ["GPUs", (r) => r.gpus], ["Result", (r) => r.result],
], s.recent_runs)}
</body></html>`;
}
