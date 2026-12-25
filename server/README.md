# sdcwatch telemetry collector

A small Cloudflare Worker with a D1 database. It receives the opt-in summaries
that `sdcwatch check --share` sends and shows a private dashboard. It does not
store IP addresses or request headers, and it does not log requests. See
[docs/TELEMETRY.md](../docs/TELEMETRY.md) for what a summary holds.

Plain JavaScript. No build step and no runtime dependencies.

## Deploy

Run these from this `server/` folder. Wrangler runs through `npx`, so there is
nothing to install by hand.

1. Log in to Cloudflare.

   ```
   npx wrangler login
   ```

2. Create the database. Copy the `database_id` it prints into `wrangler.toml`
   in place of the zeros.

   ```
   npx wrangler d1 create sdcwatch-telemetry
   ```

3. Create the tables.

   ```
   npx wrangler d1 execute sdcwatch-telemetry --remote --file=schema.sql
   ```

4. Set the dashboard password. Pick a long random string.

   ```
   npx wrangler secret put DASHBOARD_KEY
   ```

5. Deploy.

   ```
   npx wrangler deploy
   ```

Wrangler prints the Worker URL. It looks like
`https://sdcwatch-telemetry.<your-subdomain>.workers.dev`.

## Point the client at it

The report URL is the Worker URL plus `/v1/report`.

```
export SDCWATCH_TELEMETRY_URL=https://sdcwatch-telemetry.<your-subdomain>.workers.dev/v1/report
```

To make it the server for everyone who turns sharing on, set that URL in `sdcwatch/telemetry.py`.

## Dashboard

Open `https://sdcwatch-telemetry.<your-subdomain>.workers.dev/dashboard`.
The browser asks for a user name and password. Any user name works. The
password is your `DASHBOARD_KEY`. The same numbers are at `/dashboard.json`.

If `DASHBOARD_KEY` is not set, the dashboard returns 503.

## Quick test

This should return `HTTP 204`. It adds one test row, so delete it later if you care.

```
curl -s -o /dev/null -w "HTTP %{http_code}\n" -H "Content-Type: application/json" -d '{"schema":2,"install_id":"0123456789abcdef0123456789abcdef","sdcwatch_version":"0.3.0","self_test":true,"devices":[]}' https://sdcwatch-telemetry.<your-subdomain>.workers.dev/v1/report
```

## Endpoints

| Path | What it does |
|---|---|
| `POST /v1/report` | Stores one summary. 204 on success, 400 for bad JSON or fields, 413 over 64 KB |
| `GET /dashboard` | Private HTML dashboard (Basic auth) |
| `GET /dashboard.json` | Same numbers as JSON (Basic auth) |
| `GET /` | One line about the collector |
