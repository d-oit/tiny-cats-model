/**
 * Mock remote generator API used by Playwright E2E tests.
 *
 * Implements the shared API contract:
 *   POST /generate  JSON { breed_index: 0..12, seed: number|null }
 *   Authorization: Bearer <token>
 * Success returns raw PNG bytes plus `X-Seed` and `X-Generation-Seconds`.
 * Token drives behavior so tests can exercise every user-visible path:
 *   test-token  -> success (fast)
 *   slow-token  -> success after 2.5s (for "disabled while waiting" assertions)
 *   quota-token -> 429 daily limit
 *   anything else -> 401 invalid token
 */

import http from "node:http";

const args = process.argv.slice(2);
const portIndex = args.indexOf("--port");
const PORT = Number(
  portIndex >= 0 ? args[portIndex + 1] : process.env.PLAYWRIGHT_MOCK_API_PORT ?? 8787
);

const ALLOWED_ORIGIN = "http://127.0.0.1:5174";
const TOKEN = "test-token";
const SLOW_TOKEN = "slow-token";
const QUOTA_TOKEN = "quota-token";
const MAX_SEED = 4294967295;
const SERVER_CHOSEN_SEED = 7;
const SLOW_DELAY_MS = 2500;

// Minimal valid 16x16 red PNG.
const PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAAFElEQVR42mP8z8BQz0AEYBxVSF+FAP2CB/90nZ0/AAAAAElFTkSuQmCC";
const PNG_BYTES = Buffer.from(PNG_BASE64, "base64");

function setCors(res, origin) {
  res.setHeader(
    "Access-Control-Allow-Origin",
    origin === ALLOWED_ORIGIN ? origin : "*"
  );
  res.setHeader("Access-Control-Expose-Headers", "x-seed, x-generation-seconds");
  res.setHeader("Access-Control-Allow-Headers", "authorization, content-type");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
}

function sendJson(res, status, body) {
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(body));
}

const server = http.createServer((req, res) => {
  const origin = req.headers.origin;

  if (req.method === "OPTIONS") {
    setCors(res, origin);
    res.writeHead(204);
    res.end();
    return;
  }

  if (req.url === "/health" && req.method === "GET") {
    sendJson(res, 200, { ok: true });
    return;
  }

  if (req.url === "/generate" && req.method === "POST") {
    setCors(res, origin);

    let body = "";
    req.on("data", (chunk) => {
      body += chunk;
    });
    req.on("end", () => {
      const auth = req.headers.authorization ?? "";
      const token = auth.startsWith("Bearer ") ? auth.slice(7) : "";

      let payload;
      try {
        payload = JSON.parse(body);
      } catch {
        sendJson(res, 422, { detail: "Request body must be JSON." });
        return;
      }

      const breedIndex = payload?.breed_index;
      const seed = payload?.seed;
      const seedValid =
        seed === null ||
        (Number.isInteger(seed) && seed >= 0 && seed <= MAX_SEED);
      if (!Number.isInteger(breedIndex) || breedIndex < 0 || breedIndex > 12 || !seedValid) {
        sendJson(res, 422, { detail: "breed_index or seed is invalid." });
        return;
      }

      if (token === QUOTA_TOKEN) {
        sendJson(res, 429, { detail: "Daily generation limit reached." });
        return;
      }
      if (token !== TOKEN && token !== SLOW_TOKEN) {
        sendJson(res, 401, { detail: "Invalid or missing access token." });
        return;
      }

      const resolvedSeed = seed === null ? SERVER_CHOSEN_SEED : seed;
      const delay = token === SLOW_TOKEN ? SLOW_DELAY_MS : 20;
      setTimeout(() => {
        res.writeHead(200, {
          "Content-Type": "image/png",
          "Content-Length": PNG_BYTES.length,
          "X-Seed": String(resolvedSeed),
          "X-Generation-Seconds": "0.25",
        });
        res.end(PNG_BYTES);
      }, delay);
    });
    return;
  }

  sendJson(res, 404, { detail: "Not found." });
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`[mock-generator-api] listening on http://127.0.0.1:${PORT}`);
});
