#!/usr/bin/env node
/**
 * scripts/snapshot.mjs
 * --------------------
 * Records the data for the static GitHub Pages build.
 *
 * GitHub Pages cannot run the FastAPI backend, so the online version reads
 * saved JSON instead. Rather than guessing which requests the UI makes, this
 * script opens the real UI in headless Chrome, clicks through every tab and
 * every mode/process button, notes each API request it sees, then saves the
 * backend's answer for each one under frontend/public/snapshot/.
 *
 * Usage (backend must already be running on :8000):
 *   npm run snapshot
 *
 * Env overrides: BACKEND (default http://127.0.0.1:8000/api), CHROME (browser binary).
 * Needs Node 22+ (built-in fetch and WebSocket) and Chrome or Chromium.
 */

import { spawn, execFileSync } from "node:child_process";
import { mkdtempSync, mkdirSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { snapshotKey } from "../frontend/src/snapshotKey.js";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const BACKEND = (process.env.BACKEND || "http://127.0.0.1:8000/api").replace(/\/$/, "");
const OUT = join(root, "frontend", "public", "snapshot");
const VITE_PORT = 5199;
const CDP_PORT = 9333;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const log = (...a) => console.log("[snapshot]", ...a);

function findChrome() {
  if (process.env.CHROME) return process.env.CHROME;
  for (const name of ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"]) {
    try {
      return execFileSync("which", [name], { encoding: "utf8" }).trim();
    } catch {
      /* try the next one */
    }
  }
  throw new Error("Chrome/Chromium not found. Set CHROME=/path/to/browser.");
}

async function waitFor(check, what, timeoutMs) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    try {
      const v = await check();
      if (v) return v;
    } catch {
      /* not ready yet */
    }
    await sleep(1000);
  }
  throw new Error(`Timed out waiting for ${what}`);
}

/** Minimal Chrome DevTools Protocol client over Node's built-in WebSocket. */
async function connectCDP(wsUrl) {
  const ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => {
    ws.onopen = res;
    ws.onerror = rej;
  });
  let nextId = 0;
  const pending = new Map();
  const listeners = [];
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id);
      pending.delete(msg.id);
      msg.error ? rej(new Error(msg.error.message)) : res(msg.result);
    } else if (msg.method) {
      listeners.forEach((fn) => fn(msg));
    }
  };
  return {
    send: (method, params = {}) =>
      new Promise((res, rej) => {
        const id = ++nextId;
        pending.set(id, { res, rej });
        ws.send(JSON.stringify({ id, method, params }));
      }),
    on: (fn) => listeners.push(fn),
    close: () => ws.close(),
  };
}

async function main() {
  // 1. Backend up and warm, so recorded answers are complete.
  log(`waiting for backend at ${BACKEND} ...`);
  const status = await waitFor(async () => {
    const s = await (await fetch(`${BACKEND}/engine/status`)).json();
    return s.warm ? s : null;
  }, "the backend to warm up (is it running?)", 10 * 60_000);
  log(`backend warm, market data as of ${status.data_asof}`);

  // 2. Dev server for the real UI, pointed at the backend.
  const vite = spawn("npx", ["vite", "--port", String(VITE_PORT), "--strictPort"], {
    cwd: join(root, "frontend"),
    env: { ...process.env, VITE_API_BASE: BACKEND, VITE_STATIC: "false" },
    stdio: "ignore",
  });
  const chromeProfile = mkdtempSync(join(tmpdir(), "qa-snapshot-"));
  let chrome;

  try {
    const appUrl = `http://localhost:${VITE_PORT}/`;
    await waitFor(async () => (await fetch(appUrl)).ok, "the Vite dev server", 60_000);

    // 3. Headless Chrome with the DevTools protocol.
    chrome = spawn(
      findChrome(),
      ["--headless=new", "--disable-gpu", `--remote-debugging-port=${CDP_PORT}`,
       `--user-data-dir=${chromeProfile}`, "--window-size=1440,1000", "about:blank"],
      { stdio: "ignore" }
    );
    const page = await waitFor(async () => {
      const targets = await (await fetch(`http://127.0.0.1:${CDP_PORT}/json/list`)).json();
      return targets.find((t) => t.type === "page");
    }, "Chrome", 30_000);
    const cdp = await connectCDP(page.webSocketDebuggerUrl);

    // 4. Watch every request the UI sends to the backend.
    const seen = new Set();
    const inflight = new Set();
    let lastActivity = Date.now();
    cdp.on((msg) => {
      const p = msg.params || {};
      if (msg.method === "Network.requestWillBeSent" && p.request.url.startsWith(BACKEND)) {
        const endpoint = p.request.url.slice(BACKEND.length);
        if (!endpoint.startsWith("/engine/narrate")) seen.add(endpoint);
        inflight.add(p.requestId);
        lastActivity = Date.now();
      } else if (msg.method === "Network.loadingFinished" || msg.method === "Network.loadingFailed") {
        if (inflight.delete(p.requestId)) lastActivity = Date.now();
      }
    });
    await cdp.send("Network.enable");

    // Quiet for 2s with nothing in flight means the view has finished loading.
    const settle = () =>
      waitFor(async () => inflight.size === 0 && Date.now() - lastActivity > 2000, "requests to settle", 5 * 60_000);
    const evaluate = async (expression) =>
      (await cdp.send("Runtime.evaluate", { expression, returnByValue: true })).result.value;

    await cdp.send("Page.navigate", { url: appUrl });
    await sleep(1500);
    await settle();

    // 5. Every tab, then every mode / process button inside it.
    const tabs = await evaluate(`[...document.querySelectorAll(".nav-tab")].map((b) => b.textContent.trim())`);
    for (const [i, label] of tabs.entries()) {
      log(`tab: ${label}`);
      await evaluate(`document.querySelectorAll(".nav-tab")[${i}].click()`);
      await sleep(500);
      await settle();
      for (let b = 0; b < 40; b++) {
        const clicked = await evaluate(`(() => {
          const btns = document.querySelectorAll(".param-reset");
          if (${b} >= btns.length) return false;
          btns[${b}].click();
          return true;
        })()`);
        if (!clicked) break;
        await sleep(400);
        await settle();
      }
    }
    cdp.close();

    // 6. Save the backend's answer for each request.
    mkdirSync(OUT, { recursive: true });
    for (const f of readdirSync(OUT)) rmSync(join(OUT, f));
    let saved = 0;
    for (const endpoint of [...seen].sort()) {
      const res = await fetch(BACKEND + endpoint);
      if (!res.ok) {
        log(`skipped ${endpoint} (HTTP ${res.status})`);
        continue;
      }
      writeFileSync(join(OUT, snapshotKey(endpoint)), await res.text());
      saved++;
    }
    writeFileSync(
      join(OUT, "meta.json"),
      JSON.stringify({ data_asof: status.data_asof, recorded_at: new Date().toISOString(), responses: saved }, null, 2) + "\n"
    );
    log(`saved ${saved} responses to frontend/public/snapshot/`);
  } finally {
    if (chrome && chrome.exitCode === null) {
      const exited = new Promise((r) => chrome.once("exit", r));
      chrome.kill();
      await Promise.race([exited, sleep(5000)]);
    }
    vite.kill();
    // Chrome can still be flushing its profile for a moment; a leftover temp dir is harmless.
    try {
      rmSync(chromeProfile, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 });
    } catch {
      /* ignore */
    }
  }
}

main().catch((err) => {
  console.error("[snapshot]", err.message);
  process.exit(1);
});
