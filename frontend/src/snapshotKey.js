/**
 * snapshotKey.js
 * --------------
 * Maps an API request ("/garch/fit?ticker=%5EGSPC&dist=t") to the file it is
 * stored under in the static snapshot used by the GitHub Pages build.
 *
 * Shared by the browser (api.js) and the recorder (scripts/snapshot.mjs), so
 * both sides always agree on the name. Query parameters are sorted first, so
 * the order they were written in does not matter.
 */
export function snapshotKey(endpoint) {
  const [path, query = ""] = endpoint.split("?");
  const pairs = [...new URLSearchParams(query).entries()].sort(([a], [b]) =>
    a < b ? -1 : a > b ? 1 : 0
  );
  const normal = `${path}?${pairs.map(([k, v]) => `${k}=${v}`).join("&")}`;

  // FNV-1a: short, stable, and identical in Node and the browser.
  let h = 0x811c9dc5;
  for (let i = 0; i < normal.length; i++) {
    h ^= normal.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  const slug = path.replace(/^\/+/, "").replace(/[^a-zA-Z0-9]+/g, "-");
  return `${slug}-${h.toString(16).padStart(8, "0")}.json`;
}
