import { readFile, rename, rmdir, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

// GitHub Pages serves static files and doesn't read Blume's HTTP redirect rules.
// Publish each old .html filename literally, keeping the no-JS refresh fallback.
const dist = fileURLToPath(new URL("../dist/", import.meta.url));
const rules = JSON.parse(await readFile(join(dist, "blume-redirects.json"), "utf8"));
const preserveBookmark = '<script>const target = new URL(document.querySelector("link[rel=canonical]").href); location.replace(target.pathname + location.search + location.hash)</script>';

for (const { from } of rules) {
  if (!from.startsWith("/torch-rechub/") || !from.endsWith(".html")) continue;
  const file = join(dist, from.slice("/torch-rechub/".length));
  if ((await stat(file)).isFile()) continue;
  const page = join(file, "index.html");
  const html = await readFile(page, "utf8");
  const temporary = file + ".tmp";
  await writeFile(page, html.replace("<body>", preserveBookmark + "<body>"));
  await rename(page, temporary);
  await rmdir(file);
  await rename(temporary, file);
}
