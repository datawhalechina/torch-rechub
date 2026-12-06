import { copyFile, glob } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const dist = fileURLToPath(new URL("../dist/", import.meta.url));

// GitHub Pages can serve /guide/intro.html for /guide/intro. Both URLs need the article itself.
for await (const page of glob("**/index.html", { cwd: dist, exclude: ["blume-nav/**"] })) {
  const route = dirname(page);
  if (route !== ".") {
    await copyFile(join(dist, page), join(dist, route + ".html"));
  }
}
