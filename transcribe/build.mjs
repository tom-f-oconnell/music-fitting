// Bundle the page into dist/ and copy the model and alphaTab's assets next to it.
// `node build.mjs --serve` also serves dist/ on http://localhost:8123.
import * as esbuild from "esbuild";
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";

const out = "dist";
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
cpSync("index.html", `${out}/index.html`);
cpSync("style.css", `${out}/style.css`);
cpSync("node_modules/@spotify/basic-pitch/model", `${out}/model`, { recursive: true });
// alphaTab is loaded as its own ES module so it can find its worker and
// worklet scripts next to itself.
const at = "node_modules/@coderline/alphatab/dist";
// The minified builds import each other by their .min names, so copy them
// under the plain names the page imports.
for (const f of ["alphaTab", "alphaTab.core", "alphaTab.worker", "alphaTab.worklet"]) {
  const src = readFileSync(`${at}/${f}.min.mjs`, "utf8").replace(/(alphaTab(?:\.\w+)?)\.min\.mjs/g, "$1.mjs");
  mkdirSync(`${out}/alphatab`, { recursive: true });
  writeFileSync(`${out}/alphatab/${f}.mjs`, src);
}
for (const f of ["Bravura.woff2", "Bravura.woff", "Bravura-OFL.txt"]) cpSync(`${at}/font/${f}`, `${out}/alphatab/font/${f}`);
cpSync(`${at}/soundfont/sonivox.sf3`, `${out}/alphatab/soundfont/sonivox.sf3`);
cpSync(`${at}/soundfont/LICENSE`, `${out}/alphatab/soundfont/LICENSE`);

const opts = {
  entryPoints: ["src/main.js"], bundle: true, format: "esm", minify: true, sourcemap: process.argv.includes("--serve"),
  outfile: `${out}/app.js`, external: ["./alphatab/alphaTab.mjs"], logLevel: "info",
};
if (process.argv.includes("--serve")) {
  const ctx = await esbuild.context(opts);
  await ctx.watch();
  const { port } = await ctx.serve({ servedir: out, port: 8123 });
  console.log(`Serving on http://localhost:${port}`);
} else {
  await esbuild.build(opts);
}
