import test from "node:test";
import assert from "node:assert/strict";
import { inflateSync } from "node:zlib";
import { buildPdf, paginate, paperFor } from "../src/pdf.js";

test("buildPdf writes a readable file with one image per page", async () => {
  const gray = Uint8Array.from({ length: 6 }, (_, i) => i * 40);
  const pdf = Buffer.from(await buildPdf([{ width: 3, height: 2, gray }, { width: 3, height: 2, gray }], { widthPt: 612, heightPt: 792, title: "Étude (live)" }));
  const text = pdf.toString("latin1");
  assert.ok(text.startsWith("%PDF-1.4"));
  assert.ok(text.trimEnd().endsWith("%%EOF"));
  assert.equal((text.match(/\/Type \/Page /g) || []).length, 2);
  assert.match(text, /\/Count 2/);
  // Every cross-reference entry points at the object it names.
  const xref = Number(text.match(/startxref\n(\d+)/)[1]);
  const entries = text.slice(xref).split("\n").slice(3).filter((l) => / n $/.test(l));
  assert.equal(entries.length, 9);
  entries.forEach((line, i) => assert.ok(text.startsWith(`${i + 1} 0 obj`, Number(line.slice(0, 10))), `object ${i + 1}`));
  // The image stream inflates back to the pixels.
  const start = text.indexOf("stream\n", text.indexOf("/Subtype /Image")) + 7;
  const len = Number(text.slice(text.indexOf("/Subtype /Image")).match(/\/Length (\d+)/)[1]);
  assert.deepEqual([...inflateSync(pdf.subarray(start, start + len))], [...gray]);
});

test("buildPdf rejects a page whose pixels do not match its size", async () => {
  await assert.rejects(buildPdf([{ width: 3, height: 2, gray: new Uint8Array(5) }], { widthPt: 612, heightPt: 792 }));
});

test("paginate keeps rows whole and fills pages", () => {
  const rows = [0, 100, 200, 300, 400].map((y) => ({ y, height: 100 }));
  assert.deepEqual(paginate(rows, 250), [[0, 1], [2, 3], [4]]);
  assert.deepEqual(paginate(rows, 1000), [[0, 1, 2, 3, 4]]);
  assert.deepEqual(paginate([{ y: 0, height: 900 }, { y: 900, height: 50 }], 500), [[0], [1]]); // a row taller than a page still gets one
  assert.deepEqual(paginate([], 500), []);
});

test("paperFor picks Letter in North America and A4 elsewhere", () => {
  assert.equal(paperFor("en-US").name, "Letter");
  assert.equal(paperFor("fr-CA").name, "Letter");
  assert.equal(paperFor("en-GB").name, "A4");
  assert.equal(paperFor("de-DE").name, "A4");
});
