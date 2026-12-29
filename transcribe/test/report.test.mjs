import test from "node:test";
import assert from "node:assert/strict";
import { inflateRawSync } from "node:zlib";
import { buildZip, crc32 } from "../src/zip.js";
import { cleanYoutubeLink, issueUrl, mailtoUrl, reportText, reportTitle, reportZip, zipName } from "../src/report.js";

/** Read a zip back by its central directory, as an unzip program would. */
function unzip(bytes) {
  const buf = Buffer.from(bytes);
  const end = buf.lastIndexOf(Buffer.from([0x50, 0x4b, 0x05, 0x06]));
  const count = buf.readUInt16LE(end + 10);
  let at = buf.readUInt32LE(end + 16);
  const out = {};
  for (let i = 0; i < count; i++) {
    assert.equal(buf.readUInt32LE(at), 0x02014b50);
    const method = buf.readUInt16LE(at + 10), crc = buf.readUInt32LE(at + 16), size = buf.readUInt32LE(at + 20);
    const nameLen = buf.readUInt16LE(at + 28), local = buf.readUInt32LE(at + 42);
    const name = buf.toString("utf8", at + 46, at + 46 + nameLen);
    const start = local + 30 + buf.readUInt16LE(local + 26) + buf.readUInt16LE(local + 28);
    const body = buf.subarray(start, start + size);
    const data = method === 8 ? inflateRawSync(body) : body;
    assert.equal(crc32(data), crc, `crc of ${name}`);
    out[name] = data;
    at += 46 + nameLen;
  }
  return out;
}

test("crc32 matches the standard check value", () => {
  assert.equal(crc32(new TextEncoder().encode("123456789")), 0xcbf43926);
});

test("buildZip writes files that read back, deflating only what shrinks", async () => {
  const big = "<note/>".repeat(500), small = new Uint8Array([1, 2, 3]);
  const zip = await buildZip([{ name: "Étude.musicxml", data: big }, { name: "x.bin", data: small }]);
  const files = unzip(zip);
  assert.equal(files["Étude.musicxml"].toString(), big);
  assert.deepEqual([...files["x.bin"]], [1, 2, 3]);
  assert.ok(zip.length < big.length, "the score was compressed");
});

const sample = {
  description: "Bar 3 is wrong\nThe chord should be G.",
  source: { name: "Song (live).mp4", size: 1234567, type: "video/mp4", kind: "recording or video", duration: 61.25, link: "https://www.youtube.com/watch?v=dQw4w9WgXcQ", part: null },
  result: { status: "Done in 3.0 s", info: "120 notes", model: "Guitar" },
  settings: { Instrument: "Guitar", "Isolate the instrument": false },
  build: { Commit: "abc123" },
  system: { Browser: "Test/1.0" },
  log: ["12:00:00 error: boom"],
};

test("reportText names the source, settings, build and system", () => {
  const text = reportText(sample, { attached: ["report.md", "Song (live).musicxml"] });
  for (const s of ["Bar 3 is wrong", "Song (live).mp4 (1.2 MB, video/mp4)", "61.3 s", "watch?v=dQw4w9WgXcQ", "**Isolate the instrument:** no", "abc123", "Test/1.0", "boom", "Song (live).musicxml"]) {
    assert.ok(text.includes(s), s);
  }
  assert.equal(reportTitle(sample), "Transcribe: Bar 3 is wrong");
  assert.equal(reportTitle({}), "Transcribe: Problem report");
});

test("issueUrl fills in a new issue and stays short enough for GitHub", () => {
  const u = new URL(issueUrl(sample, ["report.md"]));
  assert.equal(u.origin + u.pathname, "https://github.com/tom-f-oconnell/music-fitting/issues/new");
  assert.equal(u.searchParams.get("title"), "Transcribe: Bar 3 is wrong");
  assert.ok(u.searchParams.get("body").includes("Song (live).mp4"));
  const long = { ...sample, description: "x".repeat(20000), log: Array(40).fill("y".repeat(2000)) };
  const lu = issueUrl(long, []);
  assert.ok(lu.length <= 7500, `length ${lu.length}`);
  assert.ok(new URL(lu).searchParams.get("body").includes("cut short"));
});

test("mailtoUrl stays short and leaves out Markdown bold", () => {
  const m = mailtoUrl("bugs@example.com", sample, ["report.md"]);
  assert.ok(m.startsWith("mailto:bugs@example.com?subject="));
  assert.ok(m.length <= 1900);
  assert.ok(!decodeURIComponent(m).includes("**"));
});

test("cleanYoutubeLink keeps only the video", () => {
  assert.equal(cleanYoutubeLink("https://youtu.be/dQw4w9WgXcQ?si=track&t=30"), "https://www.youtube.com/watch?v=dQw4w9WgXcQ");
  assert.equal(cleanYoutubeLink("https://m.youtube.com/watch?v=dQw4w9WgXcQ&list=PL1"), "https://www.youtube.com/watch?v=dQw4w9WgXcQ");
  assert.equal(cleanYoutubeLink("https://example.com/watch?v=dQw4w9WgXcQ"), null);
});

test("reportZip holds the report and the chosen files", async () => {
  const files = unzip(await reportZip(sample, [{ name: "Song (live).musicxml", data: "<score-partwise/>" }]));
  assert.deepEqual(Object.keys(files), ["report.md", "report.json", "Song (live).musicxml"]);
  assert.ok(files["report.md"].toString().includes("Bar 3 is wrong"));
  assert.deepEqual(JSON.parse(files["report.json"]).files, ["Song (live).musicxml"]);
  assert.match(zipName(sample, new Date("2026-12-29T04:30:00Z")), /^Transcribe bug report - Song \(live\)\.mp4 - 2026-12-29 04-30\.zip$/);
});
