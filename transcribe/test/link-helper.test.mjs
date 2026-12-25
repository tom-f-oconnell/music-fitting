import test from "node:test";
import assert from "node:assert/strict";
import { youtubeUrl, lastError } from "../scripts/link-helper.mjs";

test("youtubeUrl accepts YouTube addresses only", () => {
  for (const ok of ["https://www.youtube.com/watch?v=abc123", " https://youtu.be/abc123 ", "https://music.youtube.com/watch?v=x", "http://m.youtube.com/watch?v=x"]) {
    assert.ok(youtubeUrl(ok), ok);
  }
  for (const bad of ["", "not a url", "file:///etc/passwd", "https://example.com/watch?v=abc", "https://youtube.com.evil.example/x",
    "https://user:pw@youtube.com/watch?v=x", "--exec=rm", "ftp://youtube.com/x", "javascript:alert(1)"]) {
    assert.equal(youtubeUrl(bad), null, bad);
  }
});

test("lastError picks yt-dlp's final error line", () => {
  assert.equal(lastError("WARNING: x\nERROR: [youtube] abc: Video unavailable\n"), "[youtube] abc: Video unavailable");
  assert.equal(lastError("something odd\n"), "something odd");
  assert.equal(lastError(""), "yt-dlp failed");
});
