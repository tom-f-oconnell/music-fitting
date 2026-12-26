import test from "node:test";
import assert from "node:assert/strict";
import { youtubeUrl, lastError } from "../scripts/link-helper.mjs";

test("youtubeUrl reduces every form of video link to its id", () => {
  const want = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";
  for (const link of [
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    " https://youtu.be/dQw4w9WgXcQ ",
    "https://youtu.be/dQw4w9WgXcQ?si=AbCdEf123&t=42",
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLabc123&index=3&t=1m30s",
    "https://www.youtube.com/watch?feature=shared&pp=ygUE&v=dQw4w9WgXcQ#t=10",
    "https://music.youtube.com/watch?v=dQw4w9WgXcQ&si=xyz",
    "http://m.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://www.youtube.com/shorts/dQw4w9WgXcQ?feature=share",
    "https://www.youtube.com/live/dQw4w9WgXcQ?si=xyz",
    "https://www.youtube.com/embed/dQw4w9WgXcQ?start=30",
  ]) assert.equal(youtubeUrl(link)?.href, want, link);
});

test("youtubeUrl refuses anything that is not a single YouTube video", () => {
  for (const bad of ["", "not a url", "file:///etc/passwd", "https://example.com/watch?v=dQw4w9WgXcQ", "https://youtube.com.evil.example/watch?v=dQw4w9WgXcQ",
    "https://user:pw@youtube.com/watch?v=dQw4w9WgXcQ", "--exec=rm", "ftp://youtube.com/watch?v=dQw4w9WgXcQ", "javascript:alert(1)",
    "https://www.youtube.com/playlist?list=PLabc123", "https://www.youtube.com/@somechannel", "https://www.youtube.com/watch?list=PLabc123",
    "https://www.youtube.com/watch?v=short", "https://www.youtube.com/watch?v=dQw4w9WgXcQ%20--exec", "https://youtu.be/", "https://www.youtube.com/"]) {
    assert.equal(youtubeUrl(bad), null, bad);
  }
});

test("lastError picks yt-dlp's final error line", () => {
  assert.equal(lastError("WARNING: x\nERROR: [youtube] abc: Video unavailable\n"), "[youtube] abc: Video unavailable");
  assert.equal(lastError("something odd\n"), "something odd");
  assert.equal(lastError(""), "yt-dlp failed");
});
