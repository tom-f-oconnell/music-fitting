import test from "node:test";
import assert from "node:assert/strict";
import { parseTime, formatTime, clipRange } from "../src/clip.js";

test("parseTime reads seconds and minutes:seconds", () => {
  assert.equal(parseTime(""), null);
  assert.equal(parseTime("  "), null);
  assert.equal(parseTime("83"), 83);
  assert.equal(parseTime("83.5"), 83.5);
  assert.equal(parseTime("1:23"), 83);
  assert.equal(parseTime(" 1:23.5 "), 83.5);
  assert.equal(parseTime("1:02:03"), 3723);
  assert.equal(parseTime(".5"), 0.5);
  for (const bad of ["abc", "1:2:3:4", "-3", "1m30", ":", "1:234"]) assert.ok(Number.isNaN(parseTime(bad)), bad);
});

test("formatTime", () => {
  assert.equal(formatTime(0), "0:00");
  assert.equal(formatTime(83.9), "1:23");
  assert.equal(formatTime(3723), "1:02:03");
});

test("clipRange picks the part between the times", () => {
  assert.deepEqual(clipRange("", "", 100), { start: 0, end: 100, whole: true });
  assert.deepEqual(clipRange("0:10", "", 100), { start: 10, end: 100, whole: false });
  assert.deepEqual(clipRange("", "1:00", 100), { start: 0, end: 60, whole: false });
  assert.deepEqual(clipRange("10", "500", 100), { start: 10, end: 100, whole: false });
  assert.throws(() => clipRange("x", "", 100), /start time "x" is not a time/);
  assert.throws(() => clipRange("", "y", 100), /stop time "y" is not a time/);
  assert.throws(() => clipRange("200", "", 100), /past the end.*1:40/);
  assert.throws(() => clipRange("50", "40", 100), /after the start/);
});
