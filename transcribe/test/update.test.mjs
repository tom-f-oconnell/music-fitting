import test from "node:test";
import assert from "node:assert/strict";
import { assetSuffix, compareVersions, pickUpdate } from "../desktop/update.mjs";

const asset = (name, extra = {}) => ({ name, size: 10, state: "uploaded", browser_download_url: `https://example.invalid/${name}`, ...extra });
const release = (v, names, extra = {}) => ({ tag_name: `transcribe-v${v}`, html_url: `https://example.invalid/r/${v}`, draft: false, prerelease: false, assets: names.map((n) => asset(n)), ...extra });
const all = (v) => [`Transcribe-${v}-win-x64.exe`, `Transcribe-${v}-mac-arm64.dmg`, `Transcribe-${v}-mac-x64.dmg`, `Transcribe-${v}-linux-x86_64.AppImage`];
const win = { platform: "win32", arch: "x64" };

test("compareVersions orders by number, not text", () => {
  assert.ok(compareVersions("0.10.0", "0.9.9") > 0);
  assert.ok(compareVersions("1.0.0", "1.0.1") < 0);
  assert.equal(compareVersions("2.3.4", "2.3.4"), 0);
});

test("assetSuffix knows the systems that have installers", () => {
  assert.equal(assetSuffix("darwin", "arm64"), "-mac-arm64.dmg");
  assert.equal(assetSuffix("linux", "x64"), "-linux-x86_64.AppImage");
  assert.equal(assetSuffix("win32", "arm64"), null);
  assert.equal(assetSuffix("linux", "arm64"), null);
});

test("pickUpdate offers the newest newer release for this system", () => {
  const releases = [release("0.2.0", all("0.2.0")), release("0.10.0", all("0.10.0")), release("0.1.0", all("0.1.0"))];
  const u = pickUpdate(releases, { version: "0.1.0", ...win });
  assert.equal(u.version, "0.10.0");
  assert.equal(u.name, "Transcribe-0.10.0-win-x64.exe");
  assert.equal(pickUpdate(releases, { version: "0.1.0", platform: "darwin", arch: "arm64" }).name, "Transcribe-0.10.0-mac-arm64.dmg");
});

test("pickUpdate offers nothing when up to date or ahead", () => {
  const releases = [release("0.2.0", all("0.2.0"))];
  assert.equal(pickUpdate(releases, { version: "0.2.0", ...win }), null);
  assert.equal(pickUpdate(releases, { version: "0.3.0", ...win }), null);
});

test("pickUpdate skips releases without an installer for this system", () => {
  // The newest release has no Windows installer yet (say its build failed), so the one before is offered.
  const releases = [release("0.3.0", ["Transcribe-0.3.0-linux-x86_64.AppImage"]), release("0.2.0", all("0.2.0"))];
  assert.equal(pickUpdate(releases, { version: "0.1.0", ...win }).version, "0.2.0");
  assert.equal(pickUpdate(releases, { version: "0.2.0", ...win }), null);
  assert.equal(pickUpdate(releases, { version: "0.1.0", platform: "linux", arch: "x64" }).version, "0.3.0");
  assert.equal(pickUpdate(releases, { version: "0.1.0", platform: "linux", arch: "arm64" }), null);
});

test("pickUpdate ignores drafts, prereleases, other tags and bad input", () => {
  const releases = [
    release("0.9.0", all("0.9.0"), { draft: true }), release("0.8.0", all("0.8.0"), { prerelease: true }),
    { ...release("0.7.0", all("0.7.0")), tag_name: "v0.7.0" }, { ...release("0.6.0", all("0.6.0")), tag_name: "transcribe-v0.6.0-beta" },
  ];
  assert.equal(pickUpdate(releases, { version: "0.1.0", ...win }), null);
  assert.equal(pickUpdate({ message: "rate limited" }, { version: "0.1.0", ...win }), null);
  assert.equal(pickUpdate(null, { version: "0.1.0", ...win }), null);
});

test("pickUpdate passes on the checksum only when it is well formed", () => {
  const good = "a".repeat(64);
  const r = (digest) => [{ ...release("0.2.0", []), assets: [asset("Transcribe-0.2.0-win-x64.exe", { digest })] }];
  assert.equal(pickUpdate(r(`sha256:${good}`), { version: "0.1.0", ...win }).sha256, good);
  assert.equal(pickUpdate(r("md5:abc"), { version: "0.1.0", ...win }).sha256, null);
  assert.equal(pickUpdate(r(undefined), { version: "0.1.0", ...win }).sha256, null);
});
