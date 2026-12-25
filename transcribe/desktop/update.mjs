// Finding a newer release of the desktop app. The releases are the GitHub
// releases that .github/workflows/transcribe-release.yml publishes, tagged
// transcribe-v<version>, each with one installer per system. Nothing here
// touches Electron, so it is unit-tested with plain Node.

export const RELEASES_API = "https://api.github.com/repos/tom-f-oconnell/music-fitting/releases?per_page=30";
export const RELEASES_PAGE = "https://github.com/tom-f-oconnell/music-fitting/releases";
const TAG = /^transcribe-v(\d+\.\d+\.\d+)$/;

/** Negative, zero or positive as version a is older than, equal to or newer than b ("1.2.3"). */
export function compareVersions(a, b) {
  const x = a.split(".").map(Number), y = b.split(".").map(Number);
  for (let i = 0; i < 3; i++) if ((x[i] || 0) !== (y[i] || 0)) return (x[i] || 0) - (y[i] || 0);
  return 0;
}

/** The ending of the installer's file name for a system, or null if none is built for it. */
export function assetSuffix(platform, arch) {
  if (platform === "win32" && arch === "x64") return "-win-x64.exe";
  if (platform === "darwin" && (arch === "arm64" || arch === "x64")) return `-mac-${arch}.dmg`;
  if (platform === "linux" && arch === "x64") return "-linux-x86_64.AppImage";
  return null;
}

/**
 * The newest published release that is newer than `version` and has an
 * installer for this system, as {version, name, url, size, sha256, page},
 * or null. `releases` is the GitHub API's list.
 */
export function pickUpdate(releases, { version, platform, arch }) {
  const suffix = assetSuffix(platform, arch);
  if (!suffix || !Array.isArray(releases)) return null;
  let best = null;
  for (const r of releases) {
    const m = TAG.exec(r?.tag_name || "");
    if (!m || r.draft || r.prerelease) continue;
    const asset = (r.assets || []).find((a) => a.name.endsWith(suffix) && a.state !== "new" && a.browser_download_url);
    if (!asset || compareVersions(m[1], version) <= 0) continue;
    if (best && compareVersions(m[1], best.version) <= 0) continue;
    best = {
      version: m[1], name: asset.name, url: asset.browser_download_url, size: asset.size,
      sha256: /^sha256:[0-9a-f]{64}$/.test(asset.digest || "") ? asset.digest.slice(7) : null,
      page: r.html_url || RELEASES_PAGE,
    };
  }
  return best;
}
