// Run MediaPipe's hand tracker on frames taken from a video a few times a
// second. The browser part of following the fretting hand; the reckoning is
// in src/handtrack.js.

import { modelUrls } from "./modelstore.js";
import { summarize } from "./handtrack.js";

const FRAMES_PER_SECOND = 4;

let landmarker = null;

/**
 * Run the hand tracker over a video file. Returns [{t, hands}] for
 * trackFromFrames, or null if the file has no picture.
 */
export async function findHands(file, onProgress = () => {}, onStatus = () => {}) {
  const video = document.createElement("video");
  video.muted = true; video.playsInline = true; video.preload = "auto";
  const url = URL.createObjectURL(file);
  try {
    await new Promise((resolve, reject) => {
      video.onloadeddata = resolve;
      video.onerror = () => reject(new Error("This file's video could not be read."));
      video.src = url;
    });
    if (!video.videoWidth) return null;
    if (!landmarker) {
      const urls = await modelUrls("hands", onStatus);
      const { FilesetResolver, HandLandmarker } = await import("@mediapipe/tasks-vision");
      const files = await FilesetResolver.forVisionTasks(new URL("./mediapipe", document.baseURI).href);
      landmarker = await HandLandmarker.createFromOptions(files, {
        baseOptions: { modelAssetPath: urls["hand_landmarker.task"], delegate: "CPU" },
        runningMode: "IMAGE", numHands: 2, minHandDetectionConfidence: 0.4, minHandPresenceConfidence: 0.4,
      });
    }
    // Work on a picture at most 640 wide: enough for hands, and quicker.
    const scale = Math.min(1, 640 / video.videoWidth);
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(video.videoWidth * scale); canvas.height = Math.round(video.videoHeight * scale);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const frames = [];
    const n = Math.max(1, Math.floor(video.duration * FRAMES_PER_SECOND));
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) / FRAMES_PER_SECOND;
      await new Promise((resolve) => { video.onseeked = resolve; video.currentTime = t; });
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const res = landmarker.detect(canvas);
      frames.push({
        t,
        hands: res.landmarks.map((lm, j) => summarize(lm, canvas.width, canvas.height, res.handedness?.[j]?.[0]?.categoryName ?? "")),
      });
      onProgress((i + 1) / n);
    }
    return frames;
  } finally {
    URL.revokeObjectURL(url);
    video.removeAttribute("src");
    video.load();
  }
}
