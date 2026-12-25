// Lays the score out as paper pages, for "Download PDF" and "Print". A second,
// hidden alphaTab draws the same score at a fixed paper width onto canvases,
// which are then cut into pages between systems.

import { buildPdf, paginate, paperFor } from "./pdf.js";

const MARGIN_IN = 0.5;   // on every side
const CONTENT_PX = 1800; // drawn width of the music, about 240 dots per inch on Letter
const BASE_WIDTH = 720;  // the width, in CSS pixels, the music is laid out for

/**
 * alphaTab: the library module. prepare(score) sets which staves show.
 * Returns {paper, pages: [canvas]}, each canvas a whole page with margins.
 */
export async function renderPages(alphaTab, xml, { prepare = () => {}, fontDirectory, scale = 0.9 }) {
  const paper = paperFor(navigator.language);
  const ppi = CONTENT_PX / (paper.widthPt / 72 - 2 * MARGIN_IN);
  const pageW = Math.round((paper.widthPt / 72) * ppi), pageH = Math.round((paper.heightPt / 72) * ppi);
  const margin = Math.round(MARGIN_IN * ppi);

  const host = document.createElement("div");
  host.style.cssText = `position:absolute; left:-100000px; top:0; width:${CONTENT_PX}px; background:#fff;`;
  document.body.append(host);
  const api = new alphaTab.AlphaTabApi(host, {
    // Canvases, all drawn up front, at a larger scale in place of a higher resolution.
    core: { engine: "html5", enableLazyLoading: false, fontDirectory, file: null },
    display: { scale: scale * (CONTENT_PX / BASE_WIDTH) },
    player: { enablePlayer: false },
  });
  try {
    const score = alphaTab.importer.ScoreLoader.loadScoreFromBytes(new TextEncoder().encode(xml), api.settings);
    prepare(score);
    await new Promise((done, fail) => {
      const timer = setTimeout(() => fail(new Error("Laying out the pages took too long.")), 120000);
      api.postRenderFinished.on(() => { clearTimeout(timer); done(); });
      api.error.on((e) => { clearTimeout(timer); fail(e); });
      api.renderScore(score, [0]);
    });
    const origin = host.getBoundingClientRect();
    const chunks = [...host.querySelectorAll("canvas")].map((canvas) => {
      const r = canvas.getBoundingClientRect();
      return { canvas, x: r.left - origin.left, y: r.top - origin.top, width: r.width, height: r.height };
    }).filter((c) => c.width > 0 && c.height > 0).sort((a, b) => a.y - b.y || a.x - b.x);
    if (!chunks.length) throw new Error("There is no music to lay out.");

    // Chunks that share a vertical span form one row (one system of music).
    const rows = [];
    for (const c of chunks) {
      const last = rows.at(-1);
      if (last && c.y < last.y + last.height - 1) { last.height = Math.max(last.height, c.y + c.height - last.y); last.chunks.push(c); }
      else rows.push({ y: c.y, height: c.height, chunks: [c] });
    }
    return {
      paper,
      pages: paginate(rows, pageH - 2 * margin).map((indexes) => {
        const page = document.createElement("canvas");
        page.width = pageW; page.height = pageH;
        const ctx = page.getContext("2d");
        ctx.fillStyle = "#fff";
        ctx.fillRect(0, 0, pageW, pageH);
        const top = rows[indexes[0]].y;
        for (const i of indexes) for (const c of rows[i].chunks) ctx.drawImage(c.canvas, margin + c.x, margin + c.y - top, c.width, c.height);
        return page;
      }),
    };
  } finally {
    api.destroy();
    host.remove();
  }
}

/** The pages as a PDF file's bytes. */
export async function pagesToPdf({ paper, pages }, title) {
  const images = pages.map((canvas) => {
    const { data, width, height } = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
    const gray = new Uint8Array(width * height);
    for (let i = 0, j = 0; i < gray.length; i++, j += 4) gray[i] = (data[j] * 77 + data[j + 1] * 150 + data[j + 2] * 29) >> 8;
    return { width, height, gray };
  });
  return buildPdf(images, { widthPt: paper.widthPt, heightPt: paper.heightPt, title });
}

/** Send the pages to the system's print dialog. `into` is an element only shown when printing. */
export function printPages({ pages }, into) {
  into.replaceChildren(...pages);
  const clear = () => { into.replaceChildren(); window.removeEventListener("afterprint", clear); };
  window.addEventListener("afterprint", clear);
  window.print();
}
