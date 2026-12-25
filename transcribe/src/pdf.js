// A minimal PDF writer: one grayscale image per page, losslessly compressed.
// It is all the score needs, and it avoids shipping a PDF library.

async function deflate(bytes) {
  // "deflate" here is the zlib format, which is what PDF's FlateDecode expects.
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** PDF text string, as UTF-16 hex so any title is safe. */
function hexString(text) {
  let hex = "FEFF";
  for (const unit of text) {
    for (let i = 0; i < unit.length; i++) hex += unit.charCodeAt(i).toString(16).padStart(4, "0").toUpperCase();
  }
  return `<${hex}>`;
}

/**
 * pages: [{width, height, gray}] with gray a Uint8Array of width*height
 * pixels, 0 black to 255 white, each drawn to fill a page of widthPt by
 * heightPt points (1/72 inch). Returns the PDF file's bytes.
 */
export async function buildPdf(pages, { widthPt, heightPt, title = "" }) {
  const enc = new TextEncoder();
  const parts = [], offsets = [];
  let length = 0;
  const push = (data) => { const b = typeof data === "string" ? enc.encode(data) : data; parts.push(b); length += b.length; };
  const object = (n, body, stream) => {
    offsets[n] = length;
    push(`${n} 0 obj\n${body}\n`);
    if (stream) { push("stream\n"); push(stream); push("\nendstream\n"); }
    push("endobj\n");
  };

  // Objects: 1 catalog, 2 page tree, 3 info, then per page: page, contents, image.
  push("%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
  const first = 4, kids = pages.map((_, i) => `${first + i * 3} 0 R`).join(" ");
  object(1, "<< /Type /Catalog /Pages 2 0 R >>");
  object(2, `<< /Type /Pages /Kids [${kids}] /Count ${pages.length} >>`);
  object(3, `<< /Title ${hexString(title)} /Producer ${hexString("Transcribe")} >>`);
  for (let i = 0; i < pages.length; i++) {
    const page = first + i * 3, { width, height, gray } = pages[i];
    if (gray.length !== width * height) throw new Error("Page image has the wrong size.");
    const content = enc.encode(`q ${widthPt} 0 0 ${heightPt} 0 0 cm /Im0 Do Q`);
    const image = await deflate(gray);
    object(page, `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${widthPt} ${heightPt}] /Contents ${page + 1} 0 R /Resources << /XObject << /Im0 ${page + 2} 0 R >> >> >>`);
    object(page + 1, `<< /Length ${content.length} >>`, content);
    object(page + 2, `<< /Type /XObject /Subtype /Image /Width ${width} /Height ${height} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Length ${image.length} >>`, image);
  }
  const count = first + pages.length * 3, xref = length;
  push(`xref\n0 ${count}\n0000000000 65535 f \n`);
  for (let n = 1; n < count; n++) push(`${String(offsets[n]).padStart(10, "0")} 00000 n \n`);
  push(`trailer\n<< /Size ${count} /Root 1 0 R /Info 3 0 R >>\nstartxref\n${xref}\n%%EOF\n`);

  const out = new Uint8Array(length);
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}

/** Paper for a locale: Letter where it is the norm, A4 elsewhere. Sizes in points. */
export function paperFor(locale = "") {
  const letter = /-(US|CA|MX|PH|CL|CO|VE|GT|PR)\b/i.test(locale) || /^en$/i.test(locale);
  return letter ? { name: "Letter", widthPt: 612, heightPt: 792 } : { name: "A4", widthPt: 595, heightPt: 842 };
}

/**
 * Split rows of a tall layout into pages. rows: [{y, height}] in order;
 * returns [[row index, ...], ...] so that no row is cut, each page holding
 * as many whole rows as fit in pageHeight.
 */
export function paginate(rows, pageHeight) {
  const pages = [];
  let page = [], top = 0;
  rows.forEach((row, i) => {
    if (page.length && row.y + row.height - top > pageHeight) { pages.push(page); page = []; }
    if (!page.length) top = row.y;
    page.push(i);
  });
  if (page.length) pages.push(page);
  return pages;
}
