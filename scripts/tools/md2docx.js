// Convert docs/report.md (a simple Markdown subset) to a formatted Word report with figures.
// Usage (needs Node.js and `npm install docx`): node scripts/tools/md2docx.js . docs/SafetyLens_Report.docx
const fs = require("fs");
const path = require("path");
const d = require("docx");
const { Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType,
  ShadingType, BorderStyle, AlignmentType, ImageRun, LevelFormat, Footer, PageNumber, TableOfContents,
  PageBreak } = d;

const ROOT = process.argv[2];
const OUT = process.argv[3];
const md = fs.readFileSync(path.join(ROOT, "docs/report.md"), "utf8").split(/\r?\n/);
const FONT = "Calibri";
const W = 9638; // A4 text width with 2 cm margins (11906 - 2*1134)

// figures inserted after the table that follows these headings
const FIGS = {
  "5.1": [["reports/figures/cm_distilbert_harmonised.png", 1350, 1050,
    "Figure 1. DistilBERT confusion matrix, test set 2024–25 (row-normalised colour, counts shown)."]],
  "5.2": [["reports/figures/cm_ita_distilbert.png", 1040, 845,
    "Figure 2. DistilBERT vs OSHA predicted codes on ITA everyday cases (sample of 50,000)."]],
  "5.4": [["reports/figures/risk_heatmap_days_away_rate.png", 1500, 825,
    "Figure 3. Days away per 200,000 hours by sector × mechanism (smoothed)."],
  ["reports/figures/risk_matrix.png", 1500, 1050,
    "Figure 4. Likelihood × severity levels (quintiles across cells)."]],
};

function runs(text, base = {}) {
  // **bold**, *italic*, `code`
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: 19, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(rows) {
  const cells = rows.map(r => r.replace(/^\||\|$/g, "").split("|").map(c => c.trim()));
  const header = cells[0];
  const body = cells.slice(2);
  const n = header.length;
  // width by content length, first column wider
  const len = header.map((_, j) => Math.max(...[header, ...body].map(r => (r[j] || "").length), 4));
  const tot = len.reduce((a, b) => a + Math.sqrt(b), 0);
  let widths = len.map(l => Math.round(W * Math.sqrt(l) / tot));
  widths[widths.length - 1] += W - widths.reduce((a, b) => a + b, 0);
  const mk = (r, isHead) => new TableRow({
    tableHeader: isHead,
    children: r.map((c, j) => new TableCell({
      width: { size: widths[j], type: WidthType.DXA }, borders,
      shading: isHead ? { type: ShadingType.CLEAR, color: "auto", fill: "1F4E79" } : undefined,
      margins: { top: 40, bottom: 40, left: 80, right: 80 },
      children: [new Paragraph({ spacing: { before: 0, after: 0 },
        children: runs(c, { size: 18, color: isHead ? "FFFFFF" : undefined, bold: isHead || undefined }) })],
    })),
  });
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: widths,
    rows: [mk(header, true), ...body.map(r => mk(r, false))] });
}

function figure([file, w, h, caption]) {
  const width = 560, height = Math.round(width * h / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160, after: 60, line: 240, lineRule: d.LineRuleType.AUTO }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(ROOT, file)),
        transformation: { width, height } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: caption, italics: true, size: 18, color: "595959" })] }),
  ];
}

const children = [];
let i = 0, pendingFig = null, section = null, sawTitle = false, listInst = 0, inList = false;
while (i < md.length) {
  let line = md[i];
  if (!line.trim() || line.trim() === "---") { i++; continue; }
  if (!/^\s*(- |\d+\. )/.test(line)) inList = false;
  if (line.startsWith("# ")) {
    // title page
    children.push(new Paragraph({ spacing: { before: 2400, after: 240 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "SafetyLens", font: FONT, size: 56, bold: true, color: "1F4E79" })] }));
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 },
      children: [new TextRun({ text: line.slice(2).replace(/^SafetyLens – /, ""), size: 30, color: "404040" })] }));
    sawTitle = true; i++; continue;
  }
  if (line.startsWith("## ") || line.startsWith("### ")) {
    if (pendingFig) { pendingFig.forEach(f => children.push(...figure(f))); pendingFig = null; }
    const h2 = line.startsWith("## ");
    const text = line.replace(/^#+ /, "");
    if (h2 && /^1\. Problem/.test(text)) {
      children.push(new Paragraph({ children: [new PageBreak()] }));
      children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Contents")] }));
      children.push(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));
      children.push(new Paragraph({ children: [new PageBreak()] }));
    }
    const m = text.match(/^(\d+\.\d+)/);
    section = m ? m[1] : null;
    if (section && FIGS[section]) pendingFig = FIGS[section];
    children.push(new Paragraph({ heading: h2 ? HeadingLevel.HEADING_1 : HeadingLevel.HEADING_2,
      children: [new TextRun(text)] }));
    i++; continue;
  }
  if (line.startsWith("|")) {
    const rows = [];
    while (i < md.length && md[i].startsWith("|")) rows.push(md[i++]);
    children.push(table(rows));
    children.push(new Paragraph({ spacing: { after: 80 }, children: [] }));
    if (pendingFig) { pendingFig.forEach(f => children.push(...figure(f))); pendingFig = null; }
    continue;
  }
  if (line.startsWith(">")) {
    const parts = [];
    while (i < md.length && md[i].startsWith(">")) parts.push(md[i++].replace(/^>\s?/, ""));
    children.push(new Paragraph({ spacing: { before: 120, after: 200 },
      border: { left: { style: BorderStyle.SINGLE, size: 18, color: "1F4E79", space: 8 } },
      shading: { type: ShadingType.CLEAR, color: "auto", fill: "EEF3F8" },
      children: runs(parts.join(" "), { size: 20 }) }));
    continue;
  }
  if (line.startsWith("```")) {
    i++;
    while (i < md.length && !md[i].startsWith("```")) {
      children.push(new Paragraph({ spacing: { before: 0, after: 0 },
        shading: { type: ShadingType.CLEAR, color: "auto", fill: "F2F2F2" },
        children: [new TextRun({ text: md[i], font: "Consolas", size: 18 })] }));
      i++;
    }
    i++; continue;
  }
  const bullet = line.match(/^(\s*)- (.*)/);
  const num = line.match(/^(\s*)(\d+)\. (.*)/);
  if (bullet || num) {
    if (!inList) { listInst++; inList = true; }
    const indent = (bullet || num)[1].length;
    let text = bullet ? bullet[2] : num[3];
    i++;
    while (i < md.length && /^\s{2,}\S/.test(md[i]) && !/^\s*(- |\d+\. )/.test(md[i])) text += " " + md[i++].trim();
    children.push(new Paragraph({
      numbering: { reference: bullet ? "bullets" : "numbers", level: indent >= 2 ? 1 : 0, instance: listInst },
      spacing: { after: 60 }, children: runs(text) }));
    continue;
  }
  // paragraph (join wrapped lines)
  let text = line.trim();
  i++;
  while (i < md.length && md[i].trim() && !/^(#|\||>|```|\s*- |\s*\d+\. |---)/.test(md[i])) text += " " + md[i++].trim();
  if (!sawTitle) continue;
  const isMeta = text.startsWith("**Project report");
  children.push(new Paragraph({ alignment: isMeta ? AlignmentType.CENTER : AlignmentType.LEFT,
    spacing: { after: isMeta ? 600 : 140 }, children: runs(text) }));
}

const doc = new Document({
  creator: "SafetyLens project",
  title: "SafetyLens – project report",
  styles: {
    default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 276, lineRule: d.LineRuleType.AUTO } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 32, bold: true, color: "1F4E79" },
        paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "2E75B6" },
        paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 360, hanging: 240 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 720, hanging: 240 } } } }] },
    { reference: "numbers", levels: [
      { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 360, hanging: 300 } } } },
      { level: 1, format: LevelFormat.DECIMAL, text: "%2.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 720, hanging: 300 } } } }] },
  ] },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 },
      margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "SafetyLens – academic prototype  ·  page ", size: 16, color: "808080" }),
        new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "808080" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(OUT, b); console.log("wrote", OUT); });
