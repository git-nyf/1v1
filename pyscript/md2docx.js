const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, HeadingLevel, BorderStyle, WidthType,
  ShadingType, PageNumber, PageBreak, LevelFormat
} = require("docx");

const FONT = "Microsoft YaHei";
const MONO = "Consolas";
const BODY_SIZE = 21; // 10.5pt
const H1_SIZE = 32;   // 16pt
const H2_SIZE = 26;   // 13pt
const H3_SIZE = 23;   // 11.5pt
const QUOTE_SIZE = 19; // 9.5pt
const CODE_SIZE = 17;  // 8.5pt
const TABLE_SIZE = 18; // 9pt

const CONTENT_W = 9360; // US Letter 1" margins

const border = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };

// ── helpers ──
function makeRun(text, opts = {}) {
  return new TextRun({ text, font: opts.mono ? MONO : FONT, size: opts.size || BODY_SIZE, bold: !!opts.bold, color: opts.color || "2C3E50", ...opts.extra || {} });
}

function makePara(runs, opts = {}) {
  const spacing = { before: opts.spaceBefore || 60, after: opts.spaceAfter || 60, line: 360 };
  let paraOpts = { spacing, alignment: opts.align || AlignmentType.JUSTIFIED };
  if (opts.heading) paraOpts.heading = opts.heading;
  if (opts.pageBreakBefore) paraOpts.pageBreakBefore = true;
  return new Paragraph({ ...paraOpts, children: Array.isArray(runs) ? runs : [runs] });
}

function makeH1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { before: 360, after: 200 },
    children: [new TextRun({ text, font: FONT, size: H1_SIZE, bold: true, color: "2980B9" })]
  });
}

function makeH2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 280, after: 160 },
    children: [new TextRun({ text, font: FONT, size: H2_SIZE, bold: true, color: "2C3E50" })]
  });
}

function makeH3(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_3,
    spacing: { before: 200, after: 120 },
    children: [new TextRun({ text, font: FONT, size: H3_SIZE, bold: true, color: "2980B9" })]
  });
}

// Parse inline formatting: **bold**, `code`
function parseInline(text, baseSize = BODY_SIZE) {
  const runs = [];
  let remaining = text;
  while (remaining.length > 0) {
    const boldMatch = remaining.match(/^(.*?)\*\*(.+?)\*\*/);
    const codeMatch = remaining.match(/^(.*?)`([^`]+)`/);
    let match = null;
    let type = "";

    if (boldMatch && (!codeMatch || boldMatch.index <= codeMatch.index)) {
      match = boldMatch; type = "bold";
    } else if (codeMatch) {
      match = codeMatch; type = "code";
    }

    if (!match) {
      if (remaining) runs.push(makeRun(remaining, { size: baseSize }));
      break;
    }

    if (match[1]) runs.push(makeRun(match[1], { size: baseSize }));
    if (type === "bold") {
      // recursively parse bold content for nested code
      runs.push(makeRun(match[2], { size: baseSize, bold: true }));
    } else {
      runs.push(makeRun(match[2], { size: baseSize - 1, mono: true }));
    }
    remaining = remaining.slice(match[0].length);
  }
  return runs;
}

function makeTable(headers, rows) {
  const allRows = [headers, ...rows];
  const nCols = headers.length;
  const colW = Math.floor(CONTENT_W / nCols);

  const headerCells = headers.map((h, i) =>
    new TableCell({
      borders,
      width: { size: colW, type: WidthType.DXA },
      shading: { fill: "2980B9", type: ShadingType.CLEAR },
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      children: [new Paragraph({ children: [new TextRun({ text: h, font: FONT, size: TABLE_SIZE, bold: true, color: "FFFFFF" })] })]
    })
  );

  const dataRows = rows.map((row, ri) =>
    new TableRow({
      children: row.map((cell, ci) =>
        new TableCell({
          borders,
          width: { size: colW, type: WidthType.DXA },
          shading: { fill: ri % 2 === 0 ? "F8F9FA" : "FFFFFF", type: ShadingType.CLEAR },
          margins: { top: 50, bottom: 50, left: 100, right: 100 },
          children: [new Paragraph({ children: parseInline(cell, TABLE_SIZE) })]
        })
      )
    })
  );

  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: Array(nCols).fill(colW),
    rows: [new TableRow({ children: headerCells }), ...dataRows]
  });
}

function makeBlockquote(text) {
  return new Paragraph({
    spacing: { before: 80, after: 80, line: 320 },
    indent: { left: 360, right: 360 },
    border: { left: { style: BorderStyle.SINGLE, size: 12, color: "2980B9", space: 8 } },
    shading: { fill: "EBF5FB", type: ShadingType.CLEAR },
    children: parseInline(text, QUOTE_SIZE).map(r => {
      // slightly different color for quotes
      return new TextRun({ text: r.text || "", font: r.font || FONT, size: r.size || QUOTE_SIZE, bold: r.bold, color: "1A5276" });
    })
  });
}

function makeCodeLine(text) {
  return new Paragraph({
    spacing: { before: 0, after: 0, line: 280 },
    indent: { left: 200 },
    shading: { fill: "F4F4F4", type: ShadingType.CLEAR },
    children: [new TextRun({ text, font: MONO, size: CODE_SIZE, color: "555555" })]
  });
}

// ── main parser ──
function parseMarkdown(lines) {
  const children = [];
  let i = 0;
  let inCodeBlock = false;
  let inTable = false;
  let tableHeaders = [];
  let tableRows = [];
  let blockquoteLines = [];

  function flushBlockquote() {
    if (blockquoteLines.length > 0) {
      children.push(makeBlockquote(blockquoteLines.join(" ")));
      blockquoteLines = [];
    }
  }

  function flushTable() {
    if (inTable && tableHeaders.length > 0) {
      children.push(makeTable(tableHeaders, tableRows));
      children.push(new Paragraph({ spacing: { before: 60, after: 60 }, children: [] }));
      tableHeaders = [];
      tableRows = [];
      inTable = false;
    }
  }

  while (i < lines.length) {
    const raw = lines[i];
    const line = raw.trimEnd();

    // Code block
    if (line.trim().startsWith("```")) {
      flushBlockquote(); flushTable();
      inCodeBlock = !inCodeBlock;
      i++; continue;
    }
    if (inCodeBlock) {
      children.push(makeCodeLine(line));
      i++; continue;
    }

    // Empty line
    if (!line.trim()) {
      flushBlockquote(); flushTable();
      i++; continue;
    }

    // H1 (# )
    if (line.startsWith("# ") && !line.startsWith("## ")) {
      flushBlockquote(); flushTable();
      children.push(makeH1(line.slice(2)));
      i++; continue;
    }

    // H2 (## )
    if (line.startsWith("## ") && !line.startsWith("### ")) {
      flushBlockquote(); flushTable();
      children.push(new Paragraph({ spacing: { before: 80 }, children: [] }));
      children.push(makeH2(line.slice(3)));
      i++; continue;
    }

    // H3 (### )
    if (line.startsWith("### ")) {
      flushBlockquote(); flushTable();
      children.push(makeH3(line.slice(4)));
      i++; continue;
    }

    // HR (---)
    if (line.trim() === "---") {
      flushBlockquote(); flushTable();
      children.push(new Paragraph({
        spacing: { before: 120, after: 120 },
        border: { bottom: { style: BorderStyle.SINGLE, size: 1, color: "DDDDDD", space: 1 } },
        children: []
      }));
      i++; continue;
    }

    // Blockquote
    if (line.trim().startsWith("> ")) {
      flushTable();
      blockquoteLines.push(line.trim().slice(2));
      i++; continue;
    }

    // Table
    if (line.trim().startsWith("|") && line.trim().endsWith("|")) {
      flushBlockquote();
      const cells = line.trim().split("|").slice(1, -1).map(c => c.trim());
      if (cells.every(c => /^[\s\-:]+$/.test(c))) { i++; continue; } // separator row
      if (!inTable) { tableHeaders = cells; inTable = true; }
      else { tableRows.push(cells); }
      i++; continue;
    }

    // Regular paragraph
    flushBlockquote(); flushTable();
    const text = line.trim();
    if (text.startsWith("**") && text.includes("**", 2)) {
      // Bold-heavy line
      const clean = text.replace(/\*\*/g, "");
      children.push(makePara([makeRun(clean, { size: BODY_SIZE, bold: true })]));
    } else {
      const clean = text.replace(/\*\*/g, "");
      children.push(makePara(parseInline(text)));
    }
    i++;
  }

  flushBlockquote(); flushTable();
  return children;
}

// ── build document ──
const md = fs.readFileSync("d:/kaiwu_1v1/答辩问答准备.md", "utf-8");
const lines = md.split("\n");
const bodyChildren = parseMarkdown(lines);

const doc = new Document({
  styles: {
    default: {
      document: { run: { font: FONT, size: BODY_SIZE } }
    },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: H1_SIZE, bold: true, font: FONT, color: "2980B9" },
        paragraph: { spacing: { before: 360, after: 200 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: H2_SIZE, bold: true, font: FONT, color: "2C3E50" },
        paragraph: { spacing: { before: 280, after: 160 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: H3_SIZE, bold: true, font: FONT, color: "2980B9" },
        paragraph: { spacing: { before: 200, after: 120 }, outlineLevel: 2 } },
    ]
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 }
      }
    },
    headers: {
      default: new Header({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [new TextRun({ text: "王者荣耀 1v1 强化学习 AI — 答辩问答准备", font: FONT, size: 16, color: "999999" })]
        })]
      })
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [
            new TextRun({ text: "Page ", font: FONT, size: 16, color: "999999" }),
            new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "999999" })
          ]
        })]
      })
    },
    children: bodyChildren
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("d:/kaiwu_1v1/答辩问答准备.docx", buf);
  console.log("Done: 答辩问答准备.docx (" + buf.length + " bytes)");
});
