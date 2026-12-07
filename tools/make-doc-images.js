#!/usr/bin/env node
// Synthetic document images for the Granite Docling / GLM-OCR comparisons (no private data, no fonts: a 5x7 bitmap font drawn by code).
// Usage: node tools/make-doc-images.js <output folder>
// Writes: line.png (one line of text), page.png (title + paragraphs), table.png (a ruled table), receipt.png (a till receipt).
"use strict";
const fs = require("fs");
const zlib = require("zlib");
const path = require("path");

const FONT = {
  " ": "0000000000", "!": "00005F0000", "\"": "0007000700", "#": "147F147F14", "$": "242A7F2A12", "%": "2313086462", "&": "3649552250",
  "'": "0005030000", "(": "001C224100", ")": "0041221C00", "*": "14083E0814", "+": "08083E0808", ",": "0050300000", "-": "0808080808",
  ".": "0060600000", "/": "2010080402", "0": "3E5149453E", "1": "00427F4000", "2": "4261514946", "3": "2141454B31", "4": "1814127F10",
  "5": "2745454539", "6": "3C4A494930", "7": "0171090503", "8": "3649494936", "9": "064949291E", ":": "0036360000", ";": "0056360000",
  "<": "0814224100", "=": "1414141414", ">": "0041221408", "?": "0201510906", "@": "324979413E", "A": "7E1111117E", "B": "7F49494936",
  "C": "3E41414122", "D": "7F4141221C", "E": "7F49494941", "F": "7F09090901", "G": "3E4149497A", "H": "7F0808087F", "I": "00417F4100",
  "J": "2040413F01", "K": "7F08142241", "L": "7F40404040", "M": "7F020C027F", "N": "7F0408107F", "O": "3E4141413E", "P": "7F09090906",
  "Q": "3E4151215E", "R": "7F09192946", "S": "4649494931", "T": "0101710101".replace("71", "7F"), "U": "3F4040403F", "V": "1F2040201F",
  "W": "3F4038403F", "X": "6314081463", "Y": "0708700807", "Z": "6151494543",
};

function canvas(w, h) { return { w, h, d: Buffer.alloc(w * h * 3, 255) }; }
function px(c, x, y, v) { if (x >= 0 && y >= 0 && x < c.w && y < c.h) { const i = (y * c.w + x) * 3; c.d[i] = c.d[i + 1] = c.d[i + 2] = v; } }
function rect(c, x, y, w, h, v = 0) { for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) px(c, x + i, y + j, v); }
function text(c, x, y, s, scale, v = 0) {
  let cx = x;
  for (const ch of s.toUpperCase()) {
    const g = FONT[ch] || FONT["?"];
    for (let col = 0; col < 5; col++) {
      const bits = parseInt(g.substr(col * 2, 2), 16);
      for (let row = 0; row < 7; row++) if (bits & (1 << row)) rect(c, cx + col * scale, y + row * scale, scale, scale, v);
    }
    cx += 6 * scale;
  }
  return cx;
}
function width(s, scale) { return s.length * 6 * scale; }

const T = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
function crc(b) { let c = 0xFFFFFFFF; for (const x of b) c = T[(c ^ x) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }
function chunk(type, data) {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type), data]);
  const c = Buffer.alloc(4); c.writeUInt32BE(crc(body));
  return Buffer.concat([len, body, c]);
}
function png(c) {
  const raw = Buffer.alloc((c.w * 3 + 1) * c.h);
  for (let y = 0; y < c.h; y++) { raw[y * (c.w * 3 + 1)] = 0; c.d.copy(raw, y * (c.w * 3 + 1) + 1, y * c.w * 3, (y + 1) * c.w * 3); }
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(c.w, 0); ihdr.writeUInt32BE(c.h, 4); ihdr[8] = 8; ihdr[9] = 2;
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]), chunk("IHDR", ihdr), chunk("IDAT", zlib.deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}

const out = process.argv[2];
if (!out) { console.error("usage: node tools/make-doc-images.js <output folder>"); process.exit(2); }
fs.mkdirSync(out, { recursive: true });
const save = (n, c) => { fs.writeFileSync(path.join(out, n), png(c)); console.log(n, c.w + "x" + c.h); };

{ // one line: wide, so llama.cpp scales it to 2048 x 256 (4 x 1 slices + overview = 5 blocks)
  const c = canvas(1024, 128); text(c, 24, 40, "THE QUICK BROWN FOX 0123456789", 4); save("line.png", c);
}
{ // a page: title and two paragraphs
  const c = canvas(768, 1024);
  text(c, 48, 64, "QUARTERLY REPORT", 8);
  const para = ["THIS DOCUMENT SUMMARIZES THE RESULTS", "OF THE THIRD QUARTER. SALES GREW BY", "12 PERCENT AND COSTS FELL BY 3 PERCENT.", "", "THE TEAM PLANS TO OPEN TWO NEW OFFICES", "IN THE NEXT YEAR AND TO HIRE 40 PEOPLE."];
  para.forEach((l, i) => text(c, 48, 220 + i * 44, l, 3));
  text(c, 48, 560, "CONTACT: INFO AT SITE", 3);
  save("page.png", c);
}
{ // a ruled table: 4 columns x 5 rows
  const c = canvas(1024, 512);
  const cols = [40, 400, 600, 800, 984], rows = [40, 120, 200, 280, 360, 440];
  cols.forEach((x) => rect(c, x - 1, rows[0], 3, rows[rows.length - 1] - rows[0] + 2));
  rows.forEach((y) => rect(c, cols[0], y - 1, cols[cols.length - 1] - cols[0] + 2, 3));
  const cells = [["ITEM", "QTY", "PRICE", "TOTAL"], ["APPLES", "4", "1.50", "6.00"], ["BREAD", "2", "2.25", "4.50"], ["MILK", "3", "0.99", "2.97"], ["COFFEE", "1", "7.80", "7.80"]];
  cells.forEach((r, j) => r.forEach((s, i) => text(c, cols[i] + 14, rows[j] + 24, s, 4)));
  save("table.png", c);
}
{ // a receipt
  const c = canvas(480, 800);
  text(c, 90, 30, "CORNER MARKET", 4);
  text(c, 60, 90, "12 MAIN STREET", 3);
  text(c, 60, 130, "DATE 2026-12-06 14:32", 3);
  rect(c, 40, 175, 400, 3);
  [["MILK 1L", "1.20"], ["BREAD", "2.10"], ["EGGS 12", "3.40"], ["COFFEE", "7.80"]].forEach(([n, p], i) => { text(c, 50, 200 + i * 48, n, 3); text(c, 440 - width(p, 3), 200 + i * 48, p, 3); });
  rect(c, 40, 410, 400, 3);
  text(c, 50, 430, "TOTAL", 4); text(c, 440 - width("14.50", 4), 430, "14.50", 4);
  text(c, 50, 500, "CARD PAYMENT", 3); text(c, 120, 700, "THANK YOU", 4);
  save("receipt.png", c);
}
