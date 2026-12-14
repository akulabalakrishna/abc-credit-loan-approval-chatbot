/**
 * build_presentation.js — ABC Credit Loan Approval Chatbot: 11-slide presentation deck.
 *
 * Builds a 11-slide, colourful, presenter-friendly PowerPoint deck in standard academic
 * researcher order (title -> agenda -> introduction & objectives -> dataset & cleaning ->
 * EDA & feature selection -> methodology & model -> threshold, results & benchmark ->
 * architecture & privacy -> live demo -> conclusion & future
 * scope -> thank you), matching the exact "ABC Credit Ride" theme, native editable charts,
 * drawn illustrations, IIT Madras branding, speaker notes, and embedded H.264 demo video
 * (Slide 9). Every number on the slides is copied from the project's own reports
 * (reports/*.md, reports/*.json); nothing is recomputed here.
 *
 * Inputs (same folder):  hero_bike.png, bike_small.png (from bike_art.js), demo.mp4 (the
 *                        submission/demo.webm converted to H.264), poster.png (video cover),
 *                        iitm_crest.png, iitm_watermark.png (from reports/figures).
 * Output:                ABC_Credit_Loan_Approval_Chatbot_ZDA25M012.pptx
 *
 * Run:  PPTX_SKILL_DIR=... NODE_PATH=./node_modules node build_presentation.js
 * Needs: pptxgenjs, react, react-dom, react-icons, sharp (npm) and the pptx skill's apply_theme.js.
 */
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const sharp = require("sharp");
const md = require("react-icons/md");

const SKILL_DIR = process.env.PPTX_SKILL_DIR;
const { applyTheme } = require(path.join(SKILL_DIR, "scripts", "apply_theme.js"));

const OUT = process.argv[2] || "ABC_Credit_Loan_Approval_Chatbot_ZDA25M012.pptx";

// ---------------------------------------------------------------- theme
const THEME = {
  name: "ABC Credit Ride",
  headFontFace: "Century Gothic",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F3B", lt1: "FFFFFF", dk2: "2B2D6E", lt2: "F3F5FB",
    accent1: "FF7A1A", accent2: "13B39B", accent3: "E8336D",
    accent4: "6C4CF1", accent5: "FFC21A", accent6: "1E9BF0",
    hlink: "1E9BF0", folHlink: "6C4CF1",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "ABC Credit Loan Approval Chatbot";
pres.subject = "PGAI Mini-Project 1 — 10-slide presentation";
pres.author = "Akula Balakrishna";
pres.company = "IIT Madras";

const C = pres.SchemeColor;
const ACC = { 1: C.accent1, 2: C.accent2, 3: C.accent3, 4: C.accent4, 5: C.accent5, 6: C.accent6 };
const ACC_HEX = { 1: HEX.accent1, 2: HEX.accent2, 3: HEX.accent3, 4: HEX.accent4, 5: HEX.accent5, 6: HEX.accent6 };
/** Text colour that stays readable on a solid accent fill. */
const ON = { 1: C.text1, 2: C.text1, 3: C.background1, 4: C.background1, 5: C.text1, 6: C.text1 };
const ON_HEX = { 1: HEX.dk1, 2: HEX.dk1, 3: "FFFFFF", 4: "FFFFFF", 5: HEX.dk1, 6: HEX.dk1 };

const W = 13.333, MX = 0.6, CW = W - 2 * MX; // content width 12.133

// ---------------------------------------------------------------- icons
const ICON_NAMES = [
  "MdListAlt", "MdBusiness", "MdPersonAdd", "MdLightbulb", "MdTimer", "MdShield", "MdFlag",
  "MdGpsFixed", "MdBolt", "MdVerifiedUser", "MdGavel", "MdTableChart", "MdPerson", "MdTwoWheeler",
  "MdCurrencyRupee", "MdLocationOn", "MdCleaningServices", "MdContentCopy", "MdCake", "MdMoneyOff",
  "MdTrendingUp", "MdSpellcheck", "MdCategory", "MdElderly", "MdCompareArrows", "MdArrowForward",
  "MdInsights", "MdShowChart", "MdHistory", "MdWc", "MdAccountTree", "MdSearch", "MdFilterAlt",
  "MdPsychology", "MdTune", "MdSmartToy", "MdEmojiEvents", "MdNewReleases", "MdBalance", "MdRule",
  "MdStorage", "MdAutoAwesome", "MdSpeed", "MdBuild", "MdLock", "MdQuestionAnswer", "MdFunctions",
  "MdPercent", "MdFingerprint", "MdAdminPanelSettings", "MdPlayCircle", "MdCheckCircle", "MdCancel",
  "MdWarning", "MdDoneAll", "MdCheck", "MdSchedule", "MdRocketLaunch", "MdGroups", "MdAssignment",
  "MdMonitorHeart", "MdTranslate", "MdSchool", "MdAssessment", "MdPieChart", "MdChat",
];
const ICONS = {}; // key "Name|HEX" -> data uri

async function renderIcon(name, hex) {
  const key = `${name}|${hex}`;
  if (ICONS[key]) return;
  const Comp = md[name];
  if (!Comp) throw new Error(`react-icons/md has no icon named ${name}`);
  const svg = renderToStaticMarkup(React.createElement(Comp, { color: `#${hex}`, size: "256" }))
    .replace(/currentColor/g, `#${hex}`);
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  ICONS[key] = "image/png;base64," + buf.toString("base64");
}
function ic(name, hex) {
  const v = ICONS[`${name}|${hex}`];
  if (!v) throw new Error(`icon not pre-rendered: ${name} ${hex}`);
  return v;
}

// ---------------------------------------------------------------- small helpers
const shadow = () => ({ type: "outer", color: HEX.dk1, opacity: 0.14, blur: 6, offset: 2, angle: 90 });
let OBJ = 0;
const oname = (s) => `${s}-${++OBJ}`;

/** Solid circle with a centred icon. `n` is an accent number or a scheme colour. */
function iconCircle(slide, x, y, d, n, iconName, iconHex) {
  const fill = typeof n === "number" ? ACC[n] : n;
  const ih = iconHex || (typeof n === "number" ? ON_HEX[n] : "FFFFFF");
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: oname("icon-circle") });
  const s = d * 0.58;
  slide.addImage({ data: ic(iconName, ih), x: x + (d - s) / 2, y: y + (d - s) / 2, w: s, h: s, objectName: oname("icon") });
}

/** Rounded card. tint = transparency of the accent fill (null -> white card with shadow). */
function card(slide, x, y, w, h, n, tint, extra = {}) {
  const fill = n == null ? { color: C.background1 } : { color: typeof n === "number" ? ACC[n] : n, transparency: tint == null ? 0 : tint };
  const o = { x, y, w, h, rectRadius: 0.12, fill, line: { type: "none" }, objectName: oname("card"), ...extra };
  if (n == null) o.shadow = shadow();
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, o);
}

/** Plain text box (left aligned, no inner margin unless asked). */
function tx(slide, text, x, y, w, h, o = {}) {
  slide.addText(text, { x, y, w, h, isTextBox: true, margin: 0, valign: "top", color: C.text1, fontSize: 14, objectName: oname("text"), ...o });
}

/** Header used on every content slide: icon circle + kicker + title (same position everywhere). */
function header(slide, kicker, title, iconName, n) {
  iconCircle(slide, MX, 0.3, 0.46, n, iconName);
  slide.addText(kicker, { placeholder: "kicker" });
  slide.addText(title, { placeholder: "title" });
}

/** Fresh chart option object (pptxgenjs mutates options, so never share one). */
function chartBase(extra) {
  return {
    catAxisLabelColor: HEX.dk1, valAxisLabelColor: "5B6283",
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
    valGridLine: { color: "E3E7F2", size: 0.75 }, catGridLine: { style: "none" },
    catAxisLineShow: true, catAxisLineColor: "C9D1E3", valAxisLineShow: false,
    showTitle: true, titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: HEX.dk1, titleBold: true,
    showValue: true, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: HEX.dk1, dataLabelFontBold: true,
    legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: HEX.dk1,
    ...extra,
  };
}

/** Linear colour ramp across hex stops. */
function ramp(stops, n) {
  const rgb = (h) => [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
  const out = [];
  for (let i = 0; i < n; i++) {
    const t = n === 1 ? 0 : i / (n - 1);
    const seg = Math.min(stops.length - 2, Math.floor(t * (stops.length - 1)));
    const lt = t * (stops.length - 1) - seg;
    const a = rgb(stops[seg]), b = rgb(stops[seg + 1]);
    out.push(a.map((v, k) => Math.round(v + (b[k] - v) * lt).toString(16).padStart(2, "0")).join("").toUpperCase());
  }
  return out;
}

// ---------------------------------------------------------------- layouts
// Every layout carries the IIT Madras branding: a transparent crest watermark in the centre
// of the slide (drawn first, so all content sits above it) and the crest in the top-right corner.
const WM = 4.6; // watermark size, inches
const BRAND = () => [
  { image: { path: "iitm_watermark.png", x: (W - WM) / 2, y: (7.5 - WM) / 2, w: WM, h: WM, altText: "IIT Madras crest watermark" } },
  { image: { path: "iitm_crest.png", x: W - MX - 0.62, y: 0.22, w: 0.62, h: 0.62, altText: "IIT Madras logo" } },
];
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk1 },
  objects: [
    ...BRAND(),
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 1.5, w: 6.9, h: 1.9, fontSize: 44, bold: true, color: C.background1, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    ...BRAND(),
    { placeholder: { options: { name: "kicker", type: "body", x: 1.2, y: 0.3, w: 9, h: 0.46, fontSize: 13, bold: true, color: C.accent1, valign: "middle", margin: 0, charSpacing: 2 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.84, w: CW, h: 0.78, fontSize: 32, bold: true, color: C.text1, align: "left", valign: "top", margin: 0 }, text: "" } },
    { text: { text: "ABC Credit  ·  Loan Approval Chatbot", options: { x: MX, y: 7.02, w: 6, h: 0.3, fontSize: 10, color: C.text2, margin: 0, valign: "middle" } } },
  ],
  slideNumber: { x: 12.23, y: 7.02, w: 0.5, h: 0.3, fontSize: 10, color: "5B6283", align: "right" },
});
pres.defineSlideMaster({
  title: "END_DARK",
  background: { color: HEX.dk1 },
  objects: [
    ...BRAND(),
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 2.5, w: 12.13, h: 1.5, fontSize: 72, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 }, text: "" } },
  ],
});

// ---------------------------------------------------------------- 11 slides

/** Slide 1: Title & candidate / guide cards (identical to reference Slide 1). */
function slide1Title() {
  pres.addSection({ title: "Opening" });
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Opening" });
  tx(s, [
    { text: "IIT MADRAS ZANZIBAR CAMPUS", options: { breakLine: true } },
    { text: "PGAI MINI-PROJECT 1", options: { fontSize: 13, color: C.background2 } },
  ], MX, 0.42, 7.0, 0.8, { fontSize: 17, bold: true, color: C.accent5, valign: "middle", charSpacing: 2 });

  s.addText("ABC Credit Loan Approval Chatbot", { placeholder: "title" });
  tx(s, [
    { text: "An ML-powered chatbot for instant", options: { breakLine: true } },
    { text: "two-wheeler loan decisions" },
  ], MX, 3.45, 6.9, 0.8, { fontSize: 20, color: C.background2 });

  const people = [
    [MX, 3.75, 1, "MdPerson", "PRESENTED BY", "Akula Balakrishna", ["Roll No: ZDA25M012", "Z6008 Elective", "Generative AI & Agentic AI"]],
    [MX + 3.95, 2.95, 2, "MdSchool", "GUIDED BY", "Prof. Naveen N", ["(9 Naveen N 201)", "IIT Madras", "Zanzibar Campus"]],
  ];
  people.forEach(([x, w, n, icon, label, name, lines]) => {
    card(s, x, 4.45, w, 2.45, C.text2, 0);
    iconCircle(s, x + 0.25, 4.65, 0.55, n, icon);
    tx(s, label, x + 0.95, 4.65, w - 1.1, 0.55, { fontSize: 12, bold: true, color: C.accent5, charSpacing: 2, valign: "middle" });
    tx(s, name, x + 0.25, 5.32, w - 0.4, 0.45, { fontSize: 20, bold: true, color: C.background1, fontFace: "+mj-lt" });
    tx(s, lines.map((t, i) => ({ text: t, options: i < lines.length - 1 ? { breakLine: true } : {} })),
      x + 0.25, 5.82, w - 0.4, 0.95, { fontSize: 14, color: C.background2 });
  });

  s.addImage({ path: "hero_bike.png", x: 7.65, y: 0.95, w: 5.4, h: 5.4, objectName: "hero-bike", altText: "Illustration of a two-wheeler with an approval chat bubble and a rupee coin" });
  s.addNotes(
    "Good morning. I am Akula Balakrishna, roll number ZDA25M012, from the Z6008 Generative AI and Agentic AI elective, " +
    "and my guide is Prof. Naveen N. My project is the ABC Credit Loan Approval Chatbot: a chatbot that asks a two-wheeler " +
    "loan applicant a few short questions and gives an instant Approve or Decline decision using a trained machine-learning model."
  );
}

/** Slide 2: Agenda ("What We Will Cover") following standard academic researcher order. */
function slide2Agenda() {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Opening" });
  header(s, "AGENDA", "What We Will Cover", "MdListAlt", 4);
  const items = [
    ["Introduction & Objectives", "The problem, our goals, X and Y targets"],
    ["Dataset & Data Cleaning", "108K applications, issues found and fixed"],
    ["EDA & Feature Selection", "Past decision patterns and the 5 questions"],
    ["Methodology & Model", "80/20 pipeline, LightGBM & Optuna tuning"],
    ["Threshold, Results & Benchmark", "Cut-off 0.07, hold-out scores & 94.7% trap"],
    ["Architecture & Privacy", "Decision flow, PII masking and audit logs"],
    ["Live Demo", "Three real applicant journeys"],
    ["Conclusion & Next Steps", "Results, limitations and next steps"],
  ];
  const cols = [1, 6, 4, 2, 3, 5, 1, 6];
  const tw = (CW - 0.4) / 2, th = 1.04, gy = 0.24, y0 = 1.9;
  items.forEach(([a, b], i) => {
    const col = Math.floor(i / 4), row = i % 4;
    const x = MX + col * (tw + 0.4), y = y0 + row * (th + gy);
    const n = cols[i];
    card(s, x, y, tw, th, n, 86);
    s.addShape(pres.shapes.OVAL, { x: x + 0.22, y: y + 0.17, w: 0.7, h: 0.7, fill: { color: ACC[n] }, line: { type: "none" }, objectName: oname("agenda-num") });
    tx(s, String(i + 1).padStart(2, "0"), x + 0.22, y + 0.17, 0.7, 0.7, { fontSize: 20, bold: true, color: ON[n], align: "center", valign: "middle", fontFace: "+mj-lt" });
    tx(s, a, x + 1.15, y + 0.17, tw - 1.35, 0.38, { fontSize: 18, bold: true });
    tx(s, b, x + 1.15, y + 0.56, tw - 1.35, 0.34, { fontSize: 14, color: C.text2 });
  });
  s.addNotes(
    "This presentation follows standard research order: problem and objectives, dataset and cleaning, exploratory analysis and feature selection, " +
    "methodology and LightGBM modelling, threshold and hold-out evaluation, architecture and privacy, the recorded live demo, and the conclusion and next steps."
  );
}

/** Slide 3: Introduction, Speed vs Assessment trade-off, 4 Objectives, Golden Rule. */
function slide2IntroObjectives() {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Opening" });
  header(s, "INTRODUCTION & OBJECTIVES", "Business Problem & Project Goals", "MdFlag", 1);

  // Top-left: context card
  card(s, MX, 1.76, 6.08, 1.88, null);
  const ctxRows = [
    [6, "MdBusiness", "ABC Credit:", "Indian NBFC (15+ yrs, 10+ products); dealership two-wheeler loans"],
    [4, "MdPersonAdd", "Applicants:", "Many first-time borrowers needing a quick, informed decision"],
    [2, "MdLightbulb", "Solution:", "Chatbot + policy rules + ML model for instant in-principle calls"],
  ];
  ctxRows.forEach(([n, icon, head, body], i) => {
    const ry = 1.88 + i * 0.56;
    iconCircle(s, MX + 0.18, ry + 0.04, 0.42, n, icon);
    tx(s, [{ text: head + " ", options: { bold: true } }, { text: body, options: { color: C.text2 } }],
      MX + 0.72, ry, 5.2, 0.50, { fontSize: 13, valign: "middle" });
  });

  // Top-right: Speed vs Assessment trade-off
  card(s, 6.92, 1.76, 5.81, 1.88, 6, 90);
  tx(s, "Two goals pull in opposite directions", 6.92, 1.84, 5.81, 0.30, { fontSize: 15, bold: true, align: "center" });
  const d = 1.28, cy = 2.22;
  [[7.32, 1, "MdTimer", "SPEED", "Fewer questions"], [11.05, 3, "MdShield", "ASSESSMENT", "Past decline patterns"]].forEach(([x, n, icon, h, b]) => {
    s.addShape(pres.shapes.OVAL, { x, y: cy, w: d, h: d, fill: { color: ACC[n] }, line: { type: "none" }, objectName: oname("goal-circle") });
    s.addImage({ data: ic(icon, ON_HEX[n]), x: x + d / 2 - 0.19, y: cy + 0.16, w: 0.38, h: 0.38, objectName: oname("goal-icon") });
    tx(s, h, x, cy + 0.58, d, 0.28, { fontSize: 12, bold: true, color: ON[n], align: "center", fontFace: "+mj-lt" });
    tx(s, b, x + 0.06, cy + 0.86, d - 0.12, 0.32, { fontSize: 10, color: ON[n], align: "center" });
  });
  s.addShape(pres.shapes.LINE, { x: 8.78, y: cy + d / 2, w: 2.08, h: 0, line: { color: C.text2, width: 2.5, beginArrowType: "triangle", endArrowType: "triangle" }, objectName: "tradeoff-arrow" });
  tx(s, "balance both", 9.0, cy + d / 2 + 0.10, 1.64, 0.26, { fontSize: 11, color: C.text2, align: "center", italic: true });

  // Middle row: 4 project objectives
  const objs = [
    [1, "MdTimer", "Customer Experience", "X ≤ 2 min", "Finish quickly with minimal questions"],
    [4, "MdGpsFixed", "Accuracy", "≥ 60% recall", "Compare benchmarks & catch declines"],
    [6, "MdBolt", "Real-time Decision", "Y ≤ 2 s", "Approve / Decline after final input"],
    [2, "MdVerifiedUser", "Logging & Privacy", "Audit logging", "Record events & redact unexpected text"],
  ];
  const cw = (CW - 3 * 0.26) / 4;
  objs.forEach(([n, icon, h, target, b], i) => {
    const x = MX + i * (cw + 0.26), y = 3.82;
    card(s, x, y, cw, 2.02, n, 86);
    iconCircle(s, x + cw / 2 - 0.28, y + 0.14, 0.56, n, icon);
    tx(s, h, x + 0.12, y + 0.76, cw - 0.24, 0.30, { fontSize: 14, bold: true, align: "center" });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.28, y: y + 1.10, w: cw - 0.56, h: 0.42, rectRadius: 0.21, fill: { color: ACC[n] }, line: { type: "none" }, objectName: oname("target-pill") });
    tx(s, target, x + 0.28, y + 1.10, cw - 0.56, 0.42, { fontSize: 16, bold: true, color: ON[n], align: "center", valign: "middle", fontFace: "+mj-lt" });
    tx(s, b, x + 0.16, y + 1.56, cw - 0.32, 0.42, { fontSize: 12, color: C.text2, align: "center" });
  });

  // Bottom dark banner: Golden rule
  card(s, MX, 6.00, CW, 0.84, C.text1, 0);
  iconCircle(s, MX + 0.22, 6.12, 0.60, 5, "MdGavel");
  tx(s, [
    { text: "Golden rule:  ", options: { bold: true, color: C.accent5 } },
    { text: "the credit decision comes strictly from the ML model + deterministic policy rules." },
  ], MX + 1.0, 6.00, CW - 1.2, 0.84, { fontSize: 16, color: C.background1, valign: "middle" });

  s.addNotes(
    "ABC Credit finances two-wheelers at dealerships for many first-time borrowers. The project chooses X = 2 minutes, Y = 2 seconds " +
    "and a 60 percent recall target for historical declines. Historical labels are past underwriting decisions, not observed repayment defaults. " +
    "The official benchmark was not specified. Credit decisions come solely from the ML model and deterministic policy rules."
  );
}

/** Slide 3: Dataset at a glance + Data cleaning issues found & fixed. */
function slide3DataCleaning() {
  pres.addSection({ title: "Data" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data" });
  header(s, "DATASET & DATA CLEANING", "108,423 Applications: Imbalance & Fixes", "MdTableChart", 6);

  // Left: 3 KPI pills + Doughnut chart + 18:1 banner
  const stats = [[6, "108,423", "raw rows"], [4, "17", "columns"], [3, "5.3%", "5,698 declined"]];
  const sw = (4.55 - 2 * 0.14) / 3;
  stats.forEach(([n, big, small], i) => {
    const x = MX + i * (sw + 0.14);
    card(s, x, 1.76, sw, 0.92, n, 0);
    tx(s, big, x + 0.08, 1.82, sw - 0.16, 0.46, { fontSize: 21, bold: true, color: ON[n], align: "center", fontFace: "+mj-lt" });
    tx(s, small, x + 0.08, 2.30, sw - 0.16, 0.32, { fontSize: 11, color: ON[n], align: "center" });
  });

  s.addChart(pres.charts.DOUGHNUT, [{ name: "Decision", labels: ["Approved  94.7%", "Declined  5.3%"], values: [102711, 5698] }], chartBase({
    x: MX, y: 2.78, w: 4.55, h: 3.38, holeSize: 58, chartColors: [HEX.accent2, HEX.accent3],
    title: "Decision split (108,409 cleaned rows)", showPercent: false, showValue: false,
    showLegend: true, legendPos: "b", legendFontSize: 12, dataBorder: { pt: 2, color: "FFFFFF" },
  }));

  card(s, MX, 6.26, 4.55, 0.56, 3, 88);
  tx(s, "18 approvals for every 1 decline · 4 field groups", MX, 6.26, 4.55, 0.56, { fontSize: 13, bold: true, align: "center", valign: "middle" });

  // Right: 8 data issues found & fixed (2 cols x 4 rows)
  tx(s, "Data issues found & fixed → 108,409 clean rows", 5.42, 1.74, 7.31, 0.34, { fontSize: 15, bold: true });
  const issues = [
    [3, "MdContentCopy", "1 + 13", "Blank & exact duplicate rows", "Removed → 108,409 rows"],
    [1, "MdCake", "19", "Blank Age values (read as text)", "Converted + median fill"],
    [1, "MdMoneyOff", "626 / 65", "0 salary may be real; LTV = 0", "Treated as missing + flag"],
    [1, "MdTrendingUp", "₹9.8 lakh", "Extreme monthly salary outlier", "Capped at learned limits"],
    [4, "MdSpellcheck", "2 spellings", "'125 CC DISC' vs '125CC DISC'", "Normalised to one label"],
    [4, "MdCategory", "8 / 9 / 1", "Rare: NONEARNMEM, SCOOTY, 165 CC", "Grouped as OTHER"],
    [2, "MdElderly", "1,105", "Aged 61–69 (policy is 18–60)", "Kept; chatbot rule stops"],
    [2, "MdCompareArrows", "3 groups", "Same details, opposite labels", "Kept as genuine noise"],
  ];
  const cw = 3.55, ch = 1.00, gx = 0.21, gy = 0.12;
  issues.forEach(([n, icon, big, issue, fix], i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 5.42 + col * (cw + gx), y = 2.12 + row * (ch + gy);
    card(s, x, y, cw, ch, n, 87);
    iconCircle(s, x + 0.14, y + 0.12, 0.44, n, icon);
    tx(s, big, x + 0.68, y + 0.10, cw - 0.80, 0.34, { fontSize: 16, bold: true, fontFace: "+mj-lt" });
    tx(s, issue, x + 0.68, y + 0.42, cw - 0.80, 0.26, { fontSize: 11, color: C.text2 });
    s.addImage({ data: ic("MdArrowForward", ACC_HEX[n] === HEX.accent5 ? HEX.dk1 : ACC_HEX[n]), x: x + 0.66, y: y + 0.70, w: 0.22, h: 0.22, objectName: oname("fix-arrow") });
    tx(s, fix, x + 0.94, y + 0.68, cw - 1.04, 0.26, { fontSize: 11, bold: true });
  });

  const legend = [[3, "Removed"], [1, "Repaired + flagged"], [4, "Normalised / grouped"], [2, "Kept on purpose"]];
  legend.forEach(([n, t], i) => {
    const x = 5.42 + i * 1.86;
    s.addShape(pres.shapes.OVAL, { x, y: 6.60, w: 0.20, h: 0.20, fill: { color: ACC[n] }, line: { type: "none" }, objectName: oname("legend-dot") });
    tx(s, t, x + 0.28, 6.55, 1.54, 0.30, { fontSize: 11, color: C.text2, valign: "middle" });
  });

  s.addNotes(
    "The training file has 108,423 historical rows and 17 columns across applicant, vehicle, loan, and location groups. " +
    "Only 5.3 percent were declined (about 18 approvals per decline), so approve-all is 94.7 percent accurate and we focus on ROC-AUC, PR-AUC and decline recall. " +
    "One blank row and 13 duplicates were removed (108,409 clean rows). Zero LTV and zero salary were treated as missing (601 zero-salary rows were students; " +
    "salary feeds the separate affordability check, not the deployed predictive model). Rare categories were grouped and conflicting labels retained."
  );
}

/** Slide 4: EDA LTV deciles + 5-Question Feature Selection. */
function slide4EDAFeatures() {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data" });
  header(s, "EDA & FEATURE SELECTION", "Key Patterns & Five Model Questions", "MdInsights", 3);

  // Left: LTV decile chart + 2x2 EDA insight cards
  const ltvVals = [0.57, 1.0, 1.66, 2.4, 3.35, 4.74, 7.01, 7.77, 9.4, 14.7];
  s.addChart(pres.charts.BAR, [{ name: "Decline rate", labels: ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"], values: ltvVals }], chartBase({
    x: MX, y: 1.76, w: 6.15, h: 3.40, barDir: "col", barGapWidthPct: 45,
    chartColors: ramp([HEX.accent2, HEX.accent5, HEX.accent1, HEX.accent3], 10),
    title: "Decline rate (%) by LTV decile (1 = lowest, 10 = highest)",
    showLegend: false, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0"%"',
    valAxisLabelFormatCode: '0"%"', valAxisMaxVal: 16, valAxisMajorUnit: 4,
    showCatAxisTitle: true, catAxisTitle: "LTV decile", catAxisTitleFontSize: 11, catAxisTitleColor: "5B6283", catAxisTitleFontFace: "+mn-lt",
  }));

  const insights = [
    [3, "MdShowChart", "LTV: strongest signal", "0.6% → 14.7% across deciles"],
    [6, "MdLocationOn", "Pincode: #2 field", "Single-field AUC 0.649"],
    [2, "MdHistory", "Active loan: fewer declines", "4.2% vs 6.2% without"],
    [4, "MdWc", "Gender: similar rates", "5.25% vs 5.29%; not proof"],
  ];
  insights.forEach(([n, icon, h, b], i) => {
    const x = MX + (i % 2) * 3.12, y = 5.28 + Math.floor(i / 2) * 0.82;
    card(s, x, y, 3.02, 0.74, n, 87);
    iconCircle(s, x + 0.12, y + 0.15, 0.44, n, icon);
    tx(s, h, x + 0.66, y + 0.08, 2.28, 0.28, { fontSize: 12, bold: true });
    tx(s, b, x + 0.66, y + 0.38, 2.28, 0.30, { fontSize: 11, color: C.text2 });
  });

  // Right: 5-question AUC bar chart + 7 chatbot questions
  s.addChart(pres.charts.BAR, [{ name: "% of 9-question ROC-AUC", labels: ["Down\npay", "+ Bike", "+ Pin", "+ Age", "+ Active"], values: [89.33, 96.28, 98.52, 99.16, 99.67] }], chartBase({
    x: 7.00, y: 1.76, w: 5.73, h: 2.52, barDir: "col", barGapWidthPct: 42,
    chartColors: [HEX.accent6, HEX.accent2, HEX.accent4, HEX.accent3, HEX.accent1],
    title: "ROC-AUC vs 9-question model (%)",
    showLegend: false, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0"%"',
    valAxisMinVal: 80, valAxisMaxVal: 100, valAxisMajorUnit: 5, valAxisLabelFormatCode: '0"%"',
  }));

  tx(s, "Up to 7 questions + price check", 7.00, 4.34, 5.73, 0.30, { fontSize: 14, bold: true });
  const modelQs = [
    ["Age", "8 s"], ["Vehicle + confirm price", "17 s"], ["Down payment → loan & LTV", "12 s"],
    ["Pincode → city tier", "10 s"], ["Any active loan right now?", "5 s"],
  ];
  modelQs.forEach(([q, sec], i) => {
    const y = 4.70 + i * 0.44;
    card(s, 7.00, y, 3.42, 0.38, 1, 88);
    s.addShape(pres.shapes.OVAL, { x: 7.06, y: y + 0.04, w: 0.30, h: 0.30, fill: { color: ACC[1] }, line: { type: "none" }, objectName: oname("q-num") });
    tx(s, String(i + 1), 7.06, y + 0.04, 0.30, 0.30, { fontSize: 11, bold: true, color: ON[1], align: "center", valign: "middle" });
    tx(s, q, 7.44, y, 2.48, 0.38, { fontSize: 12, valign: "middle" });
    tx(s, sec, 9.94, y, 0.42, 0.38, { fontSize: 11, color: C.text2, align: "right", valign: "middle" });
  });

  const policyQs = [["Employment *", "8 s"], ["Monthly income *", "12 s"]];
  policyQs.forEach(([q, sec], i) => {
    const y = 4.70 + i * 0.44;
    card(s, 10.52, y, 2.21, 0.38, 4, 88);
    s.addShape(pres.shapes.OVAL, { x: 10.58, y: y + 0.04, w: 0.30, h: 0.30, fill: { color: ACC[4] }, line: { type: "none" }, objectName: oname("q-num") });
    tx(s, String(i + 6), 10.58, y + 0.04, 0.30, 0.30, { fontSize: 11, bold: true, color: ON[4], align: "center", valign: "middle" });
    tx(s, q, 10.92, y, 1.38, 0.38, { fontSize: 11, valign: "middle" });
    tx(s, sec, 12.30, y, 0.38, 0.38, { fontSize: 10, color: C.text2, align: "right", valign: "middle" });
  });
  tx(s, "* Policy only; income skipped in some cases", 10.52, 5.60, 2.21, 0.34, { fontSize: 10, color: C.accent4, bold: true });
  card(s, 10.52, 5.98, 2.21, 0.86, C.text1, 0);
  tx(s, [
    { text: "99.67% AUC retained", options: { breakLine: true, bold: true, color: C.accent5 } },
    { text: "≈ 102 s est. · pending", options: { fontSize: 11, color: C.background2 } },
  ], 10.62, 6.04, 2.01, 0.74, { fontSize: 12, valign: "middle", align: "center" });

  s.addNotes(
    "EDA shows associations with historical decline decisions, not measured default risk or causation. Decline rates climb across LTV deciles (0.6% to 14.7%); " +
    "similar aggregate gender rates (5.25% vs 5.29%) do not prove fairness. Five predictive questions reach 0.7681 ROC-AUC versus 0.7706 for 9 questions (99.67%). " +
    "The chatbot asks up to 7 numbered questions plus a price confirmation; 102 seconds is an estimate with human timing observations still pending."
  );
}

/** Slide 5: Methodology pipeline + 80/20 split + Model selection (LightGBM). */
function slide5MethodModel() {
  pres.addSection({ title: "Method & Results" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method & Results" });
  header(s, "METHODOLOGY & MODEL", "Our Pipeline & Choosing LightGBM", "MdPsychology", 4);

  // Top: 6-step flow
  const steps = [
    [6, "MdSearch", "Data Audit", "Clean 108,423 rows"],
    [3, "MdInsights", "EDA", "Study decline patterns"],
    [1, "MdFilterAlt", "Features", "9 → 5 model questions"],
    [4, "MdPsychology", "Modelling", "5 families + Optuna"],
    [2, "MdTune", "Threshold", "t = 0.07 (≥ 60% recall)"],
    [5, "MdSmartToy", "Chatbot", "Streamlit + SQLite log"],
  ];
  const step = CW / 6, d = 0.68;
  steps.forEach(([n, icon, h, b], i) => {
    const cx = MX + step * i + step / 2;
    if (i < steps.length - 1) {
      s.addShape(pres.shapes.LINE, { x: cx + d / 2 + 0.06, y: 2.08, w: step - d - 0.12, h: 0, line: { color: "B8C0D6", width: 2.2, endArrowType: "triangle" }, objectName: oname("step-arrow") });
    }
    iconCircle(s, cx - d / 2, 1.74, d, n, icon);
    s.addShape(pres.shapes.OVAL, { x: cx + 0.12, y: 1.70, w: 0.28, h: 0.28, fill: { color: C.text1 }, line: { color: C.background1, width: 1.2 }, objectName: oname("step-num") });
    tx(s, String(i + 1), cx + 0.12, 1.70, 0.28, 0.28, { fontSize: 10, bold: true, color: C.background1, align: "center", valign: "middle" });
    tx(s, h, cx - step / 2 + 0.04, 2.46, step - 0.08, 0.28, { fontSize: 14, bold: true, align: "center" });
    tx(s, b, cx - step / 2 + 0.06, 2.74, step - 0.12, 0.30, { fontSize: 11, color: C.text2, align: "center" });
  });

  // Middle: 80% / 20% split bar
  const bx = MX, by = 3.28, bh = 0.42, w80 = CW * 0.8, w20 = CW - w80;
  tx(s, "80% training · 86,727 rows · 5-fold cross-validation", bx, 3.04, w80, 0.22, { fontSize: 11, color: C.accent4, bold: true });
  tx(s, "20% internal test · 21,682 rows", bx + w80 + 0.08, 3.04, w20, 0.22, { fontSize: 11, color: C.accent1, bold: true });
  const fw = (w80 - 4 * 0.06) / 5;
  for (let f = 0; f < 5; f++) {
    const fx = bx + f * (fw + 0.06);
    s.addShape(pres.shapes.RECTANGLE, { x: fx, y: by, w: fw, h: bh, fill: { color: C.accent4, transparency: f === 2 ? 0 : 25 }, line: { type: "none" }, objectName: oname("fold") });
    tx(s, `Fold ${f + 1}`, fx, by, fw, bh, { fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
  }
  s.addShape(pres.shapes.RECTANGLE, { x: bx + w80 + 0.08, y: by, w: w20 - 0.08, h: bh, fill: { color: C.accent1 }, line: { type: "none" }, objectName: "holdout-block" });
  tx(s, "Internal test", bx + w80 + 0.08, by, w20 - 0.08, bh, { fontSize: 12, bold: true, color: C.text1, align: "center", valign: "middle" });
  s.addImage({ data: ic("MdArrowForward", HEX.accent2), x: bx, y: 3.74, w: 0.24, h: 0.24, objectName: "refit-arrow" });
  tx(s, "Final model refit on 100% of cleaned data (108,409 rows) for the live chatbot", bx + 0.32, 3.73, CW - 0.32, 0.26, { fontSize: 12, color: C.text2 });

  // Bottom-left: PR-AUC horizontal bar chart
  s.addChart(pres.charts.BAR, [{ name: "PR-AUC", labels: ["Dummy (baseline)", "Random Forest", "CatBoost", "Logistic Regression", "LightGBM (tuned)"], values: [0.053, 0.158, 0.166, 0.170, 0.173] }], chartBase({
    x: MX, y: 4.08, w: 6.35, h: 2.80, barDir: "bar", barGapWidthPct: 42,
    chartColors: ["B8C0D6", HEX.accent6, HEX.accent2, HEX.accent4, HEX.accent1],
    title: "PR-AUC, 5-fold cross-validation (higher = better)", showLegend: false,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0, valAxisMaxVal: 0.2, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00",
    catAxisLabelFontSize: 12,
  }));

  // Bottom-right: Why LightGBM?
  const why = [
    [1, "MdEmojiEvents", "Best CV scores", "PR-AUC 0.173 · ROC-AUC 0.783 in 5-fold CV"],
    [4, "MdTune", "Tuned with Optuna", "60 trials; over-fitting gap cut from 0.190 to 0.086"],
    [2, "MdNewReleases", "Unseen categories + SHAP", "Pipeline handles unseen levels; grouped SHAP when scored"],
  ];
  why.forEach(([n, icon, h, b], i) => {
    const y = 4.10 + i * 0.94;
    card(s, 7.22, y, 5.51, 0.84, null);
    iconCircle(s, 7.38, y + 0.14, 0.56, n, icon);
    tx(s, h, 8.10, y + 0.08, 4.45, 0.30, { fontSize: 15, bold: true });
    tx(s, b, 8.10, y + 0.40, 4.45, 0.38, { fontSize: 12, color: C.text2 });
  });

  s.addNotes(
    "The evaluated model was tuned with 5-fold CV on 86,727 training rows and tested on an internal 21,682-row hold-out (not the official hidden test). " +
    "The live chatbot uses a model refit on all 108,409 cleaned rows. Tuned LightGBM achieved 0.173 PR-AUC and 0.783 ROC-AUC in 5-fold CV, " +
    "with its train-to-validation gap reduced from 0.190 to 0.086 across 60 Optuna trials."
  );
}

/** Slide 6: Threshold t=0.07, Internal Test Confusion Matrix & Benchmark Comparison. */
function slide6ResultsBenchmark() {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method & Results" });
  header(s, "THRESHOLD, RESULTS & BENCHMARK", "Cut-off t = 0.07 & Internal Test (21,682 Rows)", "MdAssessment", 1);

  // Top: Threshold split band
  const by = 1.74, bh = 0.58, wA = CW * 0.758;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: by, w: wA, h: bh, rectRadius: 0.1, fill: { color: C.accent2 }, line: { type: "none" }, objectName: "approve-band" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX + wA + 0.05, y: by, w: CW - wA - 0.05, h: bh, rectRadius: 0.1, fill: { color: C.accent3 }, line: { type: "none" }, objectName: "decline-band" });
  s.addImage({ data: ic("MdCheckCircle", HEX.dk1), x: MX + 0.20, y: by + 0.12, w: 0.34, h: 0.34, objectName: "approve-icon" });
  tx(s, [{ text: "APPROVE", options: { bold: true } }, { text: "   p < 0.07   ·   76 of 100" }], MX + 0.64, by, wA - 0.8, bh, { fontSize: 16, valign: "middle", color: C.text1 });
  tx(s, [{ text: "DECLINE", options: { bold: true } }, { text: "  p ≥ 0.07 · 24 of 100" }], MX + wA + 0.18, by, CW - wA - 0.26, bh, { fontSize: 13, valign: "middle", color: C.background1 });
  s.addShape(pres.shapes.ISOSCELES_TRIANGLE, { x: MX + wA - 0.11, y: by + bh + 0.03, w: 0.24, h: 0.18, fill: { color: C.text1 }, line: { type: "none" }, objectName: "cutoff-marker" });
  tx(s, "cut-off t = 0.07 — cheapest cut-off meeting ≥ 60% recall (assumed 5:1 cost ₹10,804 vs ₹2,161; not observed losses)",
    MX, by + bh + 0.04, wA - 0.20, 0.28, { fontSize: 11, color: C.text2, bold: true });

  // Bottom-left: Confusion matrix + 6 metric tiles
  const gx = 1.68, gy = 3.06, cw = 2.02, ch = 1.18, g = 0.10;
  tx(s, "Pred: Approve", gx, 2.74, cw, 0.28, { fontSize: 12, bold: true, align: "center", color: C.text2 });
  tx(s, "Pred: Decline", gx + cw + g, 2.74, cw, 0.28, { fontSize: 12, bold: true, align: "center", color: C.text2 });
  tx(s, "Historically\napproved", MX, gy, 1.02, ch, { fontSize: 12, bold: true, valign: "middle", color: C.text2 });
  tx(s, "Historically\ndeclined", MX, gy + ch + g, 1.02, ch, { fontSize: 12, bold: true, valign: "middle", color: C.text2 });
  const cells = [
    [0, 0, 2, 70, "16,000", "Matched approvals"],
    [1, 0, 1, 70, "4,542", "Past approvals flagged"],
    [0, 1, 3, 70, "443", "Past declines missed"],
    [1, 1, 2, 0, "697", "Past declines caught"],
  ];
  cells.forEach(([c, r, n, t, big, small]) => {
    const x = gx + c * (cw + g), y = gy + r * (ch + g);
    card(s, x, y, cw, ch, n, t);
    tx(s, big, x, y + 0.18, cw, 0.48, { fontSize: 24, bold: true, align: "center", fontFace: "+mj-lt" });
    tx(s, small, x + 0.08, y + 0.72, cw - 0.16, 0.38, { fontSize: 11, align: "center" });
  });

  const tiles = [
    [6, "ROC-AUC", "0.784 ✓"], [4, "PR-AUC", "0.184 ✓"], [2, "Declined recall", "61.1% ✓"],
    [1, "Accuracy", "77.0%"], [3, "Precision (dec.)", "13.3%"], [5, "F1 (declined)", "0.219"],
  ];
  const tw = 1.68, th = 0.56, tg = 0.09;
  tiles.forEach(([n, lbl, val], i) => {
    const x = MX + (i % 3) * (tw + tg), y = 5.66 + Math.floor(i / 3) * (th + 0.08);
    card(s, x, y, tw, th, n, 0);
    tx(s, lbl, x + 0.10, y + 0.05, tw - 0.20, 0.20, { fontSize: 10, bold: true, color: ON[n] });
    tx(s, val, x + 0.10, y + 0.25, tw - 0.20, 0.28, { fontSize: 15, bold: true, color: ON[n], fontFace: "+mj-lt" });
  });

  // Bottom-right: Benchmark grouped bar chart + dark callout
  const labels = ["Accuracy", "Balanced acc.", "Declined recall", "Declined prec."];
  s.addChart(pres.charts.BAR, [
    { name: "Approve everyone", labels, values: [94.7, 50.0, 0.0, 0.0] },
    { name: "Our LightGBM model", labels, values: [77.0, 69.5, 61.1, 13.3] },
  ], chartBase({
    x: 6.12, y: 2.74, w: 6.61, h: 3.36, barDir: "col", barGapWidthPct: 55, chartColors: ["B8C0D6", HEX.accent1],
    title: "Approve-all vs LightGBM (%) — why 94.7% misleads", showLegend: true, legendPos: "t",
    dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0"%"', valAxisMaxVal: 100, valAxisMajorUnit: 20, valAxisLabelFormatCode: '0"%"',
  }));

  card(s, 6.12, 6.20, 6.61, 0.66, C.text1, 0);
  tx(s, "697 of 1,140 declines caught (vs 0 approve-all) · 3.5× PR-AUC · Top 10% score: 19.1% declined",
    6.24, 6.20, 6.37, 0.66, { fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });

  s.addNotes(
    "At cut-off t = 0.07 (chosen on training-fold predictions as the cheapest option meeting ≥ 60% recall under assumed ₹10,804 vs ₹2,161 costs), " +
    "the 80%-trained model caught 697 of 1,140 historical declines (61.1% recall, 13.3% precision, 77.0% accuracy, 0.784 ROC-AUC, 0.184 PR-AUC) on the 21,682-row internal test. " +
    "Approve-all achieves 94.7% accuracy by catching 0 declines (precision undefined, shown as 0). Official hidden-test benchmarks were not supplied."
  );
}

/** Slide 7: System Architecture & Privacy / Audit Controls. */
function slide7ArchPrivacy() {
  pres.addSection({ title: "System & Demo" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "System & Demo" });
  header(s, "ARCHITECTURE & PRIVACY", "Decoupled Engine, PII Masking & Audit Log", "MdAccountTree", 6);

  // Top half: Interaction Layer vs Decision Layer
  const top = 1.72, gh = 2.42;
  const gA = { x: MX, w: 5.2 }, gB = { x: MX + 5.4, w: CW - 5.4 };
  card(s, gA.x, top, gA.w, gh, 4, 88);
  card(s, gB.x, top, gB.w, gh, 2, 86);
  tx(s, "INTERACTION LAYER", gA.x + 0.18, top + 0.10, gA.w - 0.36, 0.26, { fontSize: 12, bold: true, color: C.accent4, charSpacing: 2 });
  tx(s, "DECISION LAYER  ·  deterministic ML + policy", gB.x + 0.18, top + 0.10, gB.w - 0.36, 0.26, { fontSize: 12, bold: true, color: C.text1, charSpacing: 2 });
  const nodes = [
    [1, "MdPerson", "Applicant", "up to 7 Qs + price check", gA],
    [4, "MdSmartToy", "Chat UI", "Streamlit, 1 Q at a time", gA],
    [3, "MdShield", "Validate & Mask", "validates; masks pincode", gA],
    [3, "MdRule", "Policy Rules", "age/loan; may stop early", gB],
    [4, "MdPsychology", "LightGBM", "scores if policy permits", gB],
    [1, "MdTune", "Cut-off 0.07", "p < 0.07 Approve", gB],
    [6, "MdLightbulb", "Decision", "reasons; SHAP if scored", gB],
  ];
  const nw = 1.5, nh = 1.84, ny = top + 0.44;
  const pos = [];
  [[gA, nodes.slice(0, 3)], [gB, nodes.slice(3)]].forEach(([g, list]) => {
    const gap = (g.w - 0.3 - list.length * nw) / (list.length - 1);
    list.forEach((_, i) => pos.push(g.x + 0.15 + i * (nw + gap)));
  });
  nodes.forEach(([n, icon, h, b], i) => {
    const x = pos[i];
    card(s, x, ny, nw, nh, null);
    iconCircle(s, x + nw / 2 - 0.27, ny + 0.12, 0.54, n, icon);
    tx(s, h, x + 0.05, ny + 0.72, nw - 0.1, 0.38, { fontSize: 13, bold: true, align: "center", valign: "middle" });
    tx(s, b, x + 0.08, ny + 1.12, nw - 0.16, 0.66, { fontSize: 11, color: C.text2, align: "center" });
    if (i < nodes.length - 1) {
      const x1 = x + nw + 0.03, x2 = pos[i + 1] - 0.03;
      s.addShape(pres.shapes.LINE, { x: x1, y: ny + 0.39, w: x2 - x1, h: 0, line: { color: C.text1, width: 2.5, endArrowType: "triangle" }, objectName: oname("flow-arrow") });
    }
  });

  // Middle dashed strip: Decoupled Decision Boundary
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 4.24, w: CW, h: 0.48, rectRadius: 0.1, fill: { color: C.background1 }, line: { color: C.accent4, width: 1.5, dashType: "dash" }, objectName: "boundary-box" });
  iconCircle(s, MX + 0.12, 4.30, 0.36, 4, "MdAutoAwesome");
  tx(s, [{ text: "Decoupled Architecture: ", options: { bold: true } }, { text: "Rule-based dialogue collects and validates answers; policy can stop early and LightGBM scores remaining cases." }],
    MX + 0.58, 4.24, CW - 0.72, 0.48, { fontSize: 12, valign: "middle" });

  // Bottom-left: PII masking examples
  tx(s, "Rejected input redacted; pincode masked", MX, 4.84, 5.9, 0.28, { fontSize: 14, bold: true });
  const maskPairs = [
    ["PAN", "ABCDE1234F → Redacted"],
    ["Aadhaar", "2345 6789 0123 → Redacted"],
    ["Phone", "98765 43210 → Redacted"],
    ["Email", "name@mail.com → Redacted"],
  ];
  maskPairs.forEach(([lbl, txt], i) => {
    const x = MX + (i % 2) * 2.98, y = 5.18 + Math.floor(i / 2) * 0.54;
    card(s, x, y, 2.88, 0.46, 3, 88);
    tx(s, [{ text: lbl + ": ", options: { bold: true, color: C.text1 } }, { text: txt, options: { color: C.text2 } }],
      x + 0.12, y, 2.64, 0.46, { fontSize: 11, valign: "middle" });
  });
  card(s, MX, 6.26, 5.86, 0.56, 2, 0);
  iconCircle(s, MX + 0.12, 6.34, 0.40, C.text1, "MdLock", "FFFFFF");
  tx(s, [{ text: "Pincode: ", options: { bold: true } }, { text: "502110  →  5021**   (shortened in logs & UI)" }],
    MX + 0.62, 6.26, 5.12, 0.56, { fontSize: 13, bold: true, color: ON[2], valign: "middle" });

  // Bottom-right: SQLite audit log contents
  tx(s, "What the SQLite audit log stores", 6.72, 4.84, 6.01, 0.28, { fontSize: 14, bold: true });
  card(s, 6.72, 5.18, 6.01, 1.64, C.text2, 0);
  const logs = [
    [1, "MdQuestionAnswer", "Validated answers + redacted re-asks"],
    [4, "MdFunctions", "22 model features & score when scored"],
    [5, "MdLightbulb", "SHAP reasons (if scored) + policy-rule hits"],
    [3, "MdFingerprint", "Salted SHA-256 contact hashes · protected admin"],
  ];
  logs.forEach(([n, icon, t], i) => {
    const y = 5.26 + i * 0.38;
    iconCircle(s, 6.88, y + 0.03, 0.30, n, icon);
    tx(s, t, 7.30, y, 5.30, 0.36, { fontSize: 12, color: C.background1, valign: "middle" });
  });

  s.addNotes(
    "Validation and deterministic policy rules run before scoring. A policy decline stops early without a model probability or SHAP explanation. " +
    "For new audit events, rejected arbitrary text gets a redaction marker, pincodes are shortened to 4 digits (e.g., 5021**), " +
    "and contacts are stored as salted SHA-256 hashes. Masking reduces exposure but is not a blanket guarantee for every possible identifier."
  );
}

/** Slide 9: Live Demo with mandatory embedded demo.mp4 video (identical to reference Slide 17). */
function slide9Demo(poster) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "System & Demo" });
  header(s, "LIVE DEMO", "Chatbot in Action", "MdPlayCircle", 3);
  card(s, MX - 0.08, 1.77, 7.84, 4.96, C.text1, 0);
  s.addMedia({ type: "video", path: "demo.mp4", cover: poster, x: MX, y: 1.85, w: 7.68, h: 4.8, objectName: "demo-video" });
  tx(s, "Click the video to play · 54-second recorded walkthrough of three real applications", MX, 6.8, 7.68, 0.26, { fontSize: 12, color: C.text2, italic: true });
  const cases = [
    [2, "MdCheckCircle", "Case 1 · Approve", "p = 0.019 (below 0.07): approved, with reasons and next steps"],
    [3, "MdCancel", "Case 2 · Decline", "p = 0.177 (above 0.07): reasons + manual-review option"],
    [1, "MdWarning", "Case 3 · Approve + verify", "p = 0.044: approved, amber flag for no own income"],
  ];
  cases.forEach(([n, icon, h, b], i) => {
    const y = 1.85 + i * 1.66;
    card(s, 8.7, y, 4.03, 1.48, n, 86);
    iconCircle(s, 8.88, y + 0.2, 0.62, n, icon);
    tx(s, h, 9.65, y + 0.2, 2.95, 0.62, { fontSize: 16, bold: true, valign: "middle" });
    tx(s, b, 8.9, y + 0.88, 3.7, 0.56, { fontSize: 13, color: C.text2 });
  });
  s.addNotes(
    "This is a 53.6-second recorded browser walkthrough of three supplied applications. The displayed probabilities describe the deployed full-data model. " +
    "The three historical labels were approved; the model declines the second demonstration case. These examples demonstrate functionality and do not estimate accuracy or default risk."
  );
}

/** Slide 10: Conclusion scorecard + Future Scope + Thank You / Q&A banner. */
function slide10ConclusionFuture() {
  pres.addSection({ title: "Wrap-up" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Wrap-up" });
  header(s, "CONCLUSION & NEXT STEPS", "Targets Met & Future Scope", "MdDoneAll", 2);

  // Left: Targets and Evidence
  tx(s, "Targets and Evidence", MX, 1.74, 6.85, 0.28, { fontSize: 15, bold: true });
  const rows = [
    [1, "MdTimer", "Questions & time (X)", "≤ 2 min", "≈ 102 s est. · pending", false],
    [6, "MdShowChart", "ROC-AUC", "≥ 0.76", "0.784", true],
    [4, "MdPieChart", "PR-AUC", "≥ 0.15", "0.184", true],
    [3, "MdGpsFixed", "Past declines caught", "≥ 60%", "61.1%", true],
    [6, "MdBolt", "Decision speed (Y)", "≤ 2 s", "36 / 36 runs ≤ 2 s", true],
    [2, "MdLock", "Logging & privacy", "Protect PII", "Redaction in place", true],
  ];
  rows.forEach(([n, icon, obj, tgt, ach, met], i) => {
    const y = 2.10 + i * 0.66;
    card(s, MX, y, 6.85, 0.56, n, 90);
    iconCircle(s, MX + 0.12, y + 0.08, 0.40, n, icon);
    tx(s, obj, MX + 0.64, y, 2.40, 0.56, { fontSize: 13, bold: true, valign: "middle" });
    tx(s, tgt, MX + 3.10, y, 1.25, 0.56, { fontSize: 13, color: C.text2, valign: "middle" });
    tx(s, ach, MX + 4.38, y, 1.92, 0.56, { fontSize: 13, bold: true, valign: "middle" });
    iconCircle(s, MX + 6.36, y + 0.10, 0.36, met ? 2 : 5, met ? "MdCheck" : "MdSchedule");
  });

  // Right: Future Scope (5 roadmap items)
  tx(s, "What Comes Next", 7.72, 1.74, 5.01, 0.28, { fontSize: 15, bold: true });
  const future = [
    [1, "MdGroups", "01", "User timing pilot", "Time 5 first-time users (incl. mobile) for X = 2 min"],
    [4, "MdRule", "02", "Three-band decisions", "Review 0.07–0.1031: auto-decline precision 17%"],
    [6, "MdAssignment", "03", "Official test scoring", "Score hidden test set with src/predict.py"],
    [2, "MdMonitorHeart", "04", "Monitor & retrain", "Track LTV/pincode drift; retrain on new decisions"],
    [3, "MdTranslate", "05", "Multilingual chat", "Regional language support; policy & model decide"],
  ];
  future.forEach(([n, icon, num, h, b], i) => {
    const y = 2.10 + i * 0.80;
    card(s, 7.72, y, 5.01, 0.70, n, 87);
    iconCircle(s, 7.86, y + 0.12, 0.46, n, icon);
    tx(s, [{ text: num + "  ", options: { color: ACC[n], bold: true } }, { text: h, options: { bold: true } }],
      8.44, y + 0.06, 4.18, 0.28, { fontSize: 13 });
    tx(s, b, 8.44, y + 0.36, 4.18, 0.30, { fontSize: 11, color: C.text2 });
  });

  // Bottom dark banner: Conclusion summary
  card(s, MX, 6.20, CW, 0.64, C.text1, 0);
  tx(s, "5 model questions + policy rules + LightGBM support in-principle decisions",
    MX + 0.2, 6.20, CW - 0.4, 0.64, { fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });

  s.addNotes(
    "The internal test met the project-selected ROC-AUC, average-precision and historical-decline recall targets for the 80%-trained model. " +
    "The 2-minute human completion target remains an unverified estimate (n = 0), and official hidden-test scoring is pending. " +
    "Next steps include a 5-user timing pilot, the illustrative three-band option (review band 0.07–0.1031 with 17% decline precision, not yet in the website), " +
    "hidden-test scoring, drift monitoring, and multilingual wording strictly in the interaction layer."
  );
}

/** Slide 11: Thank You & Questions and Answers only (identical to reference Slide 20). */
function slide11Thanks() {
  const s = pres.addSlide({ masterName: "END_DARK", sectionTitle: "Wrap-up" });
  // End slide: only the two lines the presenter needs, nothing else.
  s.addText("Thank You", { placeholder: "title" });
  tx(s, "Questions & Answers", MX, 4.2, CW, 0.9, { fontSize: 36, bold: true, color: C.accent1, align: "center", valign: "middle", fontFace: "+mj-lt" });
}

// ---------------------------------------------------------------- build
(async () => {
  const needed = new Set();
  for (const name of ICON_NAMES) {
    for (const hex of [HEX.dk1, "FFFFFF", HEX.accent2, HEX.accent1, HEX.accent3, HEX.accent4, HEX.accent6, HEX.dk2]) needed.add(`${name}|${hex}`);
  }
  await Promise.all([...needed].map((k) => { const [n, h] = k.split("|"); return renderIcon(n, h); }));
  const poster = "data:image/png;base64," + fs.readFileSync("poster.png").toString("base64");

  slide1Title();
  slide2Agenda();
  slide2IntroObjectives();
  slide3DataCleaning();
  slide4EDAFeatures();
  slide5MethodModel();
  slide6ResultsBenchmark();
  slide7ArchPrivacy();
  slide9Demo(poster);
  slide10ConclusionFuture();
  slide11Thanks();

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
