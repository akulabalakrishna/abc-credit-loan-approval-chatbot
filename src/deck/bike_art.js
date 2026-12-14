/**
 * Generates the flat-style two-wheeler illustrations used on the title slide
 * and on the Thank-You slide. Output: hero_bike.png (square scene) and
 * bike_small.png (motorcycle only, transparent background).
 */
const sharp = require("sharp");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const { MdCurrencyRupee, MdCheck } = require("react-icons/md");
const { GiScooter } = require("react-icons/gi");

const INK = "#1B1F3B", INDIGO = "#2B2D6E", ORANGE = "#FF7A1A", YELLOW = "#FFC21A",
  TEAL = "#13B39B", PINK = "#E8336D", VIOLET = "#6C4CF1", SKY = "#1E9BF0", STEEL = "#C9D1E3";

/** Render a react-icon as a nested <svg> placed at (x, y) with the given size and colour. */
function icon(Comp, color, x, y, size) {
  let s = renderToStaticMarkup(React.createElement(Comp, { color }));
  s = s.replace(/currentColor/g, color)
    .replace(/ height="1em"/, "").replace(/ width="1em"/, "").replace(/ style="[^"]*"/, "");
  return s.replace("<svg ", `<svg x="${x}" y="${y}" width="${size}" height="${size}" `);
}

/** Alloy wheel centred at (cx, cy). */
function wheel(cx, cy, disc) {
  let spokes = "";
  for (let i = 0; i < 5; i++) {
    const a = (i * 72 * Math.PI) / 180;
    const x2 = cx + Math.cos(a) * 58, y2 = cy + Math.sin(a) * 58;
    spokes += `<line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${STEEL}" stroke-width="11" stroke-linecap="round"/>`;
  }
  return `
    <circle cx="${cx}" cy="${cy}" r="96" fill="${INK}"/>
    <circle cx="${cx}" cy="${cy}" r="70" fill="#3A3F63"/>
    <circle cx="${cx}" cy="${cy}" r="64" fill="${INDIGO}"/>
    ${disc ? `<circle cx="${cx}" cy="${cy}" r="40" fill="none" stroke="#8E98B5" stroke-width="7"/>` : ""}
    ${spokes}
    <circle cx="${cx}" cy="${cy}" r="19" fill="${ORANGE}"/>
    <circle cx="${cx}" cy="${cy}" r="7" fill="#FFFFFF"/>`;
}

/** Commuter motorcycle, drawn in an 800 x 500 box. */
function motorcycle() {
  return `
  <g>
    <!-- chain + swing-arm -->
    <line x1="190" y1="380" x2="345" y2="345" stroke="#3A3F63" stroke-width="20" stroke-linecap="round"/>
    <line x1="190" y1="372" x2="340" y2="332" stroke="${INK}" stroke-width="5" stroke-linecap="round"/>
    <!-- rear mudguard -->
    <path d="M 92 352 A 104 104 0 0 1 262 300" fill="none" stroke="${INDIGO}" stroke-width="16" stroke-linecap="round"/>
    ${wheel(190, 380, false)}
    <!-- exhaust -->
    <path d="M 360 352 L 250 352" stroke="#8E98B5" stroke-width="14" stroke-linecap="round"/>
    <rect x="104" y="318" width="160" height="34" rx="17" fill="#B8C0D6"/>
    <rect x="96" y="322" width="26" height="26" rx="8" fill="#5B6283"/>
    <!-- engine -->
    <rect x="300" y="268" width="140" height="96" rx="22" fill="#4A4F75"/>
    <line x1="318" y1="290" x2="422" y2="290" stroke="#6B719A" stroke-width="7" stroke-linecap="round"/>
    <line x1="318" y1="310" x2="422" y2="310" stroke="#6B719A" stroke-width="7" stroke-linecap="round"/>
    <line x1="318" y1="330" x2="422" y2="330" stroke="#6B719A" stroke-width="7" stroke-linecap="round"/>
    <circle cx="345" cy="345" r="16" fill="${INK}"/>
    <!-- frame down-tube -->
    <line x1="455" y1="215" x2="430" y2="330" stroke="${INK}" stroke-width="16" stroke-linecap="round"/>
    <!-- tail + side panel -->
    <path d="M 98 214 L 236 236 L 372 246 L 352 300 L 230 296 Q 160 286 120 250 Z" fill="url(#bodyGrad)"/>
    <path d="M 140 246 L 330 262 L 322 280 L 168 270 Z" fill="${YELLOW}"/>
    <rect x="86" y="206" width="34" height="20" rx="8" fill="${PINK}"/>
    <!-- seat -->
    <path d="M 196 226 C 240 206 330 200 380 212 L 376 238 L 204 246 Z" fill="${INK}"/>
    <!-- fuel tank -->
    <path d="M 360 214 C 392 156 508 150 548 196 L 528 262 L 372 258 Z" fill="url(#bodyGrad)"/>
    <path d="M 400 196 C 430 172 492 170 520 192" fill="none" stroke="#FFFFFF" stroke-opacity="0.55" stroke-width="9" stroke-linecap="round"/>
    <!-- front fork -->
    <line x1="610" y1="380" x2="548" y2="168" stroke="#B8C0D6" stroke-width="18" stroke-linecap="round"/>
    <!-- front mudguard -->
    <path d="M 528 338 A 92 92 0 0 1 690 336" fill="none" stroke="${INDIGO}" stroke-width="15" stroke-linecap="round"/>
    ${wheel(610, 380, true)}
    <!-- headlight cowl + lamp -->
    <path d="M 548 150 L 612 168 Q 628 200 604 236 L 560 228 Z" fill="url(#bodyGrad)"/>
    <ellipse cx="604" cy="196" rx="16" ry="26" fill="${YELLOW}"/>
    <ellipse cx="608" cy="196" rx="7" ry="13" fill="#FFF4C2"/>
    <!-- handlebar + mirror -->
    <line x1="500" y1="146" x2="574" y2="134" stroke="${INK}" stroke-width="13" stroke-linecap="round"/>
    <line x1="540" y1="140" x2="530" y2="96" stroke="${INK}" stroke-width="7" stroke-linecap="round"/>
    <ellipse cx="528" cy="86" rx="16" ry="12" fill="${INK}"/>
    <!-- footpeg -->
    <line x1="310" y1="380" x2="350" y2="380" stroke="${INK}" stroke-width="10" stroke-linecap="round"/>
  </g>`;
}

const DEFS = `
  <defs>
    <linearGradient id="sun" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="${YELLOW}"/>
      <stop offset="0.55" stop-color="${ORANGE}"/>
      <stop offset="1" stop-color="${PINK}"/>
    </linearGradient>
    <linearGradient id="bodyGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="${SKY}"/>
      <stop offset="1" stop-color="${VIOLET}"/>
    </linearGradient>
    <clipPath id="disc"><circle cx="500" cy="500" r="430"/></clipPath>
  </defs>`;

/** Full hero scene: sunset disc, road, speed lines, motorcycle and floating badges. */
function heroScene() {
  let speed = "";
  [[40, 470, 150], [10, 540, 120], [60, 610, 95]].forEach(([x, y, w]) => {
    speed += `<line x1="${x + 40}" y1="${y}" x2="${x + 40 + w}" y2="${y}" stroke="#FFFFFF" stroke-opacity="0.85" stroke-width="12" stroke-linecap="round"/>`;
  });
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="1000" viewBox="0 0 1000 1000">
  ${DEFS}
  <circle cx="500" cy="500" r="430" fill="url(#sun)"/>
  <g clip-path="url(#disc)">
    
    <rect x="0" y="742" width="1000" height="300" fill="${INDIGO}"/>
    <rect x="0" y="742" width="1000" height="14" fill="${INK}" fill-opacity="0.5"/>
    <rect x="90" y="842" width="120" height="14" rx="7" fill="#FFFFFF" fill-opacity="0.8"/>
    <rect x="300" y="842" width="120" height="14" rx="7" fill="#FFFFFF" fill-opacity="0.8"/>
    <rect x="510" y="842" width="120" height="14" rx="7" fill="#FFFFFF" fill-opacity="0.8"/>
    <rect x="720" y="842" width="120" height="14" rx="7" fill="#FFFFFF" fill-opacity="0.8"/>
  </g>
  ${speed}
  <ellipse cx="520" cy="762" rx="300" ry="20" fill="${INK}" fill-opacity="0.35"/>
  <g transform="translate(140 314) scale(0.92)">${motorcycle()}</g>
  <!-- chat bubble with approval tick -->
  <g>
    <rect x="610" y="96" width="250" height="150" rx="40" fill="#FFFFFF"/>
    <path d="M 660 236 L 640 290 L 712 240 Z" fill="#FFFFFF"/>
    <circle cx="680" cy="171" r="44" fill="${TEAL}"/>
    ${icon(MdCheck, "#FFFFFF", 648, 139, 64)}
    <rect x="740" y="146" width="90" height="16" rx="8" fill="${INK}" fill-opacity="0.85"/>
    <rect x="740" y="180" width="62" height="16" rx="8" fill="${INK}" fill-opacity="0.35"/>
  </g>
  <!-- rupee coin -->
  <g>
    <circle cx="200" cy="250" r="78" fill="${YELLOW}" stroke="#FFFFFF" stroke-width="12"/>
    ${icon(MdCurrencyRupee, INK, 150, 200, 100)}
  </g>
  <!-- small scooter badge -->
  <g>
    <circle cx="842" cy="452" r="66" fill="#FFFFFF"/>
    ${icon(GiScooter, VIOLET, 793, 403, 98)}
  </g>
</svg>`;
}

/** Motorcycle alone on a transparent canvas. */
function bikeOnly() {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="800" height="500" viewBox="0 0 800 500">${DEFS}${motorcycle()}</svg>`;
}

/** Closing scene: sunset disc, road and motorcycle only (no badges), readable on a dark slide. */
function endScene() {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="1000" viewBox="0 0 1000 1000">
  ${DEFS}
  <circle cx="500" cy="500" r="430" fill="url(#sun)"/>
  <g clip-path="url(#disc)">
    <rect x="0" y="742" width="1000" height="300" fill="${INDIGO}"/>
    <rect x="0" y="742" width="1000" height="14" fill="${INK}" fill-opacity="0.5"/>
    <rect x="160" y="842" width="120" height="14" rx="7" fill="#FFFFFF" fill-opacity="0.8"/>
    <rect x="440" y="842" width="120" height="14" rx="7" fill="#FFFFFF" fill-opacity="0.8"/>
    <rect x="720" y="842" width="120" height="14" rx="7" fill="#FFFFFF" fill-opacity="0.8"/>
  </g>
  <line x1="110" y1="500" x2="250" y2="500" stroke="#FFFFFF" stroke-opacity="0.85" stroke-width="12" stroke-linecap="round"/>
  <line x1="80" y1="570" x2="200" y2="570" stroke="#FFFFFF" stroke-opacity="0.85" stroke-width="12" stroke-linecap="round"/>
  <ellipse cx="510" cy="762" rx="300" ry="20" fill="${INK}" fill-opacity="0.35"/>
  <g transform="translate(130 314) scale(0.92)">${motorcycle()}</g>
</svg>`;
}

(async () => {
  await sharp(Buffer.from(heroScene()), { density: 220 }).resize(1600, 1600).png().toFile("hero_bike.png");
  await sharp(Buffer.from(bikeOnly()), { density: 220 }).resize(1200, 750).png().toFile("bike_small.png");
  await sharp(Buffer.from(endScene()), { density: 220 }).resize(1200, 1200).png().toFile("bike_end.png");
  console.log("illustrations written");
})();
