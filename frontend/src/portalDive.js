const LETTERS = "PhoSca";
const LETTER_WIDTHS = [1.05, 1.02, 0.96, 0.96, 0.88, 0.94];
export const PORTAL_DURATION_MS = 4800 / 1.4;
export const PORTAL_FONT = '"Libre Baskerville"';

const clamp = value => Math.max(0, Math.min(value, 1));
const lerp = (a, b, t) => a + (b - a) * t;
const progressBetween = (start, end, t) => clamp((t - start) / (end - start));
const smootherstep = t => t ** 3 * (t * (6 * t - 15) + 10);
const phase = (start, end, t) => smootherstep(progressBetween(start, end, t));

function drawLetter(ctx, letter, x, y, width, height, fontSize, font, morph, enter, collapse, isO) {
  const fade = isO ? phase(0.65, 0.98, collapse) : phase(0.30, 0.78, collapse);
  const alpha = enter * (1 - fade);
  if (alpha <= 0.001) return;

  const block = 1 - smootherstep(clamp(morph * 1.12));
  const glyph = phase(0.08, 1, morph);
  ctx.save();
  ctx.translate(x, y + lerp(height * 0.26, 0, enter));
  ctx.scale(lerp(1, isO ? 1.22 : 0.38, collapse), lerp(0.28, 1, enter));

  if (glyph > 0.001) {
    ctx.save();
    ctx.scale(lerp(0.92, 1, glyph), lerp(1.06, 1, glyph));
    ctx.globalAlpha = alpha * glyph;
    ctx.font = `700 ${fontSize}px ${font}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(letter, 0, fontSize * 0.04);
    ctx.restore();
  }

  if (block > 0.001) {
    const w = width * lerp(0.58, 1, block);
    const h = height * lerp(0.72, 1, block);
    ctx.globalAlpha = alpha * block ** 0.9;
    ctx.beginPath();
    ctx.roundRect(-w / 2, -h / 2, w, h, Math.min(w, h) * 0.36 * (1 - block));
    ctx.fill();
  }
  ctx.restore();
}

function drawAperture(ctx, x, y, size, morph, dive, opacity) {
  const bladeOpen = lerp(0.02, 0.85, morph) + dive * 1.75;
  const rotation = lerp(-Math.PI / 6, 0, morph) + dive * Math.PI / 2.2;
  const bladeOffset = lerp(-11.5, 0, clamp(bladeOpen)) + Math.max(0, bladeOpen - 1) * 18;

  ctx.save();
  ctx.translate(x, y);
  ctx.globalAlpha = opacity * morph;
  ctx.beginPath();
  ctx.roundRect(-size / 2, -size / 2, size, size, size * lerp(0.48, 0.26, morph));
  ctx.fill();

  ctx.scale(size / 100, size / 100);
  ctx.rotate(rotation);
  ctx.beginPath();
  ctx.arc(0, 0, 30.8, 0, Math.PI * 2);
  ctx.clip();
  ctx.fillStyle = "#f7f6f1";

  for (let i = 0; i < 6; i++) {
    ctx.save();
    ctx.rotate(i * Math.PI / 3);
    ctx.translate(0, -bladeOffset);
    ctx.beginPath();
    ctx.moveTo(-2.95, -11.5);
    ctx.lineTo(36, -11.5);
    ctx.lineTo(36, -42);
    ctx.lineTo(13.51, -42);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }
  ctx.restore();
}

export function drawPortalDive(ctx, width, height, t, font) {
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#1c3a29";

  const fontSize = Math.min(width * 0.148, height * 0.28);
  const gap = fontSize * 0.055 * 1.05;
  const slots = LETTER_WIDTHS.map(weight => weight * fontSize * 0.64);
  const total = slots.reduce((sum, slot) => sum + slot, 0) + gap * (slots.length - 1);
  let left = (width - total) / 2;
  const oCenter = left + slots[0] + slots[1] + 2 * gap + slots[2] / 2;
  const y = height / 2;
  const collapse = phase(0.54, 0.74, t);
  const anchor = lerp(oCenter, width / 2, collapse);

  if (collapse < 0.99) {
    slots.forEach((slot, index) => {
      const stagger = index * 0.015;
      const enter = phase(stagger, 0.16 + stagger, t);
      const morph = phase(0.18 + stagger, 0.37 + stagger, t);
      const x = lerp(left + slot / 2, anchor, collapse);
      drawLetter(ctx, LETTERS[index], x, y, slot * lerp(1.14, 1, morph), fontSize * 0.94,
        fontSize, font, morph, enter, collapse, index === 2);
      left += slot + gap;
    });
  }

  if (collapse > 0.50) {
    const travel = progressBetween(0.73, 0.99, t);
    const dive = travel < 0.5 ? 8 * travel ** 4 : 1 - (-2 * travel + 2) ** 4 / 2;
    const size = fontSize * 1.15 * lerp(1, 7.2, dive ** 1.45);
    drawAperture(ctx, anchor, y, size, phase(0.50, 0.98, collapse), dive, 1 - phase(0.90, 1, t));
  }
}
