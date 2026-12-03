// All distances are in source pixels. The same plan and original neighbours are
// used on either side of a strip boundary, including when a brush crosses it.
export const MAX_PIXELS = 24_000_000;
export const MAX_SIDE = 12_000;
export const MAX_BYTES = 40 * 1024 * 1024;
const REPAIR_REACH = 32;
const CONNECT_STEPS = 6;
const directions = [[1, 0], [0, 1], [1, 1], [1, -1]];
const luma = (r, g, b) => (54 * r + 183 * g + 19 * b + 128) >> 8;

export function checkDimensions(width, height) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 ||
      width * height > MAX_PIXELS || Math.max(width, height) > MAX_SIDE) {
    throw new Error("Choose a photo up to 24 megapixels and 12,000 pixels on its longest side.");
  }
}

function quantile(histogram, fraction) {
  const target = Math.max(1, Math.ceil(histogram.reduce((a, b) => a + b, 0) * fraction));
  let count = 0;
  for (let value = 0; value < histogram.length; value++) {
    count += histogram[value];
    if (count >= target) return value;
  }
  return 0;
}

function measure(data, width, top, rows, step, tones, residuals) {
  const stride = width * 4;
  for (let y = (step - top % step) % step; y < rows; y += step) {
    for (let x = 0; x < width; x += step) {
      const i = y * stride + x * 4;
      if (data[i + 3] !== 255) continue;
      tones[luma(data[i], data[i + 1], data[i + 2])]++;
      const diagonal = i + stride + 4;
      if (x + 1 === width || diagonal + 3 >= data.length ||
          data[i + 7] !== 255 || data[i + stride + 3] !== 255 || data[diagonal + 3] !== 255) continue;
      // A diagonal high-pass cancels smooth ramps. Exclude strong scene edges
      // and measure at native resolution so a reduced preview cannot hide grain.
      if (Math.abs(data[i + 1] - data[diagonal + 1]) > 40) continue;
      let residual = 0;
      for (let c = 0; c < 3; c++) {
        residual += Math.abs(data[i + c] - data[i + 4 + c] - data[i + stride + c] + data[diagonal + c]);
      }
      residuals[Math.min(255, Math.round(residual / 6))]++;
    }
  }
}

export function sampleNeutral(pixels) {
  const channels = [[], [], []];
  for (let i = 0; i < pixels.length; i += 4) {
    if (pixels[i + 3] !== 255) continue;
    for (let c = 0; c < 3; c++) channels[c].push(pixels[i + c]);
  }
  const rgb = channels.map(values => values.sort((a, b) => a - b)[Math.floor(values.length / 2)]);
  if (!channels[0].length || Math.min(...rgb) < 18 || Math.max(...rgb) > 244 || Math.max(...rgb) - Math.min(...rgb) > 85) {
    throw new Error("Pick pale paper or a gray object with some visible detail.");
  }
  return rgb;
}

function neutralCurves(reference) {
  if (!reference) return null;
  const target = luma(...reference);
  return reference.map(mid => Uint8ClampedArray.from({ length: 256 }, (_, v) => {
    const weight = v <= mid ? v / mid : (255 - v) / (255 - mid);
    return v + (target - mid) * weight;
  }));
}

function planRestoration(tones, residuals, strength, neutral) {
  const low = quantile(tones, .02), high = quantile(tones, .98);
  const span = high - low;
  // Let well-exposed and nearly uniform prints pass through. Fixed endpoints
  // and gentle shoulders retain highlights and shadows outside the percentiles.
  const bulk = quantile(tones, .75) - quantile(tones, .25);
  // A large expanse of one midtone (for example grey paper behind lettering)
  // is weak evidence for stretching the rest of the photograph.
  const toneConfidence = Math.max(0, (bulk / Math.max(1, span) - .25) / .12);
  const fade = Math.min(1, toneConfidence, Math.max(0, (220 - span) / 55), Math.max(0, (span - 10) / 40)) * strength;
  const lower = low - Math.min(46, Math.max(0, low - 9)) * fade;
  const upper = high + Math.min(46, Math.max(0, 246 - high)) * fade;
  const shift = new Int16Array(256);
  for (let value = 0; value < 256; value++) {
    let mapped = value;
    if (fade && value < low) mapped = value * lower / low;
    else if (fade && value <= high) mapped = lower + (value - low) * (upper - lower) / span;
    else if (fade) mapped = upper + (value - high) * (255 - upper) / (255 - high);
    shift[value] = Math.round(mapped - value);
  }
  const noise = Math.min(36, quantile(residuals, .5) * 1.48);
  const smooth = Math.min(1, Math.max(0, (noise - 1.5) / 4)) * strength;
  const range = new Float32Array(256);
  const sigma = 3 + 1.9 * noise;
  for (let d = 0; d < range.length; d++) range[d] = Math.exp(-d * d / (2 * sigma * sigma));
  return { shift, range, smooth, noise, color: neutralCurves(neutral) };
}

function detectDamage(pixels, w, h, top, mask, noise, printRadius, scratch) {
  const { light, candidates } = scratch;
  const overlap = Math.max(0, Math.min(h, scratch.bottom-top)) * w;
  if (overlap) light.copyWithin(0, (top-scratch.top)*w, (top-scratch.top)*w + overlap);
  for (let p = overlap; p < w*h; p++) light[p] = luma(pixels[4*p], pixels[4*p+1], pixels[4*p+2]);
  scratch.top = top;
  scratch.bottom = top + h;
  const strong = Math.max(23, noise * 3.7), weak = Math.max(10, noise * 1.6);
  const pending = [];
  const across = [1, w, w + 1, w - 1], along = [w, 1, w - 1, w + 1];
  for (let y = 4; y < h - 4; y++) {
    for (let x = 4; x < w - 4; x++) {
      const p = y * w + x, center = light[p];
      if (pixels[4*p+3] !== 255) continue;
      let dust = 0, flankLow = 255, flankHigh = 0, strongestLine = 0;
      for (let d = 0; d < across.length; d++) {
        const a = across[d] * 2, b = along[d] * 2;
        const left = light[p - a], right = light[p + a];
        const delta = center - (left + right) * .5;
        if (Math.abs(delta) < weak || Math.abs(left - right) > Math.min(26, 6 + Math.abs(delta) * .45) ||
            pixels[(p-a)*4+3] !== 255 || pixels[(p+a)*4+3] !== 255) continue;
        const sign = Math.sign(delta);
        if (Math.abs(delta) >= strong) {
          dust += sign;
          flankLow = Math.min(flankLow, left, right); flankHigh = Math.max(flankHigh, left, right);
        }
        const before = light[p-b] - (light[p-b-a] + light[p-b+a]) * .5;
        const after = light[p+b] - (light[p+b-a] + light[p+b+a]) * .5;
        if (before * sign > weak * .65 && after * sign > weak * .65) {
          const previous = Math.abs(light[p-b]-center), next = Math.abs(light[p+b]-center);
          let evidence = 0;
          if (Math.max(previous, next) < Math.max(10, noise * 2.3, Math.abs(delta) * .2)) evidence = delta;
          else if (Math.min(previous, next) <= Math.max(1, noise * .5)) evidence = sign * Math.min(strong-1, Math.abs(delta));
          if (Math.abs(evidence) > Math.abs(strongestLine)) strongestLine = evidence;
        }
      }
      const isolatedSpot = Math.abs(dust) === 4 && flankHigh-flankLow <= Math.max(16, 8+noise*2);
      if (isolatedSpot || strongestLine) {
        candidates[p] = Math.sign(strongestLine || dust);
        if (isolatedSpot || Math.abs(strongestLine) >= strong) mask[p] = candidates[p] > 0 ? 1 : 2;
        else pending.push(p);
      }
    }
  }
  // Follow faint sections of a scratch only when they connect to a stronger
  // ridge of the same polarity. A bounded expansion makes strips reproducible.
  const adjacent = [-w-1, -w, -w+1, -1, 1, w-1, w, w+1];
  for (let pass = 0; pass < CONNECT_STEPS; pass++) {
    const additions = [];
    for (const p of pending) {
      if (mask[p]) continue;
      const polarity = candidates[p] > 0 ? 1 : 2;
      if (adjacent.some(offset => mask[p + offset] === polarity)) additions.push(p);
    }
    if (!additions.length) break;
    for (const p of additions) mask[p] = candidates[p] > 0 ? 1 : 2;
  }
  // The same physical crease covers more pixels on a high-resolution scan.
  // Require a long ridge with matching flanks before filling at a wider scale.
  for (const radius of [3, 5, 8]) {
    if (radius > printRadius) break;
    const margin = radius * 3;
    for (let y = margin; y < h - margin; y++) {
      for (let x = margin; x < w - margin; x++) {
        const p = y*w+x;
        if (pixels[p*4+3] !== 255) continue;
        const center = light[p];
        for (let d = 0; d < across.length; d++) {
          const a = radius*across[d], b = 2*radius*along[d];
          const left = light[p-a], right = light[p+a], delta = center - (left+right)/2;
          if (Math.abs(delta) < Math.max(32, noise*4.5) || Math.abs(left-right) > Math.min(20, Math.abs(delta)*.3)) continue;
          const polarity = Math.sign(delta);
          const before = light[p-b] - (light[p-b-a]+light[p-b+a])/2;
          const after = light[p+b] - (light[p+b-a]+light[p+b+a])/2;
          if (Math.min(before*polarity, after*polarity) > strong &&
              Math.max(Math.abs(center-light[p-b]), Math.abs(center-light[p+b])) < Math.max(12, noise*2) &&
              pixels[(p-a)*4+3] === 255 && pixels[(p+a)*4+3] === 255) {
            mask[p] = polarity > 0 ? 1 : 2;
            for (const side of [-1, 1]) {
              for (let k = 1; k < radius; k++) {
                const n = p + side*k*across[d];
                if (pixels[n*4+3] !== 255 || polarity*(light[n] - (left+right)/2) < .6*Math.abs(delta)) break;
                mask[n] = mask[p];
              }
            }
            break;
          }
        }
      }
    }
  }
}

function markStrokes(mask, width, height, top, strokes) {
  for (const { points, size } of strokes) {
    const radius = size / 2;
    for (let j = 0; j < points.length; j++) {
      const [x0, y0] = points[Math.max(0, j - 1)], [x1, y1] = points[j];
      if (Math.max(y0, y1) + radius < top || Math.min(y0, y1) - radius >= top + height) continue;
      const steps = Math.max(1, Math.ceil(Math.hypot(x1-x0, y1-y0) / Math.max(1, radius / 2)));
      for (let s = j ? 1 : 0; s <= steps; s++) {
        const cx = x0 + (x1-x0) * s / steps, cy = y0 + (y1-y0) * s / steps - top;
        for (let y = Math.max(0, Math.ceil(cy-radius)); y <= Math.min(height-1, cy+radius); y++) {
          const half = Math.sqrt(Math.max(0, radius*radius - (y-cy)*(y-cy)));
          const left = Math.max(0, Math.ceil(cx-half)), right = Math.min(width-1, Math.floor(cx+half));
          if (right >= left) mask.fill(3, y*width+left, y*width+right+1);
        }
      }
    }
  }
}

function distanceToSource(pixels, mask, width, height, x, y, dx, dy) {
  for (let distance = 1; distance <= REPAIR_REACH; distance++) {
    x += dx; y += dy;
    if (x < 0 || x >= width || y < 0 || y >= height) break;
    const p = y * width + x;
    if (pixels[p * 4 + 3] !== 255) break;
    if (!mask[p]) return distance;
  }
  return 0;
}

function mend(pixels, output, mask, width, height, x, y) {
  const p = y * width + x;
  let best = Infinity, first = 0, last = 0, mix = 0;
  for (const [dx, dy] of directions) {
    const stride = dy * width + dx;
    const a = distanceToSource(pixels, mask, width, height, x, y, -dx, -dy);
    const b = distanceToSource(pixels, mask, width, height, x, y, dx, dy);
    if (!a || !b) continue;
    const l = p-a*stride, r = p+b*stride;
    let cost = (a+b) * (dx && dy ? 2.8 : 2);
    for (let c = 0; c < 3; c++) cost += Math.abs(pixels[l*4+c] - pixels[r*4+c]);
    if (mask[p] !== 3) {
      const polarity = mask[p] === 1 ? 1 : -1;
      const contrast = polarity * (pixels[p*4+1] - (pixels[l*4+1] + pixels[r*4+1]) * .5);
      cost += 4 * Math.max(0, 16-contrast);
    }
    if (cost < best) { best = cost; first = l*4; last = r*4; mix = a/(a+b); }
  }
  if (best === Infinity) return false;
  for (let c = 0; c < 3; c++) output[p*4+c] = pixels[first+c] + (pixels[last+c]-pixels[first+c]) * mix;
  return true;
}

// A bounded inverse-blur step on supported edges. Stop at the neighbours'
// intensity limits, so a flat region beside a sharp edge cannot grow a halo.
function softDetail(pixels, i, width, noise) {
  const center = luma(pixels[i], pixels[i+1], pixels[i+2]);
  let low = center, high = center, sum = 0;
  for (const offset of [-8, 8, -8*width, 8*width]) {
    const n = i + offset;
    if (pixels[n+3] !== 255) return 0;
    const value = luma(pixels[n], pixels[n+1], pixels[n+2]);
    sum += value; low = Math.min(low, value); high = Math.max(high, value);
  }
  if (high - low < 10 + noise * 2) return 0;
  const detail = center - sum / 4;
  const gated = Math.sign(detail) * Math.max(0, Math.abs(detail) - noise) * .85;
  return Math.max(-12, low-center, Math.min(12, high-center, gated));
}

function renderStrip(pixels, w, top, start, rows, plan, automatic, strokes, detail, printRadius, scratch) {
  const h = pixels.length / (4*w);
  let clean = pixels, repaired = 0;
  if (automatic || strokes.length) {
    const mask = scratch.mask.subarray(0, w*h);
    mask.fill(0);
    if (automatic) detectDamage(pixels, w, h, top, mask, plan.noise, printRadius, scratch);
    markStrokes(mask, w, h, top, strokes);
    clean = scratch.clean.subarray(0, pixels.length);
    clean.set(pixels);
    for (let y = Math.max(0, start-2); y < Math.min(h, start+rows+2); y++) {
      for (let x = 0; x < w; x++) {
        const p = y*w+x;
        if (mask[p] && pixels[4*p+3] === 255 && mend(pixels, clean, mask, w, h, x, y) &&
            y >= start && y < start+rows) repaired++;
      }
    }
  }
  const output = clean.slice(start*w*4, (start+rows)*w*4);
  const offsets = [-w-1, -w, -w+1, -1, 1, w-1, w, w+1];
  let changed = 0;
  for (let y = start; y < start+rows; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y*w+x)*4, out = i-start*w*4;
      if (clean[i+3] !== 255) continue;
      let r = clean[i], g = clean[i+1], b = clean[i+2];
      if (plan.smooth && x > 0 && x+1 < w && y > 0 && y+1 < h) {
        let dr = 0, dg = 0, db = 0, total = 1;
        for (const offset of offsets) {
          const n = i + offset*4;
          if (clean[n+3] !== 255) continue;
          const red = clean[n]-r, green = clean[n+1]-g, blue = clean[n+2]-b;
          const distance = Math.max(Math.abs(red), Math.abs(green), Math.abs(blue));
          const weight = plan.range[distance];
          dr += red*weight; dg += green*weight; db += blue*weight; total += weight;
        }
        r += plan.smooth*dr/total; g += plan.smooth*dg/total; b += plan.smooth*db/total;
      }
      const fine = detail && x >= 2 && x+2 < w && y >= 2 && y+2 < h ? softDetail(clean, i, w, plan.noise) : 0;
      if (plan.color) {
        r = plan.color[0][Math.round(r)]; g = plan.color[1][Math.round(g)]; b = plan.color[2][Math.round(b)];
      }
      const shift = Math.max(-Math.min(r,g,b), Math.min(255-Math.max(r,g,b), plan.shift[luma(r,g,b)] + fine));
      output[out] = r+shift; output[out+1] = g+shift; output[out+2] = b+shift;
      if (output[out] !== pixels[i] || output[out+1] !== pixels[i+1] || output[out+2] !== pixels[i+2]) changed++;
    }
  }
  return { output, repaired, changed };
}

export function restorePhoto({ width, height, strength, automatic, strokes = [], detail = false, neutral = null, read, write, progress = () => {},
  stripRows = Math.max(64, Math.min(256, Math.floor(320_000 / width))) }) {
  checkDimensions(width, height);
  const tones = new Uint32Array(256), residuals = new Uint32Array(256);
  const step = Math.max(1, Math.ceil(Math.sqrt(width*height / 95_000)));
  for (let y = 0; y < height; y += stripRows) {
    const rows = Math.min(stripRows, height-y);
    measure(read(y, Math.min(height-y, rows+1)), width, y, rows, step, tones, residuals);
    progress(Math.round(15 * (y+rows)/height));
  }
  const plan = planRestoration(tones, residuals, strength, neutral);
  const printRadius = Math.min(8, Math.round(Math.min(width, height) / 320));
  const maskReach = Math.max(4 + CONNECT_STEPS, 4 * printRadius);
  const halo = automatic || strokes.length ? REPAIR_REACH + maskReach + 2 : 2;
  const scratchSize = width * Math.min(height, stripRows+2*halo);
  const scratch = automatic || strokes.length ? {
    mask: new Uint8Array(scratchSize),
    clean: new Uint8ClampedArray(4*scratchSize),
    light: automatic ? new Uint8Array(scratchSize) : null,
    candidates: automatic ? new Int8Array(scratchSize) : null,
    top: 0,
    bottom: 0,
  } : null;
  let repaired = 0, changed = 0;
  for (let y = 0; y < height; y += stripRows) {
    const rows = Math.min(stripRows, height-y), top = Math.max(0, y-halo);
    const pixels = read(top, Math.min(height, y+rows+halo)-top);
    const part = renderStrip(pixels, width, top, y-top, rows, plan, automatic, strokes, detail, printRadius, scratch);
    write(part.output, y, rows);
    repaired += part.repaired; changed += part.changed;
    progress(15 + Math.round(80 * (y+rows)/height));
  }
  return { repaired, changed };
}
