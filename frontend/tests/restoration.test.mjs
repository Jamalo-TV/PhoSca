import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import { inspectPhoto } from "../src/enhancerInput.js";
import { checkDimensions, restorePhoto, sampleNeutral } from "../src/restoration.js";

function photo(w, h, color) {
  const pixels = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) pixels.set(color(x, y), (y * w + x) * 4);
  }
  return pixels;
}
const gray = value => [value, value, value, 255];

function render(input, width, height, options = {}) {
  const output = new Uint8ClampedArray(input.length);
  const stats = restorePhoto({ width, height, strength: .8, automatic: false, ...options,
    read: (top, rows) => input.subarray(top * width * 4, (top + rows) * width * 4),
    write: (strip, top) => output.set(strip, top * width * 4),
  });
  return { output, stats };
}

test("keeps a clean ramp, a blank scan, alpha and very small images intact", () => {
  for (const [w, h, color] of [[256, 13, x => gray(x)], [51, 24, () => [120, 105, 84, 255]],
    [1, 1, () => gray(203)], [1, 250, (_, y) => gray(y)], [256, 61, x => [x, 6, 201, x % 255]]]) {
    const input = photo(w, h, color);
    assert.deepEqual(render(input, w, h, { automatic: true }).output, input);
  }
});

test("opens faded tones while preserving neutral and sepia channel differences", () => {
  const input = photo(161, 81, x => [x + 59, x + 49, x + 39, 255]);
  const { output } = render(input, 161, 81);
  assert.ok(output[0] < input[0] - 10);
  assert.ok(output.at(-4) > input.at(-4) + 10);
  for (let i = 0; i < output.length; i += 4) {
    assert.equal(output[i] - output[i + 1], 10);
    assert.equal(output[i + 1] - output[i + 2], 10);
  }
});

test("reduces noise within two fields without smoothing across their edge", () => {
  let seed = 125;
  const input = photo(128, 96, x => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return gray((x < 64 ? 14 : 241) + Math.round(seed / 2**32 * 22 - 11));
  });
  const { output } = render(input, 128, 96);
  let before = 0, after = 0;
  for (let i = 0; i < input.length; i += 4) {
    const target = (i / 4) % 128 < 64 ? 14 : 241;
    before += (input[i] - target) ** 2; after += (output[i] - target) ** 2;
    assert.ok(Math.abs(output[i] - target) <= 12);
  }
  assert.ok(after < before * .65);
});

test("keeps a gray paper background when dark lettering occupies a small part of the page", () => {
  const input = photo(140, 80, (x, y) => gray(y % 15 < 3 && x % 11 < 7 ? 55 : 138));
  assert.deepEqual(render(input, 140, 80).output, input);
});

test("recovers a faint section connected to a strong scratch and leaves an isolated faint line alone", () => {
  const w = 60, h = 95;
  const input = photo(w, h, (x, y) => gray(x === 16 && y > 5 && y < 89 ? (y >= 39 && y <= 44 ? 141 : 200) :
    x === 44 && y > 8 && y < 86 ? 141 : 125));
  const { output } = render(input, w, h, { strength: 0, automatic: true });
  assert.equal(output[(42*w+16)*4], 125);
  assert.equal(output[(42*w+44)*4], 141);
});

test("a hand-picked neutral corrects the cast and pins black and white", () => {
  const input = photo(90, 30, x => x < 2 ? gray(0) : x > 87 ? gray(255) : [160, 139, 119, 255]);
  const neutral = sampleNeutral(new Uint8ClampedArray([160,139,119,255, 0,0,0,0]));
  const { output } = render(input, 90, 30, { strength: 0, neutral });
  assert.equal(output[40], output[41]);
  assert.equal(output[41], output[42]);
  assert.deepEqual([...output.slice(0,4)], gray(0));
  assert.deepEqual([...output.slice(-4)], gray(255));
  assert.throws(() => sampleNeutral(new Uint8ClampedArray([245,250,255,255])), /gray object/);
});

test("soft detail improves a blurred edge without overshooting its darkest or lightest pixels", () => {
  const profile = [30, 35, 60, 95, 166, 204, 225, 230];
  const w = 60, h = 32;
  const input = photo(w, h, x => gray(profile[Math.max(0, Math.min(7, x-26))]));
  const { output } = render(input, w, h, { strength: 0, detail: true });
  let before = 0, after = 0;
  for (let p = 0; p < w*h; p++) {
    const target = p % w < 30 ? 30 : 230;
    before += Math.abs(input[p*4]-target); after += Math.abs(output[p*4]-target);
    assert.ok(output[p*4] >= 30 && output[p*4] <= 230);
  }
  assert.ok(after < before * .95);
});

test("repairs light and dark scratches across a scene edge and preserves unmasked pixels", () => {
  const w = 90, h = 135;
  const original = photo(w, h, (_, y) => gray(y < 63 ? 68 : 168));
  const damage = original.slice();
  for (let y = 10; y < h - 9; y++) {
    damage.set(gray(239), (y * w + 24) * 4);
    damage.set(gray(23), (y * w + 64) * 4);
  }
  const { output, stats } = render(damage, w, h, { strength: 0, automatic: true });
  assert.ok(stats.repaired >= 2 * (h - 30));
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      if (x !== 24 && x !== 64) assert.equal(output[i], original[i]);
      else if (y >= 13 && y < h - 13 && Math.abs(y - 63) > 3) assert.equal(output[i], original[i]);
    }
  }
  assert.deepEqual(render(damage, w, h, { strength: 0 }).output, damage);
});

test("tracks a wider crease at scan resolution through a strip boundary", () => {
  const w = 910, h = 901;
  const input = photo(w, h, x => gray(Math.abs(x - 393) <= 2 ? 230 : 90));
  const { output } = render(input, w, h, { strength: 0, automatic: true, stripRows: 128 });
  for (const y of [126, 127, 128, 129]) {
    assert.equal(output[(y*w+393)*4], 90);
    assert.equal(output[(y*w+395)*4], 90);
  }
});

test("brush-only repair stays inside its mark and overlapping strips match one whole-image pass", () => {
  const w = 93, h = 173;
  const input = photo(w, h, (x, y) => gray(x === 42 && y > 8 && y < 164 ? 238 : 44 + Math.floor(y / 2)));
  const strokes = [{ points: [[42, 10], [42, 162]], size: 4 }];
  const { output } = render(input, w, h, { strength: 0, strokes });
  assert.equal(output[(64 * w + 42) * 4], 76);
  for (let i = 0; i < output.length; i += 4) {
    if (Math.abs(i / 4 % w - 42) > 2) assert.equal(output[i], input[i]);
  }
  const options = { automatic: true, strokes, detail: true };
  assert.deepEqual(render(input, w, h, { ...options, stripRows: 17 }), render(input, w, h, { ...options, stripRows: h }));
});

test("rejects excessive dimensions, mislabeled input and animated images before decoding", async () => {
  assert.throws(() => checkDimensions(6000, 4001), /24 megapixels/);
  assert.throws(() => checkDimensions(12001, 1), /12,000/);
  assert.doesNotThrow(() => checkDimensions(6000, 4000));
  await assert.rejects(inspectPhoto(new Blob(["this is text disguised as a JPG"], { type: "image/jpeg" })), /readable/);
  const sample = await readFile(new URL("../public/enhancer-sample.png", import.meta.url));
  await inspectPhoto(new Blob([sample]));
  const oversized = Buffer.from(sample);
  oversized.writeUInt32BE(90000, 16);
  await assert.rejects(inspectPhoto(new Blob([oversized])), /24 megapixels/);
  const animated = Buffer.from(sample);
  animated.write("acTL", 37);
  await assert.rejects(inspectPhoto(new Blob([animated])), /still photo/);
});
