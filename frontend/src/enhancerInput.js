import { checkDimensions, MAX_BYTES } from "./restoration.js";

const invalid = () => new Error("Choose a readable JPG, PNG, or WebP photo.");
const animated = () => new Error("Choose a still photo or export one frame of this animation.");

// Check the encoded dimensions before asking the browser to allocate a bitmap.
export async function inspectPhoto(file) {
  if (!file.size || file.size > MAX_BYTES) throw new Error("Choose a photo between 1 byte and 40 MiB.");
  const view = new DataView(await file.arrayBuffer());
  const length = view.byteLength;
  if (length < 12) throw invalid();
  if (view.getUint32(0) === 0x89504e47 && view.getUint32(4) === 0x0d0a1a0a && length >= 33) {
    checkDimensions(view.getUint32(16), view.getUint32(20));
    for (let i = 8; i + 12 <= length; i += 12 + view.getUint32(i)) {
      const kind = view.getUint32(i + 4);
      if (kind === 0x6163544c) throw animated(); // acTL
      if (kind === 0x49444154) return; // IDAT
    }
  } else if (view.getUint16(0) === 0xffd8) {
    let i = 2;
    while (i + 4 < length && view.getUint8(i++) === 0xff) {
      while (i < length && view.getUint8(i) === 0xff) i++;
      if (i + 2 >= length) break;
      const marker = view.getUint8(i++);
      if (marker === 0xda || marker === 0xd9) break;
      const size = view.getUint16(i);
      if (size < 2 || i + size > length) break;
      if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker) && size >= 8) {
        checkDimensions(view.getUint16(i + 5), view.getUint16(i + 3));
        return;
      }
      i += size;
    }
  } else if (view.getUint32(0) === 0x52494646 && view.getUint32(8) === 0x57454250 && length >= 30) {
    const kind = view.getUint32(12);
    if (kind === 0x56503858) { // VP8X
      if (view.getUint8(20) & 2) throw animated();
      const u24 = i => view.getUint16(i, true) + 65536 * view.getUint8(i + 2) + 1;
      return checkDimensions(u24(24), u24(27));
    }
    if (kind === 0x56503820) return checkDimensions(view.getUint16(26, true) & 16383, view.getUint16(28, true) & 16383);
    if (kind === 0x5650384c && view.getUint8(20) === 0x2f) {
      const bits = view.getUint32(21, true);
      return checkDimensions(1 + (bits & 16383), 1 + ((bits >>> 14) & 16383));
    }
  }
  throw invalid();
}
