import { checkDimensions, restorePhoto } from "./restoration.js";

self.onmessage = async ({ data: job }) => {
  let bitmap;
  try {
    const progress = value => self.postMessage({ progress: value });
    if (job.pixels) {
      // Some browsers can decode photos only on the main thread.
      const { width, height, pixels } = job;
      const output = new Uint8ClampedArray(pixels.length);
      const stats = restorePhoto({ ...job, progress,
        read: (top, rows) => pixels.subarray(top * width * 4, (top + rows) * width * 4),
        write: (strip, top) => output.set(strip, top * width * 4),
      });
      self.postMessage({ pixels: output, width, height, stats }, [output.buffer]);
      return;
    }
    if (typeof OffscreenCanvas === "undefined" || !OffscreenCanvas.prototype.convertToBlob ||
        typeof createImageBitmap !== "function") {
      self.postMessage({ needsPixels: true });
      return;
    }
    try { bitmap = await createImageBitmap(job.file, { imageOrientation: "from-image" }); }
    catch { self.postMessage({ needsPixels: true }); return; }
    const { width, height } = bitmap;
    checkDimensions(width, height);
    if (width !== job.width || height !== job.height) {
      self.postMessage({ needsPixels: true });
      return;
    }
    const source = new OffscreenCanvas(width, 1);
    const section = source.getContext("2d", { willReadFrequently: true });
    const output = new OffscreenCanvas(width, height);
    const dest = output.getContext("2d");
    if (!section || !dest) { self.postMessage({ needsPixels: true }); return; }
    const stats = restorePhoto({ ...job, progress,
      read(top, rows) {
        if (source.height < rows) source.height = rows;
        section.clearRect(0, 0, width, rows);
        section.drawImage(bitmap, 0, top, width, rows, 0, 0, width, rows);
        return section.getImageData(0, 0, width, rows).data;
      },
      write(strip, top, rows) { dest.putImageData(new ImageData(strip, width, rows), 0, top); },
    });
    bitmap.close(); bitmap = null;
    self.postMessage({ blob: await output.convertToBlob({ type: "image/png" }), stats });
  } catch {
    self.postMessage({ error: "This device couldn’t finish this photo. Try a smaller copy or close other tabs and retry." });
  } finally { bitmap?.close(); }
};
