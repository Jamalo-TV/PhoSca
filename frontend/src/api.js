const jsonHeaders = { "Content-Type": "application/json" };
export const scanImageAccept = [
  "image/*", ".avif", ".heic", ".heif", ".hif", ".tif", ".tiff", ".psd", ".webp",
  ".dib", ".ico", ".icns", ".jfif", ".jpe", ".mpo", ".jp2", ".j2k", ".j2c", ".jpc", ".jpf", ".jpx",
  ".pbm", ".pgm", ".pnm", ".ppm", ".pcx", ".sgi", ".rgb", ".rgba", ".bw", ".dds", ".qoi", ".ras",
  ".tga", ".icb", ".vda", ".vst",
  ".3fr", ".arw", ".cr2", ".cr3", ".crw", ".dcr", ".dng", ".erf", ".iiq", ".kdc", ".mrw",
  ".nef", ".nrw", ".orf", ".pef", ".raf", ".raw", ".rw2", ".rwl", ".sr2", ".srw", ".x3f",
].join(",");

export async function parseResponse(response) {
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const payload = await response.json();
      detail = payload.detail || payload.error || detail;
    } catch {
      detail = response.statusText;
    }
    const error = new Error(detail);
    error.status = response.status;
    throw error;
  }
  if (response.status === 204) return null;
  return response.json();
}

export async function listAlbums({ production = false } = {}) {
  return parseResponse(await fetch(production ? "/api/v1/albums?production=true" : "/api/v1/albums"));
}

export async function createAlbum(payload) {
  return parseResponse(await fetch("/api/v1/albums", { method: "POST", headers: jsonHeaders, body: JSON.stringify(payload) }));
}

export async function getAlbum(albumId) {
  return parseResponse(await fetch(`/api/v1/albums/${albumId}`));
}

export async function listPages(albumId, signal) {
  return parseResponse(await fetch(`/api/v1/albums/${albumId}/pages`, { signal }));
}

export async function listPhotos(albumId) {
  return parseResponse(await fetch(`/api/v1/albums/${albumId}/photos`));
}

export function hasPhotoCrop(photo) {
  const variants = photo.enhancement_applied?.variants;
  return Boolean(photo.original_storage_path || variants?.source_corrected?.path || variants?.original?.path || photo.storage_path);
}

export async function analyzeAlbumNow(albumId, pageIds = null) {
  return parseResponse(
    await fetch(`/api/v1/albums/${albumId}/analyze-now`, {
      method: "POST",
      headers: jsonHeaders,
      body: JSON.stringify({ page_ids: pageIds }),
    })
  );
}

export async function getPhoto(photoId) {
  return parseResponse(await fetch(`/api/v1/photos/${photoId}`));
}

export async function getPhotoExif(photoId, variant) {
  const query = variant ? `?${new URLSearchParams({ variant })}` : "";
  return parseResponse(await fetch(`/api/v1/photos/${photoId}/exif${query}`));
}

export async function getPresets() {
  return parseResponse(await fetch("/api/v1/presets"));
}

export async function getPhotoVariants(photoId) {
  return parseResponse(await fetch(`/api/v1/photos/${photoId}/variants`));
}

export async function getPageOcr(pageId) {
  return parseResponse(await fetch(`/api/v1/pages/${pageId}/ocr`));
}

export async function getReviewQueue(albumId, type) {
  const params = new URLSearchParams({ type });
  if (albumId) params.set("album_id", albumId);
  return parseResponse(await fetch(`/api/v1/review/queue?${params}`));
}

export async function submitReviewEvent(payload) {
  return parseResponse(await fetch("/api/v1/review/events", {
    method: "POST",
    headers: jsonHeaders,
    body: JSON.stringify(payload),
  }));
}

export async function getReviewProgress() {
  return parseResponse(await fetch("/api/v1/review/progress"));
}

export async function patchBoundingBox(photoId, boundingBox, segmentationMask = null, editId) {
  const body = segmentationMask ? { bounding_box: boundingBox, segmentation_mask: segmentationMask } : { bounding_box: boundingBox };
  const query = editId ? `?${new URLSearchParams({ edit_id: editId })}` : "";
  return parseResponse(
    await fetch(`/api/v1/photos/${photoId}/bounding-box${query}`, {
      method: "PATCH",
      headers: jsonHeaders,
      body: JSON.stringify(body),
    })
  );
}

export async function addPhotoDetection(pageId, photoId, boundingBox, segmentationMask) {
  return parseResponse(await fetch(`/api/v1/pages/${pageId}/photos/${photoId}`, {
    method: "PUT",
    headers: jsonHeaders,
    body: JSON.stringify({ bounding_box: boundingBox, segmentation_mask: segmentationMask }),
  }));
}

export async function removePhotoDetection(photoId, { incorrectOutline = false } = {}) {
  const query = incorrectOutline ? "?incorrect_outline=true" : "";
  return parseResponse(await fetch(`/api/v1/photos/${photoId}${query}`, { method: "DELETE" }));
}

export async function replayCropEdit(photoId, editId, direction) {
  return parseResponse(await fetch(`/api/v1/photos/${photoId}/crop-edits/${editId}/${direction}`, { method: "PUT" }));
}

export async function restorePhotoDetection(photoId) {
  return parseResponse(await fetch(`/api/v1/photos/${photoId}/restore-detection`, { method: "POST" }));
}

export async function patchOcr(ocrId, payload) {
  return parseResponse(
    await fetch(`/api/v1/ocr/${ocrId}`, {
      method: "PATCH",
      headers: jsonHeaders,
      body: JSON.stringify(payload),
    })
  );
}

export async function reprocessPhoto(photoId, preset = "auto") {
  const params = new URLSearchParams({ preset });
  return parseResponse(await fetch(`/api/v1/photos/${photoId}/reprocess?${params}`, { method: "POST" }));
}

export async function search(q) {
  return parseResponse(await fetch(`/api/v1/search?q=${encodeURIComponent(q)}`));
}

export async function uploadFiles(albumId, files, { analyze = true } = {}) {
  const form = new FormData();
  files.forEach((file) => form.append("files", file, file.name));
  const query = analyze ? "" : "?analyze=false";
  return parseResponse(await fetch(`/api/v1/albums/${albumId}/pages/upload${query}`, { method: "POST", headers: { "X-Upload-Retry": "1" }, body: form }));
}

export async function uploadFileChunked(albumId, file, onProgress) {
  const chunkSize = 2 * 1024 * 1024;
  const uploadId = crypto.randomUUID();
  let offset = 0;
  let finalResponse = null;
  while (offset < file.size) {
    const end = Math.min(file.size, offset + chunkSize) - 1;
    const chunk = file.slice(offset, end + 1);
    const form = new FormData();
    form.append("file", chunk, file.name);
    finalResponse = await parseResponse(
      await fetch(`/api/v1/albums/${albumId}/pages/upload/chunk`, {
        method: "POST",
        headers: {
          "Content-Range": `bytes ${offset}-${end}/${file.size}`,
          "X-Upload-ID": uploadId,
          "X-Filename": file.name,
          "X-Upload-Retry": "1",
        },
        body: form,
      })
    );
    offset = end + 1;
    onProgress?.(offset / file.size);
  }
  return finalResponse;
}

export async function listSegmentationTrainingImages() {
  return parseResponse(await fetch("/api/v1/training/segmentation"));
}

export async function uploadSegmentationTrainingImages(files) {
  const form = new FormData();
  files.forEach((file) => form.append("files", file, file.name));
  return parseResponse(await fetch("/api/v1/training/segmentation/images", { method: "POST", body: form }));
}

export async function deleteSegmentationTrainingImage(filename) {
  return parseResponse(await fetch(`/api/v1/training/segmentation/images/${encodeURIComponent(filename)}`, { method: "DELETE" }));
}

export async function getSegmentationTrainingLabels(filename) {
  return parseResponse(await fetch(`/api/v1/training/segmentation/images/${encodeURIComponent(filename)}/labels`));
}

export async function detectSegmentationTrainingLabels(filename) {
  return parseResponse(await fetch(`/api/v1/training/segmentation/images/${encodeURIComponent(filename)}/detect`, { method: "POST" }));
}

export async function saveSegmentationTrainingLabels(filename, polygons) {
  return parseResponse(
    await fetch(`/api/v1/training/segmentation/images/${encodeURIComponent(filename)}/labels`, {
      method: "PUT",
      headers: jsonHeaders,
      body: JSON.stringify({ polygons }),
    })
  );
}

export async function prepareSegmentationTrainingDataset() {
  return parseResponse(await fetch("/api/v1/training/segmentation/prepare", { method: "POST" }));
}
