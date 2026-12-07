import { parseResponse } from "./api.js";

const base = "/api/v1";
const json = (payload) => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
});
const request = async (path, options) => parseResponse(await fetch(base + path, options));

export const getProfile = () => request("/profile");
async function changeProfile(options) {
  const result = await request("/profile", options);
  try { localStorage.setItem("phosca-session-change", crypto.randomUUID()); } catch { /* Storage may be disabled. */ }
  return result;
}
export const signIn = (username) => changeProfile(json({ username }));
export const signOut = () => changeProfile({ method: "DELETE" });
export async function saveTrainingChoice(enabled) {
  const profile = await request("/profile/training", { ...json({ enabled }), method: "PATCH" });
  try { localStorage.setItem("phosca-scan-preference", crypto.randomUUID()); } catch { /* Storage may be disabled. */ }
  return profile;
}
export const getLibrary = (signal) => request("/library", { signal });
export const getCollection = (id, signal) => request(`/library/${id}`, { signal });
export function startScan(id, { pageId, onlyUploaded = false } = {}) {
  const query = new URLSearchParams();
  if (pageId) query.set("page_id", pageId);
  if (onlyUploaded) query.set("only_uploaded", "true");
  return request(`/library/${id}/scan${query.size ? `?${query}` : ""}`, { method: "POST" });
}
const exportQuery = (format, scope) => `?${new URLSearchParams({ format, scope })}`;
export const productionArchive = (id, format, scope) => `${base}/library/${id}/export${exportQuery(format, scope)}`;
export const createDesktopOrder = (order) => request("/desktop/orders", json(order));
export const getDesktopFolders = (id) => request(`/desktop/orders/${id}/folders`);
export const saveDesktopFolders = (id, folders) => request(`/desktop/orders/${id}/folders`, { ...json(folders), method: "PUT" });
export const exportDesktopPhotos = (id, format, scope, photoIds) => request(`/desktop/orders/${id}/export${exportQuery(format, scope)}`, {
  method: "POST", body: photoIds && new URLSearchParams(photoIds.map(photoId => ["photo_ids", photoId])),
});
export const deletePage = (id, pageId) => request(`/library/${id}/pages/${pageId}`, { method: "DELETE" });
export const keepPage = (id, page) => request(`/library/${id}/pages/${page.id}/check`, json({ revision: page.revision }));
export const pageImage = (id) => `${base}/pages/${id}/image?preview=true`;
export const pageDownload = (id) => `${base}/pages/${id}/image`;
export const archiveDownload = (id, kind) => `${base}/library/${id}/download/${kind}`;
export const imageDownload = (url) => url + (url.includes("?") ? "&" : "?") + "download=true";
export const thumbnail = (url) => url + (url.includes("?") ? "&" : "?") + "thumbnail=true";

export async function newQuickScan(files) {
  const body = new FormData();
  files.forEach((file) => body.append("files", file, file.name));
  return request("/library/quick-scans", { method: "POST", body });
}

export function friendlyError(error) {
  if (error instanceof TypeError) return "PhoSca couldn’t connect. Check your connection and try again.";
  if (error.status === 401) return "Your session has ended. Sign in again to continue.";
  if (error.status === 413) return "These images are too large. Try uploading fewer or smaller images at a time.";
  if (error.status === 429) return "There have been several uploads in a row. Wait a moment and try again.";
  if (error.status >= 500 && error.status !== 503) return "PhoSca couldn’t finish that action. Please try again.";
  if (error.message?.includes("Duplicate file")) return "The same image was selected twice. Choose each page once.";
  return error.message || "Something went wrong. Please try again.";
}
