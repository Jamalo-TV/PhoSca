export const isScanning = page => page.state === "queued" || page.state === "processing";
export const needsReview = page => page.state === "check" || page.state === "failed";

export function orderCardState(order) {
  if (!order.total_pages) return "empty";
  if (order.status === "processing" || order.status === "failed") return order.status;
  return order.review_needed_count ? "check" : order.status;
}

export function exportState(pages, { working, failed, hasTarget }) {
  if (working || pages.some(isScanning)) return "working";
  if (failed || pages.some(page => page.state === "failed")) return "failed";
  if (pages.some(needsReview)) return "check";
  if (!hasTarget || pages.some(page => page.state !== "ready") || !pages.some(page => page.photos.length)) return "waiting";
  return "ready";
}

const germanDetails = /^(?:Diese Auftragsnummer|Wähle|Der (?:gewählte|lokale|Export)|Die Seite wurde|Korrigiere|Seite \d|Keine Fotos|„)/;

export function enterpriseError(error) {
  if (error.message?.includes("multi-frame images")) return "Importiere mehrseitige oder animierte Dateien als einzelne Standbilder.";
  if (error.message?.includes("pixel limit")) return "Das Bild überschreitet die zulässige Auflösung.";
  if (error.message?.startsWith("Invalid image upload:") || error.message?.includes("MIME type")) return "Die Bilddatei ist beschädigt oder ihr Format wird nicht unterstützt.";
  if (germanDetails.test(error.message)) return error.message;
  if (error instanceof TypeError || error.status === 503) return "PhoSca ist gerade nicht erreichbar. Versuche es erneut.";
  if (error.status === 401 || error.status === 404) return "Der Eintrag ist in dieser PhoSca-Sitzung nicht verfügbar.";
  if (error.status === 413) return "Die Dateien sind zu groß. Verarbeite die Scans in kleineren Gruppen.";
  if (error.status === 409) return "Der Eintrag wurde geändert. Lade den Auftrag erneut und prüfe den aktuellen Stand.";
  if (error.status === 422 || error.status === 400) return "Die Eingabe konnte nicht verarbeitet werden. Prüfe die Angaben und versuche es erneut.";
  return "Die Aktion konnte nicht abgeschlossen werden. Versuche es erneut.";
}
