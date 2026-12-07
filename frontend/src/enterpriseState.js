export const isScanning = page => page.state === "queued" || page.state === "processing";
export const needsReview = page => page.state === "check" || page.state === "failed";

export function orderCardState(order) {
  if (!order.total_pages) return "empty";
  if (order.status === "processing" || order.status === "failed") return order.status;
  return order.review_needed_count ? "check" : order.status;
}

export function exportPhotosByStatus(pages) {
  const ready = [], review = [], all = [];
  for (const page of pages) {
    const group = page.state === "ready" ? ready : needsReview(page) ? review : null;
    if (!group) continue;
    for (const photo of page.photos) {
      if (!photo.image) continue;
      const item = { id: photo.id, image: photo.image, number: photo.number, pageNumber: page.number, ready: group === ready };
      group.push(item);
      all.push(item);
    }
  }
  return { ready, review, all };
}

const germanDetails = /^(?:Diese Auftragsnummer|Wähle|Der (?:gewählte|lokale|Export)|Die Seite wurde|Die Fotoauswahl|Korrigiere|Seite \d|Keine Fotos|„)/;

export function enterpriseError(error) {
  if (error.message === "protected_region_cut") return "Der Rahmen schneidet einen geschützten Bildbereich. Verschiebe die betroffene Kante.";
  if (error.status === 422 && /^(?:invalid_(?:warp|image)_quad|(?:non_convex|degenerate|duplicate|invalid|unstable|excessive)_perspective|perspective_(?:corners|quad|reprojection)|image_quad_outside_print|Bounding box)/.test(error.message)) {
    return "Die vier Ecken bilden keinen gültigen Zuschnitt. Prüfe ihre Reihenfolge und den Abstand zwischen den Ecken.";
  }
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
