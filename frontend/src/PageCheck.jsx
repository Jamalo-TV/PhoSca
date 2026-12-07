import { Check, ChevronLeft, ChevronRight, Crop, Download, Plus, Redo2, Save, Trash2, Undo2 } from "lucide-react";
import { useLayoutEffect, useRef, useState } from "react";
import { addPhotoDetection, patchBoundingBox, removePhotoDetection, replayCropEdit, restorePhotoDetection } from "./api.js";
import { Modal, Notice, Spin } from "./LibraryControls.jsx";
import { friendlyError, imageDownload, keepPage, pageDownload, pageImage } from "./customerApi.js";
import { enterpriseError } from "./enterpriseState.js";

const pin = (value) => Math.max(0, Math.min(1, value));
const rectangle = ({ x1, y1, x2, y2 }) => [{ x: x1, y: y1 }, { x: x2, y: y1 }, { x: x2, y: y2 }, { x: x1, y: y2 }];
const emptyHistory = { edits: [], position: 0 };
const removeOutline = id => removePhotoDetection(id, { incorrectOutline: true });
function outline(photo) {
  if (photo.corners?.length === 4 && photo.corners.every(p => Number.isFinite(p.x) && p.x >= 0 && p.x <= 1 && Number.isFinite(p.y) && p.y >= 0 && p.y <= 1)) return photo.corners;
  return rectangle(photo.box);
}

function PageLens({ imageRef, point }) {
  const canvasRef = useRef(null);
  const latestPoint = useRef(point);
  const paint = useRef(null);

  useLayoutEffect(() => {
    const image = imageRef.current;
    const canvas = canvasRef.current;
    function draw() {
      const frame = image.getBoundingClientRect();
      const diameter = canvas.clientWidth;
      if (!frame.width || !frame.height || !diameter || !image.naturalWidth) return;
      const pixels = Math.round(diameter * window.devicePixelRatio);
      if (canvas.width !== pixels || canvas.height !== pixels) {
        canvas.width = pixels;
        canvas.height = pixels;
      }
      // Sample the original at three times its on-screen scale, including at the page edges.
      const width = diameter * image.naturalWidth / (3 * frame.width);
      const height = diameter * image.naturalHeight / (3 * frame.height);
      const { x, y } = latestPoint.current;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, pixels, pixels);
      ctx.drawImage(image, x * image.naturalWidth - width / 2, y * image.naturalHeight - height / 2,
        width, height, 0, 0, pixels, pixels);
    }
    paint.current = draw;
    const observer = new ResizeObserver(draw);
    observer.observe(image);
    observer.observe(canvas);
    return () => { observer.disconnect(); paint.current = null; };
  }, [imageRef]);
  useLayoutEffect(() => { latestPoint.current = point; paint.current?.(); }, [point]);

  return <div className={`ps-page-lens ${point.x > .5 ? "on-left" : ""}`} aria-hidden="true">
    <canvas ref={canvasRef} />
  </div>;
}

export function PhotoViewer({ photos, initial, onClose, onEdit }) {
  const [selectedId, setSelectedId] = useState(photos[initial].id);
  const index = Math.max(0, photos.findIndex(photo => photo.id === selectedId));
  const [trim, setTrim] = useState(false);
  const item = photos[index];
  const url = trim && item.trimmed_image ? item.trimmed_image : item.image;
  function step(direction) { setSelectedId(photos[index + direction].id); setTrim(false); }
  return <Modal title={`Photo ${index + 1} of ${photos.length}`} wide onClose={onClose}>
    <div className="ps-preview"><img key={url} src={url} alt={`Extracted photo from ${item.page.name}`} /></div>
    <div className="ps-view-options"><span className="ps-origin">From {item.page.name}</span>
      {item.trimmed_image && <label className="ps-switch"><input type="checkbox" checked={trim} onChange={e => setTrim(e.target.checked)} />Trim paper border</label>}</div>
    <div className="ps-dialog-foot"><div className="ps-actions"><button className="ps-icon" aria-label="Previous photo" disabled={!index} onClick={() => step(-1)}><ChevronLeft /></button>
      <button className="ps-icon" aria-label="Next photo" disabled={index === photos.length - 1} onClick={() => step(1)}><ChevronRight /></button></div>
      <div className="ps-actions"><button className="ps-btn" onClick={() => onEdit(item)}><Crop />Adjust edges</button>
        <a className="ps-btn ps-primary" href={imageDownload(url)} download><Download />Download photo</a></div></div>
  </Modal>;
}

export function PageCheck({ collectionId, page, firstPhoto, onClose, refresh, onKept, inline = false, onLocked,
  reviewAll, hasNext, history = emptyHistory, onHistoryChange }) {
  const [selectedId, setSelectedId] = useState(firstPhoto || page.photos.find(p => p.needs_check)?.id || page.photos[0]?.id);
  const [drafts, setDrafts] = useState([]);
  const draft = drafts.find(item => item.id === selectedId);
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [ratio, setRatio] = useState(null);
  const [imageFailed, setImageFailed] = useState(false);
  const sheet = useRef(null);
  const imageRef = useRef(null);
  const cornerMoved = useRef(false);
  const [lensEnabled, setLensEnabled] = useState(true);
  const [activeCorner, setActiveCorner] = useState(0);
  const [inspectionPoint, setInspectionPoint] = useState(null);
  const selected = page.photos.find(p => p.id === selectedId) || (draft ? null : page.photos[0]);
  const locked = drafts.length > 0 || !!pending;
  useLayoutEffect(() => { onLocked?.(locked); }, [onLocked, locked]);
  const copy = (english, german) => inline ? german : english;
  const canEdit = page.state === "check" || page.state === "ready";
  const canKeep = page.photos.every(photo => photo.image) && canEdit;
  const items = page.photos.map((photo, i) => {
    const edit = drafts.find(item => item.id === photo.id);
    return { ...photo, number: photo.number ?? i + 1, points: edit?.points || outline(photo), unsaved: !!edit };
  });
  for (const edit of drafts) {
    if (edit.isNew && !page.photos.some(photo => photo.id === edit.id)) items.push({ ...edit, unsaved: true });
  }

  function begin(add) {
    setMessage(""); setError("");
    focusCorner(0);
    const crop = add ? { id: crypto.randomUUID(), isNew: true, points: rectangle({ x1: .27, y1: .27, x2: .73, y2: .73 }) }
      : { id: selected.id, points: outline(selected), editId: inline ? crypto.randomUUID() : undefined };
    setDrafts(current => [...current, { ...crop, undo: [], redo: [] }]);
    setSelectedId(crop.id);
  }
  function select(id) {
    setSelectedId(id);
    focusCorner(0);
    setError(""); setMessage("");
  }
  function updateDraft(change) {
    setDrafts(current => current.map(item => item.id === draft.id ? change(item) : item));
  }
  function focusCorner(i) {
    setActiveCorner(i);
    setInspectionPoint(null);
  }
  function pointOnPage(e) {
    const rect = sheet.current.getBoundingClientRect();
    return { x: pin((e.clientX - rect.left) / rect.width), y: pin((e.clientY - rect.top) / rect.height) };
  }
  function inspect(e) {
    if (draft && lensEnabled && !e.target.closest(".ps-corner")) setInspectionPoint(pointOnPage(e));
  }
  function move(i, x, y, remember = true) {
    updateDraft(current => ({
      ...current, points: current.points.map((p, n) => n === i ? { x: pin(x), y: pin(y) } : p),
      undo: inline && remember ? [...current.undo, current.points] : current.undo, redo: [],
    }));
  }
  function drag(e, i) {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    focusCorner(i);
    const point = pointOnPage(e);
    move(i, point.x, point.y, !cornerMoved.current);
    cornerMoved.current = true;
  }
  function nudge(e, i) {
    const delta = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!delta) return;
    e.preventDefault();
    focusCorner(i);
    const step = e.shiftKey ? .02 : .002;
    move(i, draft.points[i].x + step * delta[0], draft.points[i].y + step * delta[1]);
  }
  async function perform(action, operation) {
    if (pending) return;
    setPending(action); setMessage(""); setError("");
    try { await operation(); }
    catch (err) { setError(inline ? enterpriseError(err) : friendlyError(err)); }
    finally { setPending(""); }
  }
  function recordEdits(changes) {
    if (!onHistoryChange || !changes.length) return;
    const edits = [...history.edits.slice(0, history.position), ...changes];
    onHistoryChange({ edits, position: edits.length });
  }
  function replay(direction) {
    const undo = direction === "undo";
    if (pending) return;
    if (draft) {
      if (!draft[direction].length) return;
      const opposite = undo ? "redo" : "undo";
      updateDraft(current => ({ ...current, points: current[direction].at(-1), [direction]: current[direction].slice(0, -1),
        [opposite]: [...current[opposite], current.points] }));
      setInspectionPoint(null);
      return;
    }
    const edit = history.edits[undo ? history.position - 1 : history.position];
    if (!edit || !canEdit || drafts.length) return;
    perform(direction, async () => {
      await edit[direction]();
      onHistoryChange({ ...history, position: history.position + (undo ? -1 : 1) });
      setSelectedId(edit.id);
      await refresh();
      setMessage(undo ? "Aktion rückgängig gemacht." : "Aktion wiederholt.");
    });
  }
  function save() {
    perform("save", async () => {
      const saved = [];
      let failed;
      for (const { id, points, isNew, editId } of drafts) {
        try {
          const xs = points.map(p => p.x), ys = points.map(p => p.y);
          const box = { x1: Math.min(...xs), y1: Math.min(...ys), x2: Math.max(...xs), y2: Math.max(...ys) };
          const mask = { polygon: points, visible_polygon: points, warp_quad: points, source: "manual_quad" };
          if (isNew) {
            await addPhotoDetection(page.id, id, box, mask);
            saved.push({ id, undo: () => removeOutline(id), redo: () => restorePhotoDetection(id) });
          } else {
            await patchBoundingBox(id, box, mask, editId);
            saved.push({ id, undo: () => replayCropEdit(id, editId, "undo"), redo: () => replayCropEdit(id, editId, "redo") });
          }
        } catch (error) {
          failed ??= { id, error };
        }
      }
      setSelectedId(failed?.id || saved.at(-1)?.id);
      if (saved.length) {
        recordEdits(saved);
        setDrafts(current => current.filter(item => !saved.some(edit => edit.id === item.id)));
        await refresh();
        setMessage(copy("Photo edges saved.", saved.length === 1 ? "Zuschnitt gespeichert." : `${saved.length} Zuschnitte gespeichert.`));
      }
      if (failed) throw failed.error;
    });
  }
  function remove() {
    if (!inline && !window.confirm("Remove this incorrect outline and its extracted photo? Your original page will stay in your library.")) return;
    const { id } = selected;
    perform("remove", async () => {
      await removeOutline(id);
      recordEdits([{ id, undo: () => restorePhotoDetection(id), redo: () => removeOutline(id) }]);
      await refresh(); setMessage(copy("Outline removed.", "Zuschnitt entfernt."));
    });
  }
  function approve() {
    perform("keep", async () => { await keepPage(collectionId, page); const next = await refresh(); onKept(next); });
  }
  function close() {
    if (!drafts.length || window.confirm("Discard the unsaved edge changes?")) onClose();
  }
  const source = <div className="ps-paper-stage">
        {imageFailed && <Notice error>{copy("This original image could not be opened.", "Der Originalscan konnte nicht geöffnet werden.")}</Notice>}
        <div ref={sheet} className="ps-sheet" style={{ "--ratio": ratio || 1, visibility: ratio ? "visible" : "hidden" }}
          onPointerMove={inspect} onPointerDown={inspect} onPointerLeave={() => setInspectionPoint(null)}>
          <img ref={imageRef} src={pageImage(page.id)} alt={copy(`Uploaded page, ${page.name}`, `Originalscan ${page.name}`)} draggable={false}
            onLoad={e => setRatio(e.target.naturalWidth / e.target.naturalHeight)} onError={() => setImageFailed(true)} />
          {canEdit && <svg viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">
            {items.map(item => <polygon key={item.id} className={item.id === (draft?.id || selected?.id) ? "active" : ""}
              points={item.points.map(p => `${p.x * 1000},${p.y * 1000}`).join(" ")}
              onClick={() => { if ((!draft || inline) && !pending && item.id !== selectedId) select(item.id); }} />)}
          </svg>}
          {canEdit && (!draft || inline) && items.filter(item => item.id !== draft?.id).map((item, i) => <button key={item.id} className={`ps-photo-number ${item.id === selected?.id ? "current" : ""}`}
            style={{ left: `${item.points.reduce((sum, p) => sum + p.x, 0) * 25}%`, top: `${item.points.reduce((sum, p) => sum + p.y, 0) * 25}%` }}
            disabled={!!pending} aria-label={copy(`Select photo ${item.number}`, item.number ? `Foto ${item.number} auswählen` : `Neuen Rahmen ${i + 1} auswählen`)}
            onClick={() => select(item.id)}>{item.number ?? <Plus size={16} />}</button>)}
          {draft?.points.map((p, i) => <button key={`${draft.id}-${i}`} className="ps-corner" disabled={!!pending} aria-label={copy(`Move corner ${i + 1}`, `Ecke ${i + 1} verschieben`)}
            autoFocus={inline && i === 0}
            style={{ left: `${p.x * 100}%`, top: `${p.y * 100}%` }} onKeyDown={e => nudge(e, i)}
            onFocus={() => focusCorner(i)} onPointerEnter={() => focusCorner(i)}
            onPointerDown={e => { focusCorner(i); cornerMoved.current = false; e.currentTarget.setPointerCapture(e.pointerId); }} onPointerMove={e => drag(e, i)}
            onPointerUp={e => { if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId); }}>{i + 1}</button>)}
        </div>
        {draft && lensEnabled && ratio && <PageLens imageRef={imageRef} point={inspectionPoint || draft.points[activeCorner]} />}
      </div>;
  const tools = <div className="ps-check-tools">
        {page.quality_note && !draft && <p>{page.quality_note}</p>}
        {!inline && <h3>{draft ? (draft.isNew ? "Mark a photo" : "Adjust the edges") : page.state === "check" ? "Check this page" : canEdit ? "Photos on this page" : "Original page"}</h3>}
        {(!inline || draft || page.state === "check") && <p>{draft ? copy("Move the four corners to the edges of the photo. You can drag them or use the arrow keys.", "Ziehe die vier Ecken oder verschiebe sie mit den Pfeiltasten.") :
          inline ? page.reason || (page.edits_to_confirm ? "Prüfe die Änderungen und die Anzahl der Fotos. Gib die Seite anschließend frei." :
            "Prüfe, ob alle Fotos erfasst sind und die Rahmen an den Fotokanten liegen.") :
          page.edits_to_confirm && canKeep ? "Check the changes and the photo count, then confirm the page." :
          page.reason || (canEdit ? "You can adjust an outline or mark a photo we missed." : "This is the image you uploaded.")}</p>}
        {canEdit && !draft && selected && <>
          {!inline && <label className="ps-field">Selected photo<select value={selected.id} onChange={e => select(e.target.value)}>
            {page.photos.map((p, i) => <option key={p.id} value={p.id}>Photo {i + 1}{!p.image ? " · adjust edges" : p.needs_check && page.state === "check" ? " · check edges" : ""}</option>)}</select></label>}
          <button className="ps-btn" disabled={!!pending || !ratio} onClick={() => begin(false)}><Crop />{copy("Adjust edges", "Zuschnitt korrigieren")}</button>
          <button className="ps-link" onClick={remove} disabled={!!pending}>{pending === "remove" ? <Spin /> : <Trash2 />}{copy("Remove wrong outline", "Zuschnitt entfernen")}</button>
        </>}
        {canEdit && (!draft || inline) && <button className="ps-btn" disabled={!!pending || !ratio} onClick={() => begin(true)}>
          <Plus />{copy("Mark a missed photo", drafts.length ? "Weiteren Rahmen hinzufügen" : "Foto markieren")}</button>}
        {draft && <><label className="ps-switch"><input type="checkbox" checked={lensEnabled}
          onChange={e => setLensEnabled(e.target.checked)} />{copy("Magnifying lens (3×)", "Lupe (3×)")}</label>
          <button className="ps-link" disabled={!!pending} onClick={() => {
            const remaining = drafts.filter(item => item.id !== draft.id);
            setDrafts(remaining); select(remaining.at(-1)?.id || draft.id);
          }}>{copy("Cancel edit", "Bearbeitung abbrechen")}</button></>}
      </div>;
  const action = drafts.length ? <button className="ps-btn ps-primary" disabled={!!pending || !ratio} onClick={save}>{pending === "save" ? <Spin /> : <Save />}
    {pending === "save" ? copy("Saving photo…", "Wird gespeichert…") : copy("Save edges", drafts.length === 1 ? "Zuschnitt speichern" : `${drafts.length} Zuschnitte speichern`)}</button> :
    page.state === "check" || (canEdit && (page.edits_to_confirm || reviewAll)) ? <button className="ps-btn ps-primary" disabled={!canKeep || !!pending || !ratio}
      onClick={approve}>{pending === "keep" ? <Spin /> : <Check />}{page.photos.length ? copy(page.edits_to_confirm ? "Confirm whole page" : "Looks good", hasNext ? "Freigeben und weiter" : "Seite freigeben") :
        copy("Keep page without photos", hasNext ? "Ohne Fotos freigeben und weiter" : "Seite ohne Fotos bestätigen")}</button> : null;
  if (inline) return <div className="pp-split">
    <section className="pp-pane" aria-labelledby="pp-source"><header><h2 id="pp-source">Originalscan</h2><small title={page.name}>Seite {page.number} · {page.name}</small></header>{source}</section>
    <section className="pp-pane" aria-labelledby="pp-result"><header><h2 id="pp-result">Zuschnitte</h2><small>{page.photos.length} {page.photos.length === 1 ? "Foto" : "Fotos"}</small></header>
      <div className="pp-result">
        {selected?.image ? <img key={`${selected.id}-${page.revision}`} src={selected.image} alt={`Zuschnitt von Foto ${selected.number}`} /> :
          <p>{draft?.isNew ? "Die Vorschau erscheint nach dem Speichern des Rahmens." :
            selected ? "Korrigiere den Rahmen, um den Zuschnitt zu sehen." : "Für diese Seite liegen noch keine Zuschnitte vor."}</p>}
      </div>
      {!!items.length && <div className="pp-photo-strip" role="group" aria-label="Fotos dieser Seite">{items.map(photo =>
        <button key={photo.id} type="button" disabled={!!pending} aria-pressed={(draft?.id || selected?.id) === photo.id}
          onClick={() => select(photo.id)}><span>{photo.number ? `Foto ${photo.number}` : "Neuer Rahmen"}</span>
          {photo.unsaved ? <small>Ungespeichert</small> : page.state === "check" && photo.needs_check && <small>Prüfen</small>}</button>)}</div>}
      {tools}
      <Notice error>{error}</Notice><Notice>{message}</Notice>
      {(canEdit || action) && <div className="pp-editor-action">
        {canEdit && <div className="ps-actions" role="group" aria-label="Zuschnittverlauf">
          <button className="ps-btn" disabled={!!pending || !(draft ? draft.undo.length : !drafts.length && history.position)} onClick={() => replay("undo")}>
            {pending === "undo" ? <Spin /> : <Undo2 />}Rückgängig</button>
          <button className="ps-btn" disabled={!!pending || !(draft ? draft.redo.length : !drafts.length && history.edits.length - history.position)} onClick={() => replay("redo")}>
            {pending === "redo" ? <Spin /> : <Redo2 />}Wiederholen</button>
        </div>}
        {action}
      </div>}
    </section>
  </div>;
  return <Modal title={page.name} wide onClose={close} busy={!!pending}>
    <div className="ps-check-layout">{source}{tools}</div>
    <Notice error>{error}</Notice><Notice>{message}</Notice>
    <div className="ps-dialog-foot"><a className="ps-btn" href={pageDownload(page.id)} download><Download />Original page</a>
      {action || <button className="ps-btn ps-primary" disabled={!!pending} onClick={close}>Done</button>}</div>
  </Modal>;
}
