import { Check, ChevronLeft, ChevronRight, Crop, Download, Plus, Save, Trash2 } from "lucide-react";
import { useLayoutEffect, useRef, useState } from "react";
import { addPhotoDetection, patchBoundingBox, removePhotoDetection } from "./api.js";
import { Modal, Notice, Spin } from "./LibraryControls.jsx";
import { friendlyError, imageDownload, keepPage, pageDownload, pageImage } from "./customerApi.js";

const pin = (value) => Math.max(0, Math.min(1, value));
const rectangle = ({ x1, y1, x2, y2 }) => [{ x: x1, y: y1 }, { x: x2, y: y1 }, { x: x2, y: y2 }, { x: x1, y: y2 }];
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

export function PageCheck({ collectionId, page, firstPhoto, onClose, refresh, onKept }) {
  const [selectedId, setSelectedId] = useState(firstPhoto || page.photos.find(p => p.needs_check)?.id || page.photos[0]?.id);
  const [draft, setDraft] = useState(null);
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [ratio, setRatio] = useState(null);
  const [imageFailed, setImageFailed] = useState(false);
  const sheet = useRef(null);
  const imageRef = useRef(null);
  const [lensEnabled, setLensEnabled] = useState(true);
  const [activeCorner, setActiveCorner] = useState(0);
  const [inspectionPoint, setInspectionPoint] = useState(null);
  const selected = page.photos.find(p => p.id === selectedId) || page.photos[0];
  const canEdit = page.state === "check" || page.state === "ready";
  const canKeep = page.photos.every(photo => photo.image) && canEdit;
  const items = page.photos.map((photo, i) => ({ id: photo.id, number: i + 1,
    points: draft?.id === photo.id ? draft.points : outline(photo) }));
  if (draft?.isNew) items.push({ id: draft.id, number: items.length + 1, points: draft.points });

  function begin(add) {
    setMessage(""); setError("");
    focusCorner(0);
    setDraft(add ? { id: crypto.randomUUID(), isNew: true, points: rectangle({ x1: .27, y1: .27, x2: .73, y2: .73 }) }
      : { id: selected.id, points: outline(selected) });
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
  function move(i, x, y) {
    setDraft(current => current && ({ ...current, points: current.points.map((p, n) => n === i ? { x: pin(x), y: pin(y) } : p) }));
  }
  function drag(e, i) {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    focusCorner(i);
    const point = pointOnPage(e);
    move(i, point.x, point.y);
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
    catch (err) { setError(friendlyError(err)); }
    finally { setPending(""); }
  }
  function save() {
    perform("save", async () => {
      const xs = draft.points.map(p => p.x), ys = draft.points.map(p => p.y);
      const box = { x1: Math.min(...xs), y1: Math.min(...ys), x2: Math.max(...xs), y2: Math.max(...ys) };
      const mask = { polygon: draft.points, visible_polygon: draft.points, warp_quad: draft.points, source: "manual_quad" };
      if (draft.isNew) await addPhotoDetection(page.id, draft.id, box, mask);
      else await patchBoundingBox(draft.id, box, mask);
      await refresh(); setSelectedId(draft.id); setDraft(null); setMessage("Photo edges saved.");
    });
  }
  function remove() {
    if (!window.confirm("Remove this incorrect outline and its extracted photo? Your original page will stay in your library.")) return;
    perform("remove", async () => { await removePhotoDetection(selected.id, { incorrectOutline: true }); await refresh(); setMessage("Outline removed."); });
  }
  function approve() {
    perform("keep", async () => { await keepPage(collectionId, page); const next = await refresh(); onKept(next); });
  }
  function close() {
    if (!draft || window.confirm("Discard the unsaved edge changes?")) onClose();
  }
  return <Modal title={page.name} wide onClose={close} busy={!!pending}>
    <div className="ps-check-layout">
      <div className="ps-paper-stage">
        {imageFailed && <Notice error>This original image could not be opened.</Notice>}
        <div ref={sheet} className="ps-sheet" style={{ "--ratio": ratio || 1, visibility: ratio ? "visible" : "hidden" }}
          onPointerMove={inspect} onPointerDown={inspect} onPointerLeave={() => setInspectionPoint(null)}>
          <img ref={imageRef} src={pageImage(page.id)} alt={`Uploaded page, ${page.name}`} draggable={false}
            onLoad={e => setRatio(e.target.naturalWidth / e.target.naturalHeight)} onError={() => setImageFailed(true)} />
          {canEdit && <svg viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">
            {items.map(item => <polygon key={item.id} className={item.id === (draft?.id || selected?.id) ? "active" : ""}
              points={item.points.map(p => `${p.x * 1000},${p.y * 1000}`).join(" ")}
              onClick={() => { if (!draft && !pending) setSelectedId(item.id); }} />)}
          </svg>}
          {canEdit && !draft && items.map(item => <button key={item.id} className={`ps-photo-number ${item.id === selected?.id ? "current" : ""}`}
            style={{ left: `${item.points.reduce((sum, p) => sum + p.x, 0) * 25}%`, top: `${item.points.reduce((sum, p) => sum + p.y, 0) * 25}%` }}
            aria-label={`Select photo ${item.number}`} onClick={() => setSelectedId(item.id)}>{item.number}</button>)}
          {draft?.points.map((p, i) => <button key={i} className="ps-corner" disabled={!!pending} aria-label={`Move corner ${i + 1}`}
            style={{ left: `${p.x * 100}%`, top: `${p.y * 100}%` }} onKeyDown={e => nudge(e, i)}
            onFocus={() => focusCorner(i)} onPointerEnter={() => focusCorner(i)}
            onPointerDown={e => { focusCorner(i); e.currentTarget.setPointerCapture(e.pointerId); }} onPointerMove={e => drag(e, i)}
            onPointerUp={e => { if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId); }}>{i + 1}</button>)}
        </div>
        {draft && lensEnabled && ratio && <PageLens imageRef={imageRef} point={inspectionPoint || draft.points[activeCorner]} />}
      </div>
      <aside className="ps-check-tools">
        <h3>{draft ? (draft.isNew ? "Mark a photo" : "Adjust the edges") : page.state === "check" ? "Check this page" : canEdit ? "Photos on this page" : "Original page"}</h3>
        <p>{draft ? "Move the four corners to the edges of the photo. You can drag them or use the arrow keys." :
          page.edits_to_confirm && canKeep ? "Check that every photo has an outline and each outline follows its edges. Then confirm the page below." :
          page.reason || (canEdit ? "You can adjust an outline or mark a photo we missed." : "This is the image you uploaded.")}</p>
        {canEdit && !draft && <>
          {selected && <><label className="ps-field">Selected photo<select value={selected.id} onChange={e => { setSelectedId(e.target.value); setMessage(""); }}>
            {page.photos.map((p, i) => <option key={p.id} value={p.id}>Photo {i + 1}{!p.image ? " · adjust edges" : p.needs_check && page.state === "check" ? " · check edges" : ""}</option>)}</select></label>
            <button className="ps-btn" disabled={!!pending || !ratio} onClick={() => begin(false)}><Crop />Adjust edges</button>
            <button className="ps-link" onClick={remove} disabled={!!pending}><Trash2 />Remove wrong outline</button></>}
          <button className="ps-btn" disabled={!!pending || !ratio} onClick={() => begin(true)}><Plus />Mark a missed photo</button>
        </>}
        {draft && <><label className="ps-switch"><input type="checkbox" checked={lensEnabled}
          onChange={e => setLensEnabled(e.target.checked)} />Magnifying lens (3×)</label>
          <button className="ps-link" disabled={!!pending} onClick={() => { setDraft(null); setError(""); }}>Cancel edit</button></>}
      </aside>
    </div>
    <Notice error>{error}</Notice><Notice>{message}</Notice>
    <div className="ps-dialog-foot"><a className="ps-btn" href={pageDownload(page.id)} download><Download />Original page</a>
      {draft ? <button className="ps-btn ps-primary" disabled={!!pending || !ratio} onClick={save}>{pending ? <Spin /> : <Save />}{pending ? "Saving photo…" : "Save edges"}</button> :
        page.state === "check" || (canEdit && page.edits_to_confirm) ? <button className="ps-btn ps-primary" disabled={!canKeep || !!pending || !ratio} onClick={approve}>{pending ? <Spin /> : <Check />}
          {page.photos.length ? (page.edits_to_confirm ? "Confirm whole page" : "Looks good") : "Keep page without photos"}</button> :
        <button className="ps-btn ps-primary" disabled={!!pending} onClick={close}>Done</button>}</div>
  </Modal>;
}
