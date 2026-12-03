import { Aperture, ArrowRight, BookOpen, Check, CircleAlert, ImagePlus, Plus, Upload, X } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import { createAlbum, scanImageAccept } from "./api.js";
import { friendlyError, pageImage, thumbnail } from "./customerApi.js";

export function Brand() {
  return <span className="ps-brand"><span className="ps-mark"><Aperture aria-hidden="true" /></span>PhoSca</span>;
}

export function Notice({ children, error = false }) {
  if (!children) return null;
  const Icon = error ? CircleAlert : Check;
  return <div className={`ps-notice ${error ? "is-error" : ""}`} role={error ? "alert" : "status"}><Icon size={18} />{children}</div>;
}

export function Spin({ size = 18 }) {
  return <span className="ps-busy-mark" aria-hidden="true"><Aperture size={size} /><span className="ps-loader-sweep"><Aperture size={size} /></span></span>;
}

export const countLabel = (n, noun) => `${n} ${noun}${n === 1 ? "" : "s"}`;

export function Modal({ title, onClose, children, wide = false, busy = false }) {
  const ref = useRef(null);
  const id = useId();
  useEffect(() => {
    const dialog = ref.current;
    const overflow = document.body.style.overflow;
    dialog.showModal();
    document.body.style.overflow = "hidden";
    return () => { dialog.close(); document.body.style.overflow = overflow; };
  }, []);
  return <dialog ref={ref} className={`ps-dialog ${wide ? "ps-wide" : ""}`} aria-labelledby={id}
    onCancel={(e) => { e.preventDefault(); if (!busy) onClose(); }}>
    <div className="ps-dialog-head"><h2 id={id}>{title}</h2>
      <button type="button" className="ps-icon" aria-label="Close" onClick={onClose} disabled={busy}><X /></button></div>
    {children}
  </dialog>;
}

export function NewAlbum({ onClose, onCreated }) {
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function submit(e) {
    e.preventDefault();
    if (!name.trim() || busy) return;
    setBusy(true); setError("");
    try { const album = await createAlbum({ name: name.trim() }); onCreated(album.id); }
    catch (err) { setError(friendlyError(err)); setBusy(false); }
  }
  return <Modal title="New album" onClose={onClose} busy={busy}><form className="ps-form" onSubmit={submit}>
    <label>Album name<input autoFocus value={name} maxLength={255} required placeholder="e.g. Summer by the lake"
      onChange={(e) => setName(e.target.value)} /></label>
    <Notice error>{error}</Notice><div className="ps-actions"><button type="button" className="ps-btn" onClick={onClose} disabled={busy}>Cancel</button>
      <button className="ps-btn ps-primary" disabled={busy || !name.trim()}>{busy ? <Spin /> : <Plus />}Create album</button></div>
  </form></Modal>;
}

export function UploadButton({ children = "Add pages", onFiles, busy, disabled, primary = false, icon: Icon = Upload, busyLabel = "Uploading…" }) {
  const ref = useRef(null);
  return <><input ref={ref} hidden type="file" multiple accept={scanImageAccept} aria-label={children}
    onChange={(e) => { const files = Array.from(e.target.files); e.target.value = ""; if (files.length) onFiles(files); }} />
    <button className={`ps-btn ${primary ? "ps-primary" : ""}`} type="button" disabled={disabled || busy} onClick={() => ref.current.click()}>
      {busy ? <Spin /> : <Icon />}{busy ? busyLabel : children}</button></>;
}

export function UploadArea({ quick = false, onFiles, busy }) {
  const [drag, setDrag] = useState(false);
  return <div className={`ps-drop ${quick ? "ps-quick" : ""} ${drag ? "is-dragging" : ""}`}
    onDragOver={(e) => { e.preventDefault(); if (!busy) setDrag(true); }}
    onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setDrag(false); }}
    onDrop={(e) => { e.preventDefault(); setDrag(false); if (!busy && e.dataTransfer.files.length) onFiles(Array.from(e.dataTransfer.files)); }}>
    <div className="ps-drop-copy"><ImagePlus className="ps-upload-icon" aria-hidden="true" />
      <h2>{quick ? "Start a quick scan" : "Add your first pages"}</h2>
      <p>{quick ? "Drop images here to scan without an album. You can return to them in Scan history." : "Drop photos of your album pages here, then scan them together."}</p>
      <div className="ps-upload-row"><UploadButton onFiles={onFiles} busy={busy} primary>Choose images</UploadButton></div>
    </div>{quick && <img className="ps-quick-art" src="/album-still-life.webp" alt="" />}</div>;
}

export function AlbumGrid({ items, onOpen, empty, onCreate, gallery = false }) {
  if (!items.length) return <div className="ps-empty"><BookOpen aria-hidden="true" /><div><h3>{empty || "Your albums will appear here"}</h3>
    {onCreate && <p>Keep pages from the same book or occasion together.</p>}</div>
    {onCreate && <button className="ps-btn" onClick={onCreate}><Plus />New album</button>}</div>;
  return <div className={`ps-album-grid ${gallery ? "ps-gallery-groups" : ""}`}>{items.map((item) => <button type="button" className="ps-album-card" key={item.id} onClick={() => onOpen(item)}>
    <span className="ps-album-cover">{item.cover_page ? <img loading="lazy"
      src={thumbnail(gallery && item.cover_photo ? `/api/v1/photos/${item.cover_photo}/image` : pageImage(item.cover_page))} alt="" /> : <BookOpen size={38} strokeWidth={1.3} />}</span>
    <span className="ps-album-meta"><strong>{item.name}</strong>
      <small>{countLabel(gallery ? item.photo_count : item.page_count, gallery ? "photo" : "page")}</small></span>
    <ArrowRight size={18} aria-hidden="true" />
  </button>)}</div>;
}
