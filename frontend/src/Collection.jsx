import { OpeningLoader } from "./TabLoader.jsx";
import { ArrowLeft, BookOpen, Check, ChevronRight, CircleAlert, Clock3, Download, FileImage, Images, ScanLine, Trash2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { removePhotoDetection, uploadFiles } from "./api.js";
import { archiveDownload, deletePage, friendlyError, getCollection, imageDownload, pageDownload, pageImage, startScan, thumbnail } from "./customerApi.js";
import { countLabel, Modal, Notice, Spin, UploadArea, UploadButton } from "./LibraryControls.jsx";
import { PageCheck, PhotoViewer } from "./PageCheck.jsx";

const states = { uploaded: "Ready to scan", queued: "In line", processing: "Scanning", check: "Check outlines", ready: "Ready", failed: "Scan interrupted" };
const activePage = p => p.state === "queued" || p.state === "processing";

function Progress({ pages, starting }) {
  const current = pages.find(p => p.state === "processing") || pages.find(activePage);
  const done = pages.filter(p => ["ready", "check", "failed"].includes(p.state)).length;
  return <section className="ps-progress" aria-label="Scan progress">
    <div className="ps-scanning-image">{current ? <img src={thumbnail(pageImage(current.id))} alt="" /> : <ScanLine />}<i /></div>
    <div className="ps-progress-copy"><h2>{starting ? "Starting your scan…" : "Scanning your pages…"}</h2>
      <p role="status">{done} of {countLabel(pages.length, "page")} processed{current?.state === "processing" ? ` · ${current.name}` : ""}</p>
      <progress value={done} max={pages.length || 1} aria-label="Pages processed" />
      <small>You can leave this screen and come back while the scan runs.</small></div>
  </section>;
}

export default function Collection({ id, section, libraryItem, onLibraryChange }) {
  const [data, setData] = useState(null);
  const [tab, setTab] = useState(section === "gallery" ? "photos" : "pages");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [viewer, setViewer] = useState(null);
  const [removal, setRemoval] = useState(null);
  const [selection, setSelection] = useState(null);
  const alive = useRef(true);
  const requestNumber = useRef(0);
  const previousActive = useRef(false);
  const refresh = useCallback(async () => {
    const serial = ++requestNumber.current;
    const next = await getCollection(id);
    if (alive.current && serial === requestNumber.current) setData(next);
    return next;
  }, [id]);
  useEffect(() => {
    alive.current = true;
    refresh().catch(err => { if (alive.current) setError(friendlyError(err)); });
    return () => { alive.current = false; ++requestNumber.current; };
  }, [refresh, libraryItem]);
  const pages = data?.pages || [];
  const active = pages.some(activePage);
  const waiting = pages.filter(p => p.state === "uploaded" || p.state === "failed");
  const checks = pages.filter(p => p.state === "check");
  const failed = pages.filter(p => p.state === "failed");
  const photos = pages.flatMap(page => page.photos.map((photo, i) => ({ ...photo, page, number: i + 1 })).filter(photo => photo.image));
  const selected = selection && photos.filter(photo => selection.has(photo.id));
  function togglePhoto(id) {
    setSelection(current => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
  }

  useEffect(() => {
    if (previousActive.current && !active) onLibraryChange();
    previousActive.current = active;
    if (!active) return;
    let stopped = false, timer;
    async function poll() {
      try { await refresh(); if (!stopped) setError(""); }
      catch (err) { if (!stopped) setError(friendlyError(err)); }
      if (!stopped) timer = window.setTimeout(poll, 1800);
    }
    timer = window.setTimeout(poll, 900);
    return () => { stopped = true; window.clearTimeout(timer); };
  }, [active, refresh, onLibraryChange]);

  async function mutate(action, work, success) {
    if (busy) return;
    setBusy(action); setError(""); setNotice("");
    try {
      await work(); const next = await refresh(); onLibraryChange();
      if (success) setNotice(typeof success === "function" ? success(next) : success);
    } catch (err) { setError(friendlyError(err)); }
    finally { setBusy(""); }
  }
  function upload(files) {
    return mutate("upload", () => uploadFiles(id, files, { analyze: false }), next => {
      const added = next.pages.length - pages.length;
      return added ? `${countLabel(added, "page")} added. Scan when you’re ready.` : "These pages are already in this collection.";
    });
  }
  function remove() {
    const { page, photo } = removal;
    return mutate("delete", async () => {
      if (photo) await removePhotoDetection(photo.id);
      else await deletePage(id, page.id);
      setRemoval(null);
    }, photo ? "Photo removed." : "Uploaded page removed.");
  }
  function openPage(page, photoId) { setViewer({ type: "page", id: page.id, photoId }); }
  function afterCheck(next) {
    const following = next.pages.find(p => p.state === "check");
    if (following) openPage(following);
    else { setViewer(null); setNotice("All pages checked."); }
  }
  const viewerPage = pages.find(p => p.id === viewer?.id);
  const photoIndex = photos.findIndex(p => p.id === viewer?.id);
  const parent = section === "gallery" ? "Gallery" : data?.kind === "scan" ? "Scan history" : "Albums";
  const parentHash = section === "gallery" ? "gallery" : data?.kind === "scan" ? "history" : "albums";
  return <div className="ps-content">
    <a className="ps-back" href={`#/${parentHash}`}><ArrowLeft />{parent}</a>
    <Notice error>{error}</Notice>
    {!data ? (error ? <div className="ps-empty"><button className="ps-btn" onClick={() => { setError(""); refresh().catch(e => setError(friendlyError(e))); }}>Try again</button></div> : <OpeningLoader>Opening your pages…</OpeningLoader>) : <>
      <header className="ps-heading"><div><h1>{data.name}</h1><p>{countLabel(pages.length, "uploaded page")}<span className="ps-dot">·</span>{countLabel(photos.length, "extracted photo")}</p></div>
        <div className="ps-actions">{!!pages.length && <UploadButton onFiles={upload} busy={busy === "upload"} disabled={!!busy} />}
          {!!waiting.length && <button className="ps-btn ps-primary" disabled={!!busy || active}
            onClick={() => mutate("scan", () => startScan(id))}>{busy === "scan" ? <Spin /> : <ScanLine />}
            {busy === "scan" ? "Starting…" : waiting.every(p => p.state === "failed") ? "Retry scan" : `Scan ${countLabel(waiting.length, "page")}`}</button>}</div>
      </header>
      <Notice>{notice}</Notice>
      {(active || busy === "scan") && <Progress pages={pages} starting={busy === "scan"} />}
      {!active && !!failed.length && <div className="ps-check-call"><CircleAlert /><div><h3>{countLabel(failed.length, "page")} couldn’t be scanned</h3>
        <p>Your originals are saved. You can retry the scan or upload a clearer image.</p></div></div>}
      {!!checks.length && <div className="ps-check-call"><ScanLine /><div><h3>{countLabel(checks.length, "page")} to check</h3>
        <p>Take a look at the photo edges on {checks.length === 1 ? "this page" : "these pages"}.</p></div>
        <button className="ps-btn" onClick={() => openPage(checks[0])}>Check {checks.length === 1 ? "page" : "pages"}<ChevronRight /></button></div>}
      {!active && pages.length > 0 && pages.every(p => p.state === "ready") && <div className="ps-ready" role="status"><Check />{photos.length ? "Your photos are ready to download." : "Your original pages are saved."}</div>}
      {!pages.length ? <UploadArea onFiles={upload} busy={busy === "upload"} /> : <>
        <div className="ps-collection-bar"><div className="ps-tabs" role="group" aria-label="Collection view">
          <button aria-pressed={tab === "pages"} onClick={() => { setTab("pages"); setSelection(null); }}><BookOpen />Uploaded pages <span>{pages.length}</span></button>
          <button aria-pressed={tab === "photos"} onClick={() => setTab("photos")}><Images />Photos <span>{photos.length}</span></button></div>
          <div className="ps-actions">{tab === "photos" && photos.length > 1 &&
            <button className="ps-btn" onClick={() => setSelection(selection ? null : new Set())}>{selection ? "Cancel selection" : "Select photos"}</button>}
            {selected ? <form method="post" action={archiveDownload(id, "photos")}>
              {selected.map(p => <input key={p.id} type="hidden" name="photo_ids" value={p.id} />)}
              <button className="ps-btn ps-primary" disabled={!selected.length}><Download />Download selected ({selected.length})</button></form> :
              (tab === "pages" || photos.length > 0) && <a className="ps-btn" href={archiveDownload(id, tab)} download><Download />{tab === "photos" && active ? "Download available photos" : `Download all ${tab}`}</a>}</div>
        </div>
        {tab === "pages" ? <div className="ps-page-list">{pages.map((p, i) => <article className="ps-page-row" key={p.id}>
          <button className="ps-page-open" onClick={() => openPage(p)} aria-label={`Open ${p.name}`}>
            <img loading="lazy" src={thumbnail(pageImage(p.id))} alt="" /><span><strong>{p.name}</strong><small>Page {i + 1}{p.photos.length > 0 && ` · ${countLabel(p.photos.length, "photo")}`}</small></span></button>
          <span className={`ps-state is-${p.state}`}>{p.state === "processing" ? <Spin /> : p.state === "ready" ? <Check /> : p.state === "queued" ? <Clock3 /> : null}{states[p.state]}</span>
          <div className="ps-actions"><a className="ps-icon" title={`Download ${p.name}`} aria-label={`Download ${p.name}`} href={pageDownload(p.id)} download><Download /></a>
            <button className="ps-icon" aria-label={`Delete ${p.name}`} title="Delete page" disabled={!!busy || activePage(p)} onClick={() => setRemoval({ page: p })}><Trash2 /></button></div>
        </article>)}</div> :
          photos.length ? <div className="ps-photo-grid">{photos.map((photo, i) => <article key={photo.id} className="ps-print">
            <button className="ps-print-image" aria-pressed={selection ? selection.has(photo.id) : undefined}
              onClick={() => selection ? togglePhoto(photo.id) : setViewer({ type: "photo", id: photo.id })}
              aria-label={`${selection ? "Select" : "Open"} photo ${i + 1}`}><img loading="lazy" src={thumbnail(photo.image)} alt={`Photo ${photo.number} from ${photo.page.name}`} />
              {selection && <span className="ps-pick">{selection.has(photo.id) && <Check />}</span>}</button>
            <div className="ps-print-caption"><span><strong>Photo {photo.number}</strong><small>{photo.page.name}</small></span><div className="ps-actions">
              <a className="ps-icon" href={imageDownload(photo.image)} download aria-label={`Download photo ${i + 1}`} title="Download photo"><Download /></a>
              <button className="ps-icon" disabled={!!busy || !!selection || activePage(photo.page)} aria-label={`Delete photo ${i + 1}`} title="Delete photo"
                onClick={() => setRemoval({ page: photo.page, photo })}><Trash2 /></button></div></div>
          </article>)}</div> : <div className="ps-empty"><FileImage /><div><h3>{active ? "Your photos will appear here as the scan runs" : "No extracted photos yet"}</h3>
            <p>{checks.length ? "Open the page check to mark a photo we missed." : "Scan your uploaded pages to find individual photos."}</p></div></div>}
      </>}
    </>}
    {viewer?.type === "page" && viewerPage && <PageCheck key={viewerPage.id} collectionId={id} page={viewerPage} firstPhoto={viewer.photoId}
      refresh={async () => { const next = await refresh(); onLibraryChange(); return next; }} onKept={afterCheck} onClose={() => setViewer(null)} />}
    {viewer?.type === "photo" && photoIndex >= 0 && <PhotoViewer initial={photoIndex} photos={photos} onClose={() => setViewer(null)} onEdit={photo => openPage(photo.page, photo.id)} />}
    {removal && <Modal title={removal.photo ? "Delete this photo?" : "Delete this uploaded page?"} onClose={() => setRemoval(null)} busy={!!busy}>
      <div className="ps-form"><p>{removal.photo ? `The extracted photo will be removed. The original page “${removal.page.name}” will stay in your library.` :
        `“${removal.page.name}” and its extracted photos will be removed from this library.`}</p>
        <Notice error>{error}</Notice><div className="ps-actions"><button className="ps-btn" disabled={!!busy} onClick={() => setRemoval(null)}>Cancel</button>
          <button className="ps-btn ps-danger" disabled={!!busy} onClick={remove}>{busy ? <Spin /> : <Trash2 />}{removal.photo ? "Delete photo" : "Delete page"}</button></div></div></Modal>}
  </div>;
}
