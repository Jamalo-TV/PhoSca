import {
  ArrowLeft, ArrowRight, Check, ChevronLeft, ChevronRight, ClipboardCheck, Download, FileImage,
  FolderOpen, Image, Images, Plus, RotateCw, ScanLine, Search, Settings2, SquarePlus,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { createAlbum, listAlbums, uploadFiles } from "./api.js";
import {
  createDesktopOrder, exportDesktopPhotos, getCollection, getDesktopFolders, pageImage, productionArchive,
  saveDesktopFolders, startScan, thumbnail,
} from "./customerApi.js";
import { Notice, Spin, UploadButton } from "./LibraryControls.jsx";
import { PageCheck } from "./PageCheck.jsx";
import { enterpriseError, exportPhotosByStatus, isScanning, needsReview, orderCardState } from "./enterpriseState.js";
import enterpriseMark from "./enterprise-mark.png";
import "./customer.css";
import "./enterprise-fonts.css";
import "./enterprise.css";

const statuses = {
  uploaded: "Wartet auf Start", queued: "In Warteschlange", processing: "Wird verarbeitet",
  check: "Prüfung erforderlich", ready: "Bereit", failed: "Fehlgeschlagen",
};
const pageStatus = (page, automatic) => automatic && page.state === "uploaded"
  ? "Wartet auf Auto-Scan" : statuses[page.state];
const orderStatuses = {
  empty: "Wartet auf Seiten", pending: "Offen", processing: "In Bearbeitung",
  check: "Prüfung erforderlich", completed: "Verarbeitet", failed: "Fehler",
};
const count = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const currentOrder = () => /^[a-f\d-]{36}$/i.test(location.hash.slice(1)) ? location.hash.slice(1) : null;
const desktop = window.phoscaDesktop && window.chrome?.webview;

function newWindow() {
  if (desktop) desktop.postMessage("new-window");
  else window.open("/enterprise", "_blank", "noopener");
}

function NewWindowButton() {
  return <button className="ps-btn" type="button" onClick={newWindow} aria-keyshortcuts={desktop ? "Control+N" : undefined}>
    <SquarePlus />Neues Fenster</button>;
}

function FolderFields({ folders, busy }) {
  const [input, setInput] = useState(folders?.input_directory || "");
  const [output, setOutput] = useState(folders?.output_directory || "");
  const [automatic, setAutomatic] = useState(folders?.auto_scan || false);
  const [picking, setPicking] = useState(null);
  useEffect(() => {
    if (!picking) return;
    function picked(event) {
      if (typeof event.data === "string" && event.data) picking.setValue(event.data);
      setPicking(null);
    }
    desktop.addEventListener("message", picked);
    desktop.postMessage("select-folder");
    return () => desktop.removeEventListener("message", picked);
  }, [picking]);

  return <fieldset className="pp-folders" disabled={busy}>
    <div className="pp-folder-fields">
      <div className="pp-folder-field"><label>Eingangsordner<input name="input_directory" spellCheck="false"
        value={input} onChange={event => setInput(event.target.value)} placeholder="Ordner mit den eingescannten Seiten" maxLength={512} /></label>
        <button type="button" className="ps-btn" aria-label="Eingangsordner wählen"
          disabled={!!picking} onClick={() => setPicking({ setValue: setInput })}><FolderOpen />Wählen</button></div>
      <div className="pp-folder-field"><label>Zielordner für Fotos<input name="output_directory" spellCheck="false"
        value={output} onChange={event => setOutput(event.target.value)} placeholder="Wie Eingangsordner" maxLength={512} /></label>
        <button type="button" className="ps-btn" aria-label="Zielordner wählen"
          disabled={!!picking} onClick={() => setPicking({ setValue: setOutput })}><FolderOpen />Wählen</button></div>
    </div>
    <div className="pp-auto-scan"><label className="ps-switch"><input name="auto_scan" type="checkbox" role="switch" checked={automatic}
      onChange={event => setAutomatic(event.target.checked)} />Neue Seiten automatisch scannen</label>
      <small>{automatic ? "PhoSca startet die Verarbeitung, sobald eine neue Bilddatei vollständig im Eingangsordner liegt." :
        "Neue Seiten erscheinen im Auftrag. Du startest die Verarbeitung über „Seiten scannen“."}</small></div>
  </fieldset>;
}

function readFolders(fields) {
  return {
    input_directory: fields.get("input_directory")?.trim() || null,
    output_directory: fields.get("output_directory")?.trim() || null,
    auto_scan: fields.has("auto_scan"),
  };
}

function FolderSettings({ folders, busy, onSave, onCancel, name }) {
  return <form className="pp-form ps-form" onSubmit={event => {
    event.preventDefault();
    onSave(readFolders(new FormData(event.currentTarget)));
  }}>
    <h2>{name ? `Einstellungen für ${name}` : "Auftragseinstellungen"}</h2>
    <FolderFields folders={folders} busy={busy} />
    <div className="ps-actions pp-form-actions"><button className="ps-btn ps-primary" disabled={busy}>{busy && <Spin />}Einstellungen speichern</button>
      <button type="button" className="ps-btn" disabled={busy} onClick={onCancel}>Schließen</button></div>
  </form>;
}

function Orders({ onReady }) {
  const [orders, setOrders] = useState(null);
  const [query, setQuery] = useState("");
  const [creating, setCreating] = useState(false);
  const [settings, setSettings] = useState(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const createButton = useRef(null);
  const load = useCallback(() => {
    listAlbums({ production: true }).then(setOrders).catch(err => setError(enterpriseError(err))).finally(onReady);
  }, [onReady]);
  useEffect(() => {
    load();
    window.addEventListener("focus", load);
    return () => window.removeEventListener("focus", load);
  }, [load]);
  const term = query.trim().toLocaleLowerCase("de");
  const number = term.replace(/^auftrag\s+(?=\d+$)/, "");
  const filtered = orders?.filter(order => order.name.toLocaleLowerCase("de").includes(term) || order.order_number.includes(number));

  async function submit(event) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    const name = fields.get("name").trim();
    if (saving || !name) return;
    setSaving(true); setError("");
    try {
      const values = { name, order_number: fields.get("number"), description: fields.get("notes").trim() || null };
      const order = desktop ? await createDesktopOrder({ ...values, ...readFolders(fields) }) : await createAlbum(values);
      location.hash = order.id;
    } catch (err) { setError(enterpriseError(err)); setSaving(false); }
  }

  async function openSettings(order) {
    setSaving(true); setCreating(false); setError("");
    try { setSettings({ order, folders: await getDesktopFolders(order.id) }); }
    catch (err) { setError(enterpriseError(err)); }
    finally { setSaving(false); }
  }

  async function saveSettings(values) {
    setSaving(true); setError("");
    try { await saveDesktopFolders(settings.order.id, values); setSettings(null); load(); }
    catch (err) { setError(enterpriseError(err)); }
    finally { setSaving(false); }
  }

  function cancelCreate() {
    setCreating(false);
    setError("");
    requestAnimationFrame(() => createButton.current?.focus());
  }

  if (creating) return <main className="pp-main pp-create">
    <button className="ps-back" type="button" disabled={saving} onClick={cancelCreate}><ArrowLeft />Alle Aufträge</button>
    <header className="pp-heading"><h1>Neuer Auftrag</h1></header>
    <Notice error>{error}</Notice>
    <form className="pp-new-form ps-form" onSubmit={submit}>
      <section className="pp-form ps-form" aria-labelledby="pp-order-data">
        <h2 id="pp-order-data">Auftragsdaten</h2>
        <div className="pp-order-fields">
          <label>Auftragsnummer<input autoFocus name="number" required pattern="[0-9]{1,12}" maxLength={12} inputMode="numeric" placeholder="0247" /></label>
          <label>Auftragsname<input name="name" required maxLength={255} placeholder="Familienalbum Müller" /></label>
        </div>
        <label>Notizen <small>(optional)</small><textarea name="notes" rows={3} maxLength={10000} /></label>
      </section>
      {desktop && <section className="pp-form ps-form" aria-labelledby="pp-scan-settings">
        <h2 id="pp-scan-settings">Ordner und Scan-Verhalten</h2>
        <FolderFields busy={saving} />
      </section>}
      <div className="ps-actions pp-form-actions">
        <button type="button" className="ps-btn" disabled={saving} onClick={cancelCreate}>Abbrechen</button>
        <button className="ps-btn ps-primary" disabled={saving}>{saving ? <Spin /> : <Plus />}Auftrag anlegen</button>
      </div>
    </form>
  </main>;

  return <main className="pp-main pp-orders">
    <header className="pp-heading">
      <div><h1>Aufträge</h1><p>Verwalte deine Scan-Aufträge und prüfe die erkannten Fotos.</p></div>
      <div className="ps-actions">
        {desktop && <NewWindowButton />}
        <button className="ps-btn ps-primary" ref={createButton} disabled={saving}
          onClick={() => { setCreating(true); setSettings(null); setError(""); window.scrollTo(0, 0); }}><Plus />Neuer Auftrag</button>
      </div>
    </header>
    <Notice error>{error}</Notice>
    {settings && <FolderSettings key={settings.order.id} name={settings.order.name} folders={settings.folders} busy={saving}
      onSave={saveSettings} onCancel={() => { setSettings(null); setError(""); }} />}
    <label className="pp-search"><Search aria-hidden="true" /><input type="search" aria-label="Aufträge suchen"
      placeholder="Auftragsname oder Nummer" value={query} onChange={event => setQuery(event.target.value)} /></label>
    {!!filtered?.length && <ul className="pp-order-list" aria-label="Gespeicherte Aufträge">
      {filtered.map(order => {
        const state = orderCardState(order);
        return <li key={order.id}><a href={`#${order.id}`}>
          <span className="pp-order-number">Auftrag {order.order_number}</span>
          <h2>{order.name}</h2>
          <span className={`pp-chip is-${state}`}>{orderStatuses[state]}</span>
          <small className="pp-card-meta">
            <span><FileImage aria-hidden="true" />{count(order.total_pages, "Seite", "Seiten")}</span>
            <span><Images aria-hidden="true" />{count(order.photos_extracted, "Foto", "Fotos")}</span>
          </small>
          <span className="pp-card-open">Öffnen <ArrowRight aria-hidden="true" /></span>
        </a>
          {desktop && <button className="ps-icon" type="button" disabled={saving} title={`Einstellungen für ${order.name}`}
            aria-label={`Einstellungen für ${order.name}`} onClick={() => openSettings(order)}><Settings2 /></button>}
        </li>;
      })}
    </ul>}
    {orders && !filtered.length && <div className="pp-empty"><FileImage aria-hidden="true" /><p>{query.trim() ?
      "Keine Aufträge gefunden." : "Hier erscheinen deine Aufträge mit ihren Scans und Fotos."}</p></div>}
    {!orders && (error ? <button className="ps-btn" onClick={() => { setError(""); load(); }}>Erneut laden</button> :
      <p role="status">Aufträge werden geladen…</p>)}
  </main>;
}

function OrderOverview({ pages, photoCount, folders, inputAction, onOpen }) {
  const working = pages.filter(isScanning).length;
  return <div className="pp-overview">
    <section className="pp-board" aria-labelledby="pp-input"><header>
      <h2 id="pp-input"><FileImage aria-hidden="true" />Eingang</h2>
      <span className="pp-count">{count(pages.length, "Seite", "Seiten")}</span></header>
      {!!working && <p className="pp-scan-status" role="status"><Spin />{count(working, "Seite wird verarbeitet", "Seiten werden verarbeitet")}</p>}
      {pages.length ? <ul className="pp-grid pp-page-grid">{pages.map(page => <li key={page.id}>
        <button type="button" className={`pp-tile is-${page.state}`} onClick={() => onOpen(page)} aria-label={`Seite ${page.number} · ${pageStatus(page, folders?.auto_scan)}`}>
          <span className="pp-thumb"><img loading="lazy" src={thumbnail(pageImage(page.id))} alt="" />
            {page.state === "processing" && <span className="pp-sweep" aria-hidden="true" />}</span>
          <strong>Seite {page.number}</strong><small>{pageStatus(page, folders?.auto_scan)}</small>
        </button></li>)}</ul> : <div className="pp-board-empty pp-input-empty">
        <FileImage aria-hidden="true" />
        <h3>Noch keine Seiten</h3>
        <p>{desktop ? folders?.input_directory ? "Lege gescannte Albumseiten im Eingangsordner ab."
          : "Wähle in den Einstellungen einen Eingangsordner." : "Importiere gescannte Albumseiten, um die Fotoerkennung zu starten."}</p>
        {inputAction}
      </div>}
      {pages.length > 0 && inputAction && <div className="pp-board-action">{inputAction}</div>}
    </section>
    <section className="pp-board" aria-labelledby="pp-output"><header>
      <h2 id="pp-output"><Images aria-hidden="true" />Erkannte Fotos</h2>
      <span className="pp-count">{count(photoCount, "Foto", "Fotos")}</span></header>
      {photoCount > 0 ? <ul className="pp-grid pp-photo-grid">{pages.flatMap(page => page.photos.map(photo =>
        <li key={photo.id}><button type="button" className={`pp-tile ${page.state === "check" && photo.needs_check ? "is-check" : ""}`}
          onClick={() => onOpen(page, photo.id)} aria-label={`Seite ${page.number}, Foto ${photo.number}`}>
          <span className="pp-thumb">{photo.image ? <img loading="lazy" src={thumbnail(photo.image)} alt="" /> : <Image aria-hidden="true" />}</span>
          <strong>Foto {photo.number}</strong><small>Seite {page.number}{page.state === "check" && photo.needs_check ? " · Prüfen" : ""}</small>
        </button></li>))}</ul> : <div className="pp-board-empty">
        <Images aria-hidden="true" />
        <h3>Noch keine Fotos erkannt</h3>
        <p>Hier erscheinen die Einzelfotos, sobald die Seiten verarbeitet sind.</p>
      </div>}
    </section>
  </div>;
}

function Order({ id, onReady }) {
  const [order, setOrder] = useState(null);
  const [view, setView] = useState(null);
  const [cropHistories, setCropHistories] = useState({});
  const [editing, setEditing] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [showExport, setShowExport] = useState(false);
  const [exportFormat, setExportFormat] = useState("jpg");
  const [exportScope, setExportScope] = useState("ready");
  const [markedPhotos, setMarkedPhotos] = useState(() => new Set());
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [loadError, setLoadError] = useState("");
  const [notice, setNotice] = useState("");
  const sequence = useRef(0);
  const reviewHead = useRef(null);
  const refresh = useCallback(async () => {
    const request = ++sequence.current;
    const [data, folders] = await Promise.all([getCollection(id), desktop ? getDesktopFolders(id) : null]);
    if (!data.order_number) throw new Error("Auftrag nicht gefunden.");
    if (sequence.current === request) setOrder({ ...data, folders });
    return data;
  }, [id]);
  useEffect(() => {
    let current = true;
    let timer;
    async function poll() {
      try { await refresh(); if (current) setLoadError(""); }
      catch (err) { if (current) setLoadError(enterpriseError(err)); }
      if (current) {
        onReady?.();
        timer = setTimeout(poll, 1500);
      }
    }
    poll();
    return () => { current = false; ++sequence.current; clearTimeout(timer); };
  }, [refresh, onReady]);

  const pages = order?.pages || [];
  const photoCount = pages.reduce((total, page) => total + page.photos.length, 0);
  const page = pages.find(item => item.id === view?.pageId);
  const viewIds = view?.ids?.filter(id => pages.some(item => item.id === id)) || pages.map(item => item.id);
  const viewIndex = viewIds.indexOf(page?.id);
  const hasNext = viewIndex + 1 < viewIds.length;
  const active = pages.some(isScanning);
  const pending = pages.filter(item => item.state === "uploaded").length;
  const flagged = pages.filter(needsReview);
  const folders = order?.folders;
  const target = folders?.output_directory || folders?.input_directory;
  const available = exportPhotosByStatus(pages);
  const canExport = available.all.length > 0 && (!desktop || !!target);
  const individualExport = exportScope === "selected";
  const exportPhotoIds = individualExport ? available.all.filter(photo => markedPhotos.has(photo.id)).map(photo => photo.id) : [];
  const missingPhotos = individualExport && exportPhotoIds.length !== markedPhotos.size;
  const exportDisabled = !!busy || editing || (individualExport ? !exportPhotoIds.length || missingPhotos : !available[exportScope].length);
  const exportWorking = busy === "export" || (!canExport && (busy === "scan" || active));

  async function run(action, work) {
    if (busy || editing) return;
    setBusy(action); setError(""); setNotice("");
    try { await work(); await refresh(); setLoadError(""); }
    catch (err) { setError(enterpriseError(err)); }
    finally { setBusy(""); }
  }

  function openPages(items, mode, photoId, pageId = items[0]?.id) {
    if (editing || !items.length) return;
    setView({ ids: mode ? items.map(item => item.id) : null, pageId, mode, photoId });
    setNotice("");
  }

  function step(direction) {
    const pageId = viewIds[viewIndex + direction];
    if (!pageId) return;
    setView(current => ({ ...current, pageId, photoId: null }));
    setNotice("");
  }

  function onKept() {
    setEditing(false);
    if (hasNext) step(1);
    else if (view.mode) {
      setView(null);
      setNotice("Prüfrunde beendet.");
    } else setNotice("Seite freigegeben.");
  }
  useEffect(() => { if (page?.id) reviewHead.current?.focus(); }, [page?.id]);

  function exportPhotos() {
    run("export", async () => {
      const result = await exportDesktopPhotos(id, exportFormat, exportScope, individualExport ? exportPhotoIds : undefined);
      setShowExport(false);
      setNotice(result.written ? `${count(result.written, "Foto gespeichert", "Fotos gespeichert")} · ${result.folder}`
        : "Die ausgewählten Fotos sind bereits im Zielordner vorhanden.");
    });
  }

  function toggleMarkedPhoto(id) {
    setMarkedPhotos(current => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  const exportLabel = busy === "export" ? "Fotos werden exportiert" : exportWorking ? "Verarbeitung läuft" : "Fotos exportieren";
  const importAction = !desktop && <UploadButton primary={!pages.length} busy={busy === "upload"} disabled={!!busy || editing}
    busyLabel="Scans werden importiert…" onFiles={files => run("upload", () => uploadFiles(id, files, { analyze: false }))}>Scandateien importieren</UploadButton>;

  return <main className={page ? "pp-main pp-review" : "pp-main"}>
    <a className="ps-back" href="#" onClick={event => { if (editing && !window.confirm("Den Auftrag mit ungespeicherten Änderungen verlassen?")) event.preventDefault(); }}><ArrowLeft />Alle Aufträge</a>
    <Notice error>{error || loadError}</Notice>
    {!order ? (error || loadError) ? <button className="ps-btn" onClick={() => run("load", async () => {})}>Erneut laden</button>
      : <p role="status">Auftrag wird geladen…</p> : <>
      <header className="pp-heading">
        <div><h1>{order.name}</h1>
          <p className="pp-detail-meta">Auftrag {order.order_number} · {count(pages.length, "Seite", "Seiten")} · {count(photoCount, "Foto", "Fotos")}</p></div>
        <div className="ps-actions">
          {desktop && <NewWindowButton />}
          {desktop ? <button className="ps-btn" aria-expanded={showSettings} disabled={!!busy || editing}
            onClick={() => setShowSettings(!showSettings)}><Settings2 />Einstellungen ändern</button> : page && importAction}
          {pending > 0 && !folders?.auto_scan && <button className="ps-btn ps-primary" disabled={!!busy || editing || active}
            onClick={() => run("scan", () => startScan(id, { onlyUploaded: true }))}>
            {busy === "scan" ? <Spin /> : <ScanLine />}{count(pending, "Seite scannen", "Seiten scannen")}</button>}
          <button className={`ps-btn pp-export-button is-${exportWorking ? "working" : canExport ? "ready" : "waiting"}`}
              disabled={!!busy || editing || !canExport} aria-expanded={canExport ? showExport : undefined}
              title={desktop && !target ? "Lege einen Eingangs- oder Zielordner fest." : undefined} onClick={() => setShowExport(current => !current)}>
              {exportWorking ? <Spin /> : <Download />}{exportLabel}</button>
        </div>
      </header>
      {order.description && <p className="pp-notes">{order.description}</p>}
      {showSettings && desktop && <FolderSettings folders={folders} busy={!!busy || editing}
        onSave={values => run("folders", async () => {
          await saveDesktopFolders(id, values);
          setShowSettings(false); setNotice("Auftragseinstellungen gespeichert.");
        })} onCancel={() => setShowSettings(false)} />}
      {showExport && canExport && <section className="pp-form ps-form" aria-labelledby="pp-export-title">
        <h2 id="pp-export-title">Fotos exportieren</h2>
        <div className="pp-export-fields">
          <label>Auswahl<select value={exportScope} disabled={!!busy || editing} aria-describedby="pp-export-scope-hint"
            onChange={event => setExportScope(event.target.value)}>
            <option value="ready" disabled={!available.ready.length}>Nur fertige Fotos ({available.ready.length})</option>
            <option value="all">Alle verfügbaren Fotos ({available.all.length})</option>
            <option value="review" disabled={!available.review.length}>Nur noch nicht fertige Fotos ({available.review.length})</option>
            <option value="selected">Einzelne Fotos auswählen</option>
          </select></label>
          <label>Dateiformat<select value={exportFormat} disabled={!!busy || editing}
            onChange={event => setExportFormat(event.target.value)} aria-describedby={exportFormat === "original" ? "pp-export-format-hint" : undefined}>
            <option value="jpg">JPG</option>
            <option value="png">PNG</option>
            <option value="webp">WebP</option>
            <option value="tiff">TIFF</option>
            <option value="original">Dateiendung des Scans beibehalten</option>
          </select></label>
        </div>
        <small id="pp-export-scope-hint">Fertige Fotos stammen von Seiten mit dem Status „Bereit“.
          {active && " Zuschnitte von Seiten in Verarbeitung kommen nach dem Scan hinzu."}</small>
        {exportFormat === "original" && <small id="pp-export-format-hint">Für nicht unterstützte Scanformate wie Kamera-RAW wird JPG verwendet.</small>}
        {individualExport && <div>
          <div className="ps-actions pp-export-selection">
            <p role="status">{count(markedPhotos.size, "Foto ausgewählt", "Fotos ausgewählt")}</p>
            <button type="button" className="ps-btn" aria-controls="pp-export-photo-list"
              disabled={!!busy || editing || (!missingPhotos && exportPhotoIds.length === available.all.length)}
              onClick={() => setMarkedPhotos(new Set(available.all.map(photo => photo.id)))}>Alle markieren</button>
          </div>
          {missingPhotos && <Notice error>Mindestens ein markiertes Foto ist nicht mehr verfügbar.
            <button type="button" className="ps-link" onClick={() => setMarkedPhotos(new Set(exportPhotoIds))}>Fehlende Markierungen entfernen</button>
          </Notice>}
          <ul id="pp-export-photo-list" className="pp-grid pp-photo-grid pp-export-grid" aria-label="Fotos für den Export">
            {available.all.map(photo => <li key={photo.id}><label className="pp-tile">
              <input type="checkbox" checked={markedPhotos.has(photo.id)} disabled={!!busy || editing}
                aria-label={`Seite ${photo.pageNumber}, Foto ${photo.number}`} onChange={() => toggleMarkedPhoto(photo.id)} />
              <span className="pp-thumb"><img loading="lazy" src={thumbnail(photo.image)} alt="" /></span>
              <strong>Foto {photo.number}</strong><small>Seite {photo.pageNumber}{photo.ready ? "" : " · Prüfen"}</small>
            </label></li>)}
          </ul>
        </div>}
        <div className="ps-actions pp-form-actions">
          <button type="button" className="ps-btn" disabled={busy === "export"} onClick={() => setShowExport(false)}>Schließen</button>
          {desktop ? <button className="ps-btn ps-primary" disabled={exportDisabled} onClick={exportPhotos}>
            {busy === "export" ? <Spin /> : <Download />}{busy === "export" ? "Wird exportiert…" : "Fotos speichern"}</button> :
            individualExport ? <form method="post" action={productionArchive(id, exportFormat, exportScope)}>
              {exportPhotoIds.map(photoId => <input key={photoId} type="hidden" name="photo_ids" value={photoId} />)}
              <button className="ps-btn ps-primary" disabled={exportDisabled}><Download />ZIP herunterladen</button>
            </form> : exportDisabled ? <button className="ps-btn ps-primary" disabled><Download />ZIP herunterladen</button> :
                <a className="ps-btn ps-primary" href={productionArchive(id, exportFormat, exportScope)} download><Download />ZIP herunterladen</a>}
        </div>
      </section>}
      <Notice error>{folders?.warning}</Notice>
      <Notice>{notice}</Notice>
      {page ? <>
        <div className="pp-review-bar" ref={reviewHead} tabIndex={-1}>
          <button className="ps-link" disabled={editing} onClick={() => setView(null)}><ArrowLeft />Zur Übersicht</button>
          <div className="pp-review-position"><strong>Seite {page.number}</strong><span className={`pp-state is-${page.state}`}>{pageStatus(page, folders?.auto_scan)}</span>
            {view.mode && <small>{viewIndex + 1} von {viewIds.length} in dieser Prüfrunde</small>}</div>
          <div className="ps-actions" role="group" aria-label="Seiten wechseln">
            <button className="ps-btn" disabled={editing || viewIndex === 0} onClick={() => step(-1)}><ChevronLeft />Vorherige Seite</button>
            <button className="ps-btn" disabled={editing || (!hasNext && !view.mode)} onClick={() => hasNext ? step(1) : setView(null)}>
              {hasNext || !view.mode ? <>Nächste Seite<ChevronRight /></> : <>Prüfung beenden<Check /></>}</button>
          </div>
        </div>
        {page.state === "failed" && <div className="pp-retry"><span>Seite {page.number} konnte nicht verarbeitet werden.</span>
          <button className="ps-btn" disabled={!!busy || active} onClick={() => run("scan", () => startScan(id, { pageId: page.id }))}>
            {busy === "scan" ? <Spin /> : <RotateCw />}Seite erneut verarbeiten</button></div>}
        <PageCheck key={page.id} inline collectionId={id} page={page} firstPhoto={view.photoId} refresh={refresh}
          history={cropHistories[page.id]} onHistoryChange={history => setCropHistories(current => ({ ...current, [page.id]: history }))}
          reviewAll={view.mode === "all"} hasNext={hasNext} onKept={onKept} onLocked={setEditing} />
      </> : <>
        <OrderOverview pages={pages} photoCount={photoCount} folders={folders}
          inputAction={importAction} onOpen={(selected, photoId) => openPages(pages, null, photoId, selected.id)} />
        {!!pages.length && <div className="pp-review-actions ps-actions">
          {!!flagged.length && <button className="ps-btn pp-export-button is-check" disabled={!!busy} onClick={() => openPages(flagged, "flagged")}>
            <ClipboardCheck />{count(flagged.length, "Seite zur Prüfung", "Seiten zur Prüfung")}</button>}
          <button className="ps-btn" disabled={!!busy} onClick={() => openPages(pages, "all")}><Check />Alle Seiten nacheinander prüfen</button>
        </div>}
      </>}
    </>}
  </main>;
}

export default function Enterprise({ onReady }) {
  const [id, setId] = useState(currentOrder);
  useEffect(() => {
    document.title = "PhoSca Enterprise";
    function route() { setId(currentOrder()); window.scrollTo(0, 0); }
    function shortcut(event) {
      if (desktop && event.ctrlKey && event.key.toLowerCase() === "n") { event.preventDefault(); newWindow(); }
    }
    window.addEventListener("hashchange", route);
    window.addEventListener("keydown", shortcut);
    return () => { window.removeEventListener("hashchange", route); window.removeEventListener("keydown", shortcut); };
  }, []);
  return <div className="ps-app pp-app" lang="de">
    {!desktop && <header className="pp-top"><a href="#" aria-label="PhoSca Aufträge">
      <img src={enterpriseMark} alt="" width="28" height="28" /><span>PhoSca <small>Enterprise</small></span>
    </a><NewWindowButton /></header>}
    {id ? <Order key={id} id={id} onReady={onReady} /> : <Orders onReady={onReady} />}
  </div>;
}
