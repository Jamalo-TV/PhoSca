import { OpeningLoader } from "./TabLoader.jsx";
import { ArrowRight, BookOpen, Check, ChevronRight, Clock3, History, Images, LogOut, Menu, Plus, ScanLine, SlidersHorizontal, Sparkle, X } from "lucide-react";
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import Collection from "./Collection.jsx";
import { AlbumGrid, Brand, countLabel, Modal, NewAlbum, Notice, Spin, UploadArea } from "./LibraryControls.jsx";
import { friendlyError, getLibrary, getProfile, newQuickScan, saveTrainingChoice, signIn, signOut } from "./customerApi.js";
import "./customer.css";

const PhotoEnhancer = lazy(() => import("./PhotoEnhancer.jsx"));

function Login({ onEnter, legacy, initialError }) {
  const [username, setUsername] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(initialError || "");
  async function enter(name) {
    if (busy || !name.trim()) return;
    setBusy(true); setError("");
    try { onEnter(await signIn(name.trim())); }
    catch (err) { setError(friendlyError(err)); setBusy(false); }
  }
  return <main className="ps-login"><header><Brand /></header>
    <div className="ps-login-layout"><div className="ps-login-copy">
      <h1>Open your<br /><em>photo library.</em></h1>
      <p>Scan album pages into individual photos. Use the same username each time to pick up where you left off.</p>
      <form className="ps-form" onSubmit={e => { e.preventDefault(); enter(username); }}>
        <label>Username<input name="username" autoComplete="username" placeholder="Your username" maxLength={64} required value={username}
          onChange={e => setUsername(e.target.value)} /></label>
        <Notice error>{error}</Notice><button className="ps-btn ps-primary" disabled={busy}>{busy ? <Spin /> : null}Open library<ArrowRight /></button>
      </form>
      {legacy && <button className="ps-legacy" disabled={busy} onClick={() => enter("Local library")}><BookOpen />Open existing local albums<ChevronRight /></button>}
      <p><a className="ps-legacy" href="/enterprise"><ScanLine />Enterprise öffnen<ChevronRight /></a></p>
    </div><div className="ps-login-art"><img src="/album-still-life.webp" alt="An open paper album with a faded photograph of a sailboat on a mountain lake" /></div></div>
  </main>;
}

const sections = { analyze: { title: "Analyze", icon: ScanLine }, albums: { title: "Albums", icon: BookOpen }, gallery: { title: "Gallery", icon: Images } };
function locationView() {
  const [section, id] = window.location.hash.replace(/^#\/?/, "").split("/");
  return { section: Object.hasOwn(sections, section) || section === "history" ? section : "analyze",
    enhancer: section === "gallery" && id === "enhancer", id: /^[a-f\d-]{36}$/i.test(id || "") ? id : null };
}
function openItem(item, section) {
  window.location.hash = `/${section || (item.kind === "album" ? "albums" : "analyze")}/${item.id}`;
}
function scanDay(value) {
  const date = new Date(value);
  if (date.toDateString() === new Date().toDateString()) return "Today";
  const yesterday = new Date(); yesterday.setDate(yesterday.getDate() - 1);
  if (date.toDateString() === yesterday.toDateString()) return "Yesterday";
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}

function ScanPreferences({ enabled, onSaved, onClose }) {
  const [saving, setSaving] = useState(null);
  const [error, setError] = useState("");
  const firstVisit = enabled === null;
  async function choose(value) {
    if (saving !== null) return;
    setSaving(value); setError("");
    try { onSaved(await saveTrainingChoice(value)); }
    catch (err) { setError(friendlyError(err)); setSaving(null); }
  }
  function dismiss() { if (firstVisit) choose(false); else onClose(); }
  return <Modal title={firstVisit ? "Help PhoSca spot missed photos" : "Scan preferences"} onClose={dismiss} busy={saving !== null}>
    <div className="ps-consent">
      {!firstVisit && <p className="ps-sharing-state">Sharing corrections is <strong>{enabled ? "on" : "off"}</strong></p>}
      <p>A faded border or two prints tucked close together can fool the scanner. Showing it where one photo ends can help it find the next one.</p>
      <p>If you share corrections, PhoSca can train on the <strong>original album page and all its photo outlines</strong> after you make an edit and confirm the whole page.</p>
      <small>You can turn sharing off anytime in Scan preferences. This excludes your pages from future training runs.</small>
      <Notice error>{error}</Notice>
      <div className="ps-actions">
        <button className="ps-btn ps-primary" disabled={saving !== null} onClick={() => choose(!enabled)}>
          {saving === !enabled ? <Spin /> : !enabled && <Check />}{enabled ? "Turn off sharing" : "Yes, share my corrections"}</button>
        <button className="ps-btn" disabled={saving !== null} onClick={dismiss}>
          {firstVisit && saving === false && <Spin />}{firstVisit ? "No thanks" : "Done"}</button>
      </div>
    </div>
  </Modal>;
}

function Workspace({ profile, onProfile, onExit }) {
  const { username } = profile;
  const [preferences, setPreferences] = useState(false);
  const [view, setView] = useState(locationView);
  const [library, setLibrary] = useState(null);
  const [error, setError] = useState("");
  const [creating, setCreating] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [menu, setMenu] = useState(false);
  const [leaving, setLeaving] = useState(false);
  const request = useRef(0);
  const mounted = useRef(true);
  const content = useRef(null);
  const refresh = useCallback(async () => {
    const sequence = ++request.current;
    try {
      const items = await getLibrary();
      if (mounted.current && sequence === request.current) { setLibrary(items); setError(""); }
    } catch (err) {
      if (!mounted.current || sequence !== request.current) return;
      if (err.status === 401) onExit();
      else setError(friendlyError(err));
    }
  }, [onExit]);
  useEffect(() => {
    mounted.current = true;
    refresh();
    function route() {
      setView(locationView()); setMenu(false); setError("");
      window.scrollTo(0, 0); content.current?.focus({ preventScroll: true });
    }
    function sync() { if (document.visibilityState === "visible") refresh(); }
    window.addEventListener("hashchange", route); document.addEventListener("visibilitychange", sync);
    return () => { mounted.current = false; ++request.current; window.removeEventListener("hashchange", route); document.removeEventListener("visibilitychange", sync); };
  }, [refresh]);
  const records = library || [];
  const albums = records.filter(x => x.kind === "album");
  const scans = records.filter(x => x.kind === "scan");
  const dayGroups = new Map();
  scans.slice(0, 8).forEach(scan => { const day = scanDay(scan.updated_at); if (!dayGroups.has(day)) dayGroups.set(day, []); dayGroups.get(day).push(scan); });

  async function quick(files) {
    if (uploading) return;
    setUploading(true); setError("");
    const from = window.location.hash;
    try {
      const scan = await newQuickScan(files);
      if (mounted.current) { refresh(); if (window.location.hash === from) openItem(scan, "analyze"); }
    } catch (err) { setError(friendlyError(err)); }
    finally { setUploading(false); }
  }
  async function logout() {
    setLeaving(true);
    try { await signOut(); window.history.replaceState(null, "", window.location.pathname); onExit(); }
    catch (err) { setError(friendlyError(err)); setLeaving(false); setMenu(false); }
  }
  function created(id) { setCreating(false); refresh(); openItem({ id, kind: "album" }); }
  const onCreate = () => setCreating(true);
  const title = sections[view.section]?.title || "Scan history";
  return <div className="ps-workspace">
    <a className="ps-skip" href="#workspace-content" onClick={e => { e.preventDefault(); content.current?.focus(); }}>Skip to workspace</a>
    <header className="ps-mobile-head"><Brand /><button className="ps-icon" aria-label={menu ? "Close menu" : "Open menu"} aria-expanded={menu}
      aria-controls="workspace-sidebar" onClick={() => setMenu(!menu)}>{menu ? <X /> : <Menu />}</button></header>
    <aside id="workspace-sidebar" className={`ps-sidebar ${menu ? "open" : ""}`}><div className="ps-sidebar-top"><Brand /></div>
      <nav className="ps-nav" aria-label="Main navigation">{Object.entries(sections).map(([key, { title: name, icon: Icon }]) =>
        <a key={key} href={`#/${key}`} onClick={() => setMenu(false)} aria-current={key === view.section ? "page" : undefined}><Icon />{name}</a>)}
        <a href="/enterprise"><ScanLine />Enterprise</a></nav>
      <div className="ps-history-side"><div className="ps-side-title"><a href="#/history" onClick={() => setMenu(false)}>Scan history</a>
        <a href="#/analyze" aria-label="New quick scan" title="New quick scan" onClick={() => setMenu(false)}><Plus /></a></div>
        {!scans.length && <p className="ps-side-hint">Your quick scans will appear here.</p>}
        {[...dayGroups].map(([day, entries]) => <div key={day} className="ps-history-group"><small>{day}</small>
          {entries.map(scan => <a key={scan.id} href={`#/analyze/${scan.id}`} aria-current={view.id === scan.id ? "page" : undefined} onClick={() => setMenu(false)}>
            <Clock3 /><span>{scan.name}</span></a>)}</div>)}
        {scans.length > 8 && <a className="ps-all-history" href="#/history">All scan history<ArrowRight /></a>}
      </div>
      <div className="ps-profile"><b aria-hidden="true">{Array.from(username)[0].toLocaleUpperCase()}</b><span>{username}</span>
        <button title="Sign out" aria-label="Sign out" disabled={leaving} onClick={logout}><LogOut /></button>
        {Object.hasOwn(profile, "training_opt_in") && <button className="ps-preferences-link" onClick={() => setPreferences(true)}><SlidersHorizontal />Scan preferences</button>}</div>
    </aside>
    <main id="workspace-content" ref={content} tabIndex={-1} className="ps-main">
      {error && <div className="ps-global-error"><Notice error>{error}</Notice>{!library && <button className="ps-btn" onClick={refresh}>Try again</button>}</div>}
      {view.id ? <Collection key={view.section + view.id} id={view.id} section={view.section} libraryItem={records.find(item => item.id === view.id)} onLibraryChange={refresh} /> :
        <div className="ps-content"><header className="ps-heading"><div><h1>{title}</h1>
          <p>{{ analyze: "Turn a page of prints into individual photos.", albums: "Keep your original pages and their photos together.",
            gallery: view.enhancer ? "Photos you open in the enhancer stay on this device." : "Browse your extracted photos by album or quick scan.",
            history: "Reopen a quick scan to see its pages and photos." }[view.section]}</p></div>
          {!!albums.length && (view.section === "albums" || view.section === "analyze") && <button className="ps-btn" onClick={onCreate}><Plus />New album</button>}
          {view.section === "history" && <a className="ps-btn ps-primary" href="#/analyze"><Plus />New scan</a>}</header>
          {view.section === "gallery" && <nav className="ps-tabs ps-gallery-tabs" aria-label="Gallery views">
            <a href="#/gallery" aria-current={!view.enhancer ? "page" : undefined}><Images />Photos</a>
            <a href="#/gallery/enhancer" aria-current={view.enhancer ? "page" : undefined}><SlidersHorizontal />Enhancer
              <span className="ps-beta"><Sparkle aria-hidden="true" />Beta</span></a>
          </nav>}
          {view.section === "analyze" && <UploadArea quick onFiles={quick} busy={uploading} />}
          {view.enhancer ? <Suspense fallback={<OpeningLoader>Opening enhancer…</OpeningLoader>}><PhotoEnhancer /></Suspense> :
            !library && !error ? <OpeningLoader>Opening your library…</OpeningLoader> : <>
            {view.section === "analyze" && <section className="ps-subsection"><div className="ps-section-title"><h2>Scan into an album</h2>
              {!!albums.length && <a className="ps-link" href="#/albums">All albums<ArrowRight /></a>}</div>
              <AlbumGrid items={albums.slice(0, 4)} onOpen={item => openItem(item)} empty="Create your first album" onCreate={onCreate} /></section>}
            {view.section === "albums" && <AlbumGrid items={albums} onOpen={item => openItem(item)} onCreate={onCreate} />}
            {view.section === "gallery" && <>
              <section><div className="ps-section-title"><h2>Albums</h2></div><AlbumGrid items={albums.filter(a => a.photo_count > 0)} gallery
                onOpen={item => openItem(item, "gallery")} empty="Scanned albums with photos will appear here" /></section>
              <section className="ps-subsection"><div className="ps-section-title"><h2>Quick scans</h2></div><AlbumGrid gallery
                items={scans.filter(s => s.photo_count > 0)} onOpen={item => openItem(item, "gallery")} empty="Photos from quick scans will appear here" /></section></>}
            {view.section === "history" && (scans.length ? <div className="ps-history-list">{scans.map(s => <a key={s.id} href={`#/analyze/${s.id}`}>
              <History /><span><strong>{s.name}</strong><small>{scanDay(s.updated_at)} · {countLabel(s.page_count, "page")}</small></span><ChevronRight /></a>)}</div> :
              <div className="ps-empty"><History /><div><h3>Your scan history is empty</h3><p>Start a quick scan from Analyze. It will be saved here.</p></div></div>)}
          </>}
        </div>}
    </main>
    {creating && <NewAlbum onClose={() => setCreating(false)} onCreated={created} />}
    {(preferences || profile.training_opt_in === null) && <ScanPreferences enabled={profile.training_opt_in}
      onClose={() => setPreferences(false)} onSaved={updated => { onProfile(updated); setPreferences(false); }} />}
  </div>;
}

export default function CustomerApp() {
  const [profile, setProfile] = useState(null);
  const [error, setError] = useState("");
  const exit = useCallback(() => {
    setProfile({ username: null });
    getProfile().then(p => { if (!p.username) setProfile(p); }).catch(() => {});
  }, []);
  useEffect(() => {
    let current = true;
    function profileChanged(e) {
      if (e.key === "phosca-session-change") window.location.replace(window.location.pathname);
      if (e.key === "phosca-scan-preference") getProfile().then(p => { if (current) setProfile(p); }).catch(() => {});
    }
    window.addEventListener("storage", profileChanged);
    getProfile().then(p => { if (current) setProfile(p); }).catch(err => {
      if (!current) return;
      if (err.status !== 401) setError(friendlyError(err));
      setProfile({ username: null });
    });
    return () => { current = false; window.removeEventListener("storage", profileChanged); };
  }, []);
  return <div className="ps-app">{!profile ? <OpeningLoader /> :
    profile.username ? <Workspace key={profile.username} profile={profile} onProfile={setProfile} onExit={exit} /> :
    <Login legacy={profile.has_local_library} initialError={error} onEnter={setProfile} />}</div>;
}
