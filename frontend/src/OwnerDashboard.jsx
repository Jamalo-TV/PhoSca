import { ArrowLeft, ArrowRight, Check, ChevronDown, Clock3, GitCompareArrows, KeyRound, LockKeyhole, RefreshCw, ScanLine } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { parseResponse } from "./api.js";
import { Brand, Notice, Spin } from "./LibraryControls.jsx";
import { OpeningLoader } from "./TabLoader.jsx";
import "./owner.css";

const url = "/api/v1/admin";
const phases = {
  checking: "Checking confirmations", waiting: "Collecting corrections", queued: "Batch queued",
  preparing: "Preparing the batch", training: "Training a new model", evaluating: "Comparing both scanners",
  publishing: "Activating the new model", error: "Training service will retry",
};
const decisions = {
  promoted: "New model activated", kept_current: "Previous model retained", kept_current_evidence: "Previous model retained",
  discarded_changed_corrections: "Batch set aside", discarded_changed_incumbent: "Batch set aside",
};
const metrics = { missed: "Missed photos", extra: "Extra detections", duplicates: "Duplicate detections", serious: "Major outline errors" };
const http = async (path, options) => parseResponse(await fetch(url + path, { cache: "no-store", ...options }));
const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const shortId = (value) => value?.slice(0, 10) || "Unavailable";
function dateLabel(value, withTime = true) {
  if (!value) return "Unavailable";
  return new Date(value).toLocaleString(undefined, { month: "short", day: "numeric",
    ...(withTime ? { hour: "numeric", minute: "2-digit" } : {}) });
}
function timestamp(value) {
  return value ? <time dateTime={value} title={new Date(value).toLocaleString()}>{dateLabel(value)}</time> : "Awaiting check-in";
}
function errorText(error) {
  if (error.status === 429) return "Several keys were tried recently. Wait a minute and try again.";
  if (error instanceof TypeError) return "PhoSca couldn’t connect. Check the local app and try again.";
  return error.message || "PhoSca couldn’t read the training status. Try refreshing.";
}

function OwnerGate({ onUnlock, error, busy }) {
  const [key, setKey] = useState("");
  return <main className="owner-gate"><KeyRound className="owner-gate-icon" aria-hidden="true" />
    <h1>Owner sign-in</h1>
    <p>Use the private owner key saved on this computer to open the training dashboard.</p>
    <form className="ps-form" onSubmit={e => { e.preventDefault(); if (key.trim() && !busy) { onUnlock(key.trim()); setKey(""); } }}>
      <label>Owner key<input type="password" autoComplete="current-password" name="owner-key" required
        maxLength={128} autoCapitalize="none" spellCheck={false} value={key} onChange={e => setKey(e.target.value)} /></label>
      <Notice error>{error}</Notice>
      <button className="ps-btn ps-primary" disabled={busy}>{busy ? <Spin /> : <LockKeyhole />}Unlock dashboard<ArrowRight /></button>
    </form>
    <details className="owner-detail"><summary>Where is my owner key?<ChevronDown /></summary>
      <p>On Windows, press Windows + R, paste <code>{String.raw`%LOCALAPPDATA%\PhoSca\owner-key.txt`}</code> and press Enter. Copy the key from that file.</p></details>
  </main>;
}

function Overview({ trainer: t }) {
  const batchInProgress = ["preparing", "training", "evaluating", "publishing"].includes(t.phase);
  const running = t.online && batchInProgress;
  const hasCount = t.pending != null && t.target != null;
  const remaining = hasCount ? Math.max(0, t.target - t.pending) : null;
  let note = "Waiting for the trainer’s first count.";
  if (hasCount) {
    if (!t.online) note = "Last count reported by the trainer.";
    else if (running) note = `This batch met the threshold of ${count(t.target, "confirmed page")}.`;
    else if (t.wait_reason === "split") note = "More pages are needed to keep training and test examples separate.";
    else if (t.wait_reason === "usable") note = "Only distinct, usable changes to photo outlines count.";
    else if (remaining > 0) note = `${count(remaining, "more page")} needed for the next batch.`;
    else note = "The batch threshold has been reached.";
  }
  const title = t.online ? (phases[t.phase] || "Starting up") : (t.heartbeat_at ? "Trainer offline" : "Awaiting first check-in");
  const tone = !t.online || t.phase === "error" ? "warning" : running ? "running" : "ready";
  return <section className="owner-overview" aria-label="Training overview">
    <div className="owner-queue"><h2>{batchInProgress ? (t.online ? "Current training batch" : "Last reported batch") : "Next training batch"}</h2>
      <div className="owner-count"><strong>{t.pending ?? "—"}</strong>{!batchInProgress && <span> / {t.target ?? "—"}</span>}<small>confirmed pages</small></div>
      {hasCount && <progress aria-label="Confirmed corrections toward the training threshold" max={t.target} value={Math.min(t.pending, t.target)} />}
      <p>{note}</p>
    </div>
    <div className="owner-trainer"><h2>Trainer status</h2>
      <div className={`owner-state ${tone}`} role="status"><i aria-hidden="true" />{title}</div>
      {running && t.started_at && <p>Batch started {timestamp(t.started_at)}.</p>}
      {t.online && t.phase === "training" && t.epoch != null && <p>Epoch <strong>{t.epoch}</strong> of {t.epochs}</p>}
      {t.online && t.phase === "error" && <p>The last attempt stopped during {({ checking: "the confirmation check", preparing: "preparation", training: "training", evaluating: "evaluation", publishing: "activation" })[t.failed_phase] || "processing"}.{t.retry_at && <> Next attempt {timestamp(t.retry_at)}.</>}</p>}
      {!t.online && <p>Live progress will resume when the trainer checks in.</p>}
      <dl className="owner-facts"><div><dt>Corrections checked</dt><dd>{timestamp(t.checked_at)}</dd></div>
        <div><dt>Last check-in</dt><dd>{timestamp(t.heartbeat_at)}</dd></div></dl>
    </div>
  </section>;
}

function decisionText(run) {
  if (run.decision === "promoted") return "The candidate reduced detection errors and passed both sets of checks.";
  if (run.decision === "kept_current_evidence") return "The candidate improved detection but lacked the existing scanner’s confidence or crop validation.";
  if (run.decision === "discarded_changed_corrections") return "An approval or a confirmed correction changed before the candidate could be activated.";
  if (run.decision === "discarded_changed_incumbent") return "The active scanner changed during this comparison.";
  const sets = [run.scores.customer, run.scores.reference];
  if (sets.every(s => Object.keys(metrics).every(k => s.current[k] === s.candidate[k]))) return "The scanners tied on all four measures across both test sets.";
  if (sets.some(s => Object.keys(metrics).some(k => s.candidate[k] > s.current[k]))) return "At least one error count increased on the test pages.";
  return "The candidate did not improve detection on enough held-out pages to qualify.";
}

function TestResults({ run, activeVersion }) {
  const [cohort, setCohort] = useState("customer");
  const score = run.scores[cohort];
  return <>
    <div className="owner-verdict"><span className={`owner-decision ${run.decision === "promoted" ? "adopted" : ""}`}>
      {run.decision === "promoted" ? <Check aria-hidden="true" /> : <GitCompareArrows aria-hidden="true" />}{decisions[run.decision] || "Comparison completed"}</span>
      {run.finished_at && <small>{timestamp(run.finished_at)}</small>}</div>
    <p>{decisionText(run)}</p>
    <div className="owner-sets" role="group" aria-label="Test pages">{[["customer", "Held-out corrections"], ["reference", "Reference pages"]].map(([key, title]) =>
      <button type="button" key={key} aria-pressed={cohort === key} onClick={() => setCohort(key)}>{title}</button>)}</div>
    <table className="owner-scores"><caption>{count(score.pages, "test page")} · {count(score.expected_photos, "labeled photo")}</caption>
      <thead><tr><th scope="col">Measure</th><th scope="col">Scanner at start{run.current === activeVersion && <small>Active now</small>}</th>
        <th scope="col">Candidate{run.candidate === activeVersion && run.candidate !== run.current && <small>Active now</small>}</th><th scope="col">Change</th></tr></thead>
      <tbody>{Object.entries(metrics).map(([key, label]) => {
        const delta = score.candidate[key] - score.current[key];
        return <tr key={key}><th scope="row">{label}</th><td>{score.current[key]}</td><td>{score.candidate[key]}</td>
          <td className={delta < 0 ? "fewer" : delta > 0 ? "more" : ""}>{delta === 0 ? "Same" : `${Math.abs(delta)} ${delta < 0 ? "fewer" : "more"}`}</td></tr>;
      })}</tbody></table>
    <p className="owner-breakdown">{count(score.better_pages, "page")} improved · {score.worse_pages} worsened · {score.pages - score.better_pages - score.worse_pages} unchanged</p>
    <details className="owner-detail"><summary>Batch details<ChevronDown /></summary>
      <dl className="owner-facts"><div><dt>Training data</dt><dd>{count(run.training.pages, "page")} · {count(run.training.outlines, "outline")}</dd></div>
        <div><dt>Scanner at start</dt><dd><code>{shortId(run.current)}</code></dd></div>
        <div><dt>Candidate version</dt><dd><code>{shortId(run.candidate)}</code></dd></div></dl></details>
  </>;
}

function Results({ batches, scanner, trainer, version }) {
  const [selected, setSelected] = useState(null);
  const comparisonHeading = useRef(null);
  const run = batches.find(row => row.run === selected) || batches[0];
  function selectRun(id) {
    setSelected(id);
    requestAnimationFrame(() => {
      const heading = comparisonHeading.current;
      if (!heading) return;
      heading.focus({ preventScroll: true });
      const bounds = heading.getBoundingClientRect();
      if (bounds.top < 0 || bounds.bottom > window.innerHeight) heading.scrollIntoView({ block: "start" });
    });
  }
  return <div className="owner-results">
    <section className="owner-comparison"><h2 ref={comparisonHeading} tabIndex={-1}>{run && run !== batches[0] ? "Earlier model comparison" : "Latest model comparison"}</h2>
      {run ? <TestResults key={run.run} run={run} activeVersion={scanner.sha256} /> : <div className="owner-empty">
        <GitCompareArrows aria-hidden="true" /><div><h3>Awaiting the first comparison</h3>
          <p>After a batch finishes, you’ll see how many photos each scanner missed and which model was kept.</p></div></div>}
    </section>
    <aside className="owner-aside"><section><h2>PhoSca version</h2>
      {version ? <dl className="owner-facts">
        <div><dt>Crop pipeline</dt><dd><code>{version.pipeline_version || "Unavailable"}</code></dd></div>
        <div><dt>Build commit</dt><dd><code title={version.git_commit || undefined}>{shortId(version.git_commit)}</code></dd></div>
        {version.source_modified === true && <div><dt>Build source</dt><dd>Includes local changes</dd></div>}
        <div><dt>GitHub{version.github_branch && <> {version.github_branch}</>} at build</dt><dd>{version.github_commit && version.github_commit_url
          ? <a href={version.github_commit_url} title={version.github_commit}><code>{shortId(version.github_commit)}</code></a>
          : <code title={version.github_commit || undefined}>{shortId(version.github_commit)}</code>}</dd></div>
      </dl> : <p>Version details unavailable.</p>}
    </section><section><h2><ScanLine aria-hidden="true" />Active scanner</h2>
      <p className="owner-model">{!scanner.sha256 ? "Model unavailable" : scanner.automatic ? "Trained on corrections" : "Packaged model"}</p>
      <dl className="owner-facts"><div><dt>Model fingerprint</dt><dd><code title={scanner.sha256 || undefined}>{shortId(scanner.sha256)}</code></dd></div>
        <div><dt>Confirmed pages on file</dt><dd>{trainer.confirmed ?? "—"}</dd></div></dl>
      <details className="owner-detail"><summary>When does a model switch?<ChevronDown /></summary>
        <p>The candidate must make fewer detection errors on at least two held-out customer pages, with more pages improving than worsening. It must hold steady or improve on every error measure across both test sets. A tie keeps the active scanner.</p></details>
    </section>
    {!!batches.length && <section><h2><Clock3 aria-hidden="true" />Recent batches</h2><ul className="owner-history">
      {batches.map((item, i) => <li key={item.run}><button aria-pressed={run.run === item.run} onClick={() => selectRun(item.run)}>
        <span>{decisions[item.decision] || "Completed batch"}<small>{item.finished_at ? dateLabel(item.finished_at) : "Earlier batch"}{i === 0 ? " · Latest" : ""}</small></span>
        <ArrowRight aria-hidden="true" /></button></li>)}</ul></section>}
    </aside></div>;
}

export default function OwnerDashboard() {
  const [mode, setMode] = useState("checking");
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const sequence = useRef(0);
  const locked = useCallback(() => {
    ++sequence.current; setData(null); setMode("locked"); setBusy(false); setError("");
  }, []);
  const refresh = useCallback(async () => {
    const id = ++sequence.current;
    setBusy(true);
    try {
      const snapshot = await http("/training");
      if (id === sequence.current) { setData(snapshot); setMode("open"); setError(""); }
    } catch (err) {
      if (id !== sequence.current) return;
      if (err.status === 401 || err.status === 403) locked();
      else { setError(errorText(err)); setMode(prev => prev === "open" ? prev : "unavailable"); }
    } finally { if (id === sequence.current) setBusy(false); }
  }, [locked]);
  useEffect(() => {
    const oldTitle = document.title;
    document.title = "Scanner training · PhoSca";
    refresh();
    const otherTab = e => { if (e.key === "phosca-owner-locked") locked(); };
    const restored = e => { if (e.persisted) { setData(null); setMode("checking"); refresh(); } };
    window.addEventListener("storage", otherTab); window.addEventListener("pageshow", restored);
    return () => { ++sequence.current; document.title = oldTitle; window.removeEventListener("storage", otherTab); window.removeEventListener("pageshow", restored); };
  }, [refresh, locked]);
  useEffect(() => {
    if (mode !== "open") return;
    const poll = () => { if (document.visibilityState === "visible") refresh(); };
    const timer = window.setInterval(poll, 10000);
    document.addEventListener("visibilitychange", poll);
    return () => { clearInterval(timer); document.removeEventListener("visibilitychange", poll); };
  }, [mode, refresh]);
  async function unlock(key) {
    setBusy(true); setError("");
    try {
      await http("/session", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key }) });
      await refresh();
    } catch (err) { setError(errorText(err)); setBusy(false); }
  }
  async function lock() {
    ++sequence.current; setBusy(true);
    try { await http("/session", { method: "DELETE" }); }
    catch (err) { if (err.status !== 401) { setError(errorText(err)); setBusy(false); return; } }
    locked();
    try { localStorage.setItem("phosca-owner-locked", String(Date.now())); } catch { /* This tab is already locked. */ }
  }
  return <div className="ps-app owner-app"><div className="owner-shell">
    <header className="owner-bar"><Brand /><nav aria-label="Owner navigation"><a href="/" className="ps-link"><ArrowLeft />Photo library</a>
      {mode === "open" && <button className="ps-btn" disabled={busy} onClick={lock}><LockKeyhole />Lock dashboard</button>}</nav></header>
    {mode === "locked" ? <OwnerGate error={error} busy={busy} onUnlock={unlock} /> : mode === "open" && data ? <main className="owner-main">
      <header className="owner-heading"><h1>Scanner training</h1><button className="ps-btn" onClick={refresh} disabled={busy} title="Refresh now. This page also updates every 10 seconds.">
        {busy ? <Spin /> : <RefreshCw />}Refresh</button></header>
      <Notice error>{error}</Notice><Overview trainer={data.trainer} /><Results {...data} />
    </main> : <main className="owner-gate">{mode === "checking" ? <OpeningLoader>Opening dashboard…</OpeningLoader> : <>
      <h1>Dashboard unavailable</h1><Notice error>{error}</Notice><button className="ps-btn" onClick={refresh} disabled={busy}><RefreshCw />Try again</button></>}</main>}
  </div></div>;
}
