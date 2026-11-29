import { ArrowLeftRight, ArrowRight, Brush, Check, Download, ImagePlus, Pipette, SlidersHorizontal, Undo2, Upload, X, ZoomIn, ZoomOut } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Notice, Spin } from "./LibraryControls.jsx";
import { inspectPhoto } from "./enhancerInput.js";
import { checkDimensions, sampleNeutral } from "./restoration.js";
import "./enhancer.css";

const samplePath = "/enhancer-sample.png";
const clamp = (value, max) => Math.max(0, Math.min(value, max));

function PhotoTool({ width, height, size, strokes, onMark, picking, onPick }) {
  const [draft, setDraft] = useState([]);
  const [cursor, setCursor] = useState([Math.floor(width / 2), Math.floor(height / 2)]);
  const [keyboard, setKeyboard] = useState(false);
  const line = useRef(null);
  const svg = useRef(null);
  useEffect(() => {
    svg.current.focus({ preventScroll: true });
    svg.current.closest(".ps-proof").scrollIntoView({ block: "nearest" });
  }, []);
  function position(event) {
    const box = svg.current.getBoundingClientRect();
    return [clamp(Math.round((event.clientX - box.left) * width / box.width), width - 1),
      clamp(Math.round((event.clientY - box.top) * height / box.height), height - 1)];
  }
  function point(event) {
    const next = position(event);
    const last = line.current.points.at(-1);
    if (!last || next[0] !== last[0] || next[1] !== last[1]) line.current.points.push(next);
  }
  function finish(event) {
    if (line.current?.id !== event.pointerId) return;
    point(event);
    onMark({ points: line.current.points, size });
    line.current = null; setDraft([]);
  }
  function key(event) {
    const moves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    if (moves[event.key]) {
      event.preventDefault(); setKeyboard(true);
      const [dx, dy] = moves[event.key], step = event.shiftKey ? 10 : 1;
      setCursor(([x, y]) => [clamp(x + dx * step, width - 1), clamp(y + dy * step, height - 1)]);
    } else if (event.key === " " || event.key === "Enter") {
      event.preventDefault(); setKeyboard(true);
      if (picking) onPick(cursor); else onMark({ points: [cursor], size });
    }
  }
  return <svg ref={svg} className="ps-repair-mask" viewBox={`0 0 ${width} ${height}`} tabIndex={0} role="group"
    aria-label={picking ? "Pick a neutral point on the original photo" : "Mark damage on the original photo"}
    aria-describedby={picking ? "ps-neutral-help" : "ps-brush-help"} onKeyDown={key}
    onFocus={() => setKeyboard(true)} onBlur={() => setKeyboard(false)}
    onPointerDown={e => {
      if (!e.isPrimary || e.button !== 0) return;
      e.currentTarget.focus({ preventScroll: true }); setKeyboard(false);
      if (picking) { onPick(position(e)); return; }
      e.currentTarget.setPointerCapture(e.pointerId);
      line.current = { id: e.pointerId, points: [] }; point(e); setDraft([...line.current.points]);
    }}
    onPointerMove={e => {
      if (line.current?.id !== e.pointerId) return;
      point(e); setDraft([...line.current.points]);
    }}
    onPointerUp={finish} onPointerCancel={() => { line.current = null; setDraft([]); }}>
    {!picking && <g opacity=".7" stroke="#e19538" fill="#e19538" strokeLinecap="round" strokeLinejoin="round">
      {[...strokes, { points: draft, size }].map((mark, i) => mark.points.length === 1 ?
        <circle key={i} cx={mark.points[0][0]} cy={mark.points[0][1]} r={mark.size / 2} /> :
        <polyline key={i} fill="none" strokeWidth={mark.size} points={mark.points.map(p => p.join(",")).join(" ")} />)}
    </g>}
    {keyboard && <circle cx={cursor[0]} cy={cursor[1]} r={Math.max(3, size / 2)} fill="none" stroke="white" strokeWidth="2" />}
  </svg>;
}

function PhotoPreview({ photo, result, tool, strokes, brush, onMark, onPick }) {
  const [split, setSplit] = useState(50);
  const [zoom, setZoom] = useState(false);
  const [showOriginal, setShowOriginal] = useState(false);
  const stage = useRef(null);
  const compare = result && !tool;
  const picking = tool === "neutral";
  useLayoutEffect(() => {
    if (!zoom) return;
    const area = stage.current;
    area.scrollLeft = (area.scrollWidth - area.clientWidth) / 2;
    area.scrollTop = (area.scrollHeight - area.clientHeight) / 2;
  }, [zoom]);
  const enhanced = compare && !(zoom && showOriginal);
  return <div className="ps-proof">
    <div className="ps-proof-bar"><span>{compare ? <><ArrowLeftRight />Compare</> : picking ? <><Pipette />Pick a neutral point</> :
      tool ? <><Brush />Mark damage</> : "Original photo"}</span>
      <button type="button" className="ps-proof-zoom" onClick={() => setZoom(!zoom)} aria-pressed={zoom}
        aria-label={zoom ? "Fit photo to preview" : "Inspect at full size"}>{zoom ? <ZoomOut /> : <ZoomIn />}{zoom ? "Fit photo" : "100%"}</button></div>
    <div ref={stage} className="ps-proof-stage" role={zoom ? "region" : undefined} tabIndex={zoom ? 0 : undefined} aria-label={zoom ? "Full-size photo, scroll to inspect" : undefined}>
      <div className={`ps-proof-frame ${zoom ? "is-zoomed" : ""}`} style={{ "--source-width": `${photo.width}px`, "--aspect": photo.width / photo.height }}>
        <img className="ps-proof-image" src={enhanced ? result.url : photo.url} alt={enhanced ? "Enhanced photo" : "Original photo"} draggable="false" />
        {compare && !zoom && <>
          <img className="ps-proof-original" src={photo.url} alt="Original side of comparison" draggable="false" style={{ clipPath: `inset(0 ${100-split}% 0 0)` }} />
          <span className="ps-proof-divider" style={{ left: `${split}%` }}><i><ArrowLeftRight /></i></span>
          <input className="ps-proof-range" type="range" min="0" max="100" value={split} onChange={e => setSplit(Number(e.target.value))}
            aria-label="Before and after comparison" aria-valuetext={`${split}% original`} />
        </>}
        {tool && <PhotoTool key={tool} width={photo.width} height={photo.height} size={brush} strokes={strokes}
          onMark={onMark} picking={picking} onPick={onPick} />}
      </div>
    </div>
    {compare && (zoom ? <div className="ps-proof-toggle ps-tabs" role="group" aria-label="Full-size comparison">
      <button aria-pressed={showOriginal} onClick={() => setShowOriginal(true)}>Original</button>
      <button aria-pressed={!showOriginal} onClick={() => setShowOriginal(false)}>Enhanced</button>
    </div> : <div className="ps-proof-key"><span>Original</span><span>Enhanced</span></div>)}
  </div>;
}

function fallbackCanvas(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width; canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("This device couldn’t open the full-size photo. Try a smaller copy.");
  return { canvas, context };
}

export default function PhotoEnhancer() {
  const [photo, setPhoto] = useState(null);
  const [result, setResult] = useState(null);
  const [strength, setStrength] = useState(.8);
  const [automatic, setAutomatic] = useState(false);
  const [strokes, setStrokes] = useState([]);
  const [tool, setTool] = useState(null);
  const [detail, setDetail] = useState(false);
  const [neutral, setNeutral] = useState(null);
  const [brush, setBrush] = useState(6);
  const [opening, setOpening] = useState(false);
  const [progress, setProgress] = useState(null);
  const [error, setError] = useState("");
  const [drag, setDrag] = useState(false);
  const input = useRef(null);
  const worker = useRef(null);
  const version = useRef(0);
  const urls = useRef({});
  const busy = progress !== null || opening;

  function cancel() {
    ++version.current; worker.current?.terminate(); worker.current = null;
    setProgress(null); setOpening(false);
  }
  function clearResult() {
    if (urls.current.result) URL.revokeObjectURL(urls.current.result);
    delete urls.current.result; setResult(null);
  }
  useEffect(() => () => {
    ++version.current; worker.current?.terminate();
    Object.values(urls.current).forEach(url => URL.revokeObjectURL(url));
  }, []);

  async function open(files, sample = false) {
    cancel(); setDrag(false); setError("");
    if (!sample && files.length !== 1) { setError("Choose one photo at a time."); return; }
    const ticket = version.current;
    setOpening(true);
    let url;
    try {
      let file = files[0];
      if (sample) {
        const response = await fetch(samplePath);
        if (!response.ok) throw new Error("The sample couldn’t be opened. Choose a photo from your device.");
        file = new File([await response.blob()], "Camera study.png", { type: "image/png" });
      }
      await inspectPhoto(file);
      if (ticket !== version.current) return;
      const image = new Image();
      url = URL.createObjectURL(file); image.src = url;
      await image.decode();
      checkDimensions(image.naturalWidth, image.naturalHeight);
      if (ticket !== version.current) return;
      if (urls.current.source) URL.revokeObjectURL(urls.current.source);
      urls.current.source = url; url = null;
      clearResult(); setStrokes([]); setTool(null); setStrength(.8); setAutomatic(sample); setNeutral(null); setDetail(false);
      setPhoto({ file, url: image.src, image, width: image.naturalWidth, height: image.naturalHeight, sample });
    } catch (err) {
      if (ticket === version.current) setError(err.name === "EncodingError" ? "This photo couldn’t be decoded. Try another copy." : err.message);
    } finally {
      if (url) URL.revokeObjectURL(url);
      if (ticket === version.current) setOpening(false);
    }
  }

  function enhance() {
    if (!photo || busy) return;
    const ticket = ++version.current;
    const options = { width: photo.width, height: photo.height, strength, automatic, strokes, neutral, detail };
    setProgress(0); setTool(null); setError("");
    function failed(message) {
      if (ticket !== version.current) return;
      cancel(); setError(message);
    }
    try {
      const job = new Worker(new URL("./restoration.worker.js", import.meta.url), { type: "module" });
      worker.current = job;
      job.onerror = () => failed("The enhancer stopped. Try again or choose a smaller photo.");
      job.onmessage = async ({ data }) => {
        if (ticket !== version.current) return;
        if (data.error) { failed(data.error); return; }
        if (data.progress !== undefined) { setProgress(data.progress); return; }
        try {
          if (data.needsPixels) {
            const { canvas, context } = fallbackCanvas(photo.width, photo.height);
            context.drawImage(photo.image, 0, 0);
            const pixels = context.getImageData(0, 0, photo.width, photo.height).data;
            canvas.width = 1;
            job.postMessage({ ...options, pixels }, [pixels.buffer]);
            return;
          }
          let blob = data.blob;
          if (data.pixels) {
            const { canvas, context } = fallbackCanvas(data.width, data.height);
            context.putImageData(new ImageData(data.pixels, data.width, data.height), 0, 0);
            blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
            canvas.width = 1;
          }
          if (ticket !== version.current) return;
          if (!blob?.size) throw new Error("The PNG couldn’t be created. Try a smaller photo.");
          clearResult(); urls.current.result = URL.createObjectURL(blob);
          setResult({ url: urls.current.result, ...data.stats });
          cancel();
        } catch (err) { failed(err.message); }
      };
      job.postMessage({ ...options, file: photo.file });
    } catch { failed("The enhancer couldn’t start. Reopen this tab in a current browser and try again."); }
  }

  function remove() {
    cancel(); clearResult(); setPhoto(null); setStrokes([]); setTool(null); setError("");
    if (urls.current.source) URL.revokeObjectURL(urls.current.source);
    delete urls.current.source;
  }
  function pickNeutral([x, y]) {
    try {
      const left = Math.max(0, x-2), top = Math.max(0, y-2);
      const w = Math.min(photo.width, x+3)-left, h = Math.min(photo.height, y+3)-top;
      const { context } = fallbackCanvas(w, h);
      context.drawImage(photo.image, left, top, w, h, 0, 0, w, h);
      setNeutral(sampleNeutral(context.getImageData(0, 0, w, h).data));
      clearResult(); setTool(null); setError("");
    } catch (err) { setError(err.message); }
  }
  const choose = () => input.current?.click();
  const download = result && !tool && <a className="ps-btn ps-primary" href={result.url}
    download={`${photo.file.name.replace(/\.[^.]+$/, "")}-enhanced.png`}><Download />Download PNG</a>;
  return <section className="ps-enhancer" aria-label="Photo enhancer">
    <input hidden type="file" accept="image/jpeg,image/png,image/webp" aria-label="Choose a photo to enhance" ref={input}
      onChange={e => { const files = Array.from(e.target.files); e.target.value = ""; if (files.length) open(files); }} />
    <Notice error>{error}</Notice>
    {!photo ? <div className={`ps-drop ps-restore-drop ${drag ? "is-dragging" : ""}`}
      onDragOver={e => { e.preventDefault(); setDrag(true); }}
      onDragLeave={e => { if (!e.currentTarget.contains(e.relatedTarget)) setDrag(false); }}
      onDrop={e => { e.preventDefault(); open(Array.from(e.dataTransfer.files)); }}>
      <div className="ps-drop-copy"><ImagePlus className="ps-upload-icon" aria-hidden="true" />
        <h2>Restore a photograph</h2>
        <p>Drop a photo here to bring back faded contrast, soften grain, or mend a scratch.</p>
        <div className="ps-upload-row"><button type="button" className="ps-btn ps-primary" disabled={opening} onClick={choose}>
          {opening ? <Spin /> : <Upload />}{opening ? "Opening photo…" : "Choose photo"}</button>
          <button type="button" className="ps-link" disabled={opening} onClick={() => open([], true)}>Try the sample<ArrowRight /></button></div>
        <small>JPG, PNG or WebP · Up to 24 MP and 40 MiB</small>
      </div>
      <figure className="ps-sample-print"><img src={samplePath} alt="A faded black-and-white photograph of a man at a tripod-mounted camera" />
        <figcaption>Sample print · simulated wear</figcaption></figure>
    </div> : <>
      <div className="ps-enhancer-file"><div><h2>{photo.sample ? "Camera study" : photo.file.name}</h2>
        <small>{photo.sample ? "Sample print · simulated wear · " : ""}{photo.width.toLocaleString()} × {photo.height.toLocaleString()} px</small></div>
        <div className={`ps-actions ${download ? "has-download" : ""}`}>{download && <span className="ps-mobile-export">{download}</span>}
          <button className="ps-btn ps-change-photo" onClick={choose} disabled={busy} aria-label="Change photo" title="Change photo"><ImagePlus /><span>Change photo</span></button>
          <button className="ps-icon" onClick={remove} title="Remove photo" aria-label="Remove photo"><X /></button></div></div>
      <div className="ps-restore-workbench">
        <PhotoPreview key={photo.url} photo={photo} result={result} tool={tool} strokes={strokes} brush={brush} onPick={pickNeutral}
          onMark={mark => { clearResult(); setStrokes(items => [...items, mark]); }} />
        <div className="ps-restore-controls">
          <h3><SlidersHorizontal aria-hidden="true" />Restoration</h3>
          <fieldset disabled={busy}><label className="ps-field">Tone &amp; grain
            <select value={strength} onChange={e => { setStrength(Number(e.target.value)); clearResult(); }}>
              <option value="0">Off</option><option value="0.45">Gentle</option><option value="0.8">Balanced</option><option value="1">Strong</option>
            </select></label>
            <label className="ps-auto-repair"><input type="checkbox" checked={automatic} onChange={e => { setAutomatic(e.target.checked); clearResult(); }} />Find fine scratches</label>
            <small>Check automatic repairs around hair and handwriting.</small>
            <div className="ps-brush-tools"><button className="ps-btn" aria-pressed={tool === "brush"} onClick={() => setTool(tool === "brush" ? null : "brush")}>
              {tool === "brush" ? <Check /> : <Brush />}{tool === "brush" ? "Done marking" : "Mark damage"}</button>
              {!!strokes.length && <button className="ps-icon" aria-label="Undo last mark" title="Undo last mark"
                onClick={() => { clearResult(); setStrokes(items => items.slice(0, -1)); }}><Undo2 /></button>}</div>
            {tool === "brush" && <><label className="ps-field">Brush width<select value={brush} onChange={e => setBrush(Number(e.target.value))}>
              {[2, 6, 12, 24].map(n => <option key={n} value={n}>{n} px</option>)}</select></label>
              <small id="ps-brush-help">Paint over a scratch. With a keyboard, focus the photo, move with the arrow keys and press Space to mark.</small></>}
            {!!strokes.length && <small>{strokes.length} {strokes.length === 1 ? "mark" : "marks"} to repair</small>}
            <details className="ps-fine-controls" onToggle={e => { if (!e.currentTarget.open && tool === "neutral") setTool(null); }}>
              <summary>Fine adjustments</summary>
              <label className="ps-auto-repair"><input type="checkbox" checked={detail}
                onChange={e => { setDetail(e.target.checked); clearResult(); }} />Sharpen soft detail</label>
              <div className="ps-brush-tools"><button className="ps-btn" aria-pressed={tool === "neutral"}
                onClick={() => setTool(tool === "neutral" ? null : "neutral")}><Pipette />{tool === "neutral" ? "Cancel picking" : neutral ? "Change neutral point" : "Pick neutral point"}</button>
                {neutral && <button className="ps-icon" aria-label="Reset neutral point" title="Reset neutral point"
                  onClick={() => { setNeutral(null); clearResult(); setTool(null); }}><X /></button>}</div>
              <small id="ps-neutral-help">{tool === "neutral" ? "Choose a spot in the photo that was originally gray. Use the arrow keys and Space for a keyboard selection." :
                "A known gray spot can correct a color cast."}</small>
            </details>
          </fieldset>
          <div className="ps-restore-action">
            {download ? <><div className="ps-desktop-export">{download}</div>
              <small role="status">{result.changed ? "Enhanced copy ready at full size." : "The settings kept the original pixels."}
                {automatic || strokes.length ? ` ${result.repaired.toLocaleString()} pixels repaired.` : ""}</small></> :
              <button type="button" className="ps-btn ps-primary" onClick={enhance} disabled={busy || (!strength && !automatic && !strokes.length && !neutral && !detail)}>
                {busy ? <Spin /> : <SlidersHorizontal />}{opening ? "Opening photo…" : progress === null ? "Enhance photo" : progress >= 95 ? "Preparing PNG…" : `Enhancing… ${progress}%`}</button>}
            {progress !== null && <><progress aria-label="Enhancement progress" value={progress} max={100} />
              <button className="ps-link" onClick={cancel}>Cancel enhancement</button></>}
          </div>
        </div>
      </div>
    </>}
  </section>;
}
