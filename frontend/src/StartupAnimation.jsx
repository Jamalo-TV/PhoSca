import { useEffect, useRef, useState } from "react";
import { drawPortalDive, PORTAL_DURATION_MS, PORTAL_FONT } from "./portalDive.js";
import "./startup-animation.css";

const reducedMotion = "(prefers-reduced-motion: reduce)";
const fontSample = `700 32px ${PORTAL_FONT}`;

export function StartupAnimation({ children, label = "Opening PhoSca…", waiting = false }) {
  const [animating, setAnimating] = useState(() => !window.matchMedia(reducedMotion).matches);
  const canvasRef = useRef(null);
  const waitingRef = useRef(waiting);
  const opening = animating || waiting;

  useEffect(() => { waitingRef.current = waiting; }, [waiting]);

  useEffect(() => {
    if (!animating) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    const motion = window.matchMedia(reducedMotion);
    if (!ctx?.roundRect || motion.matches) {
      setAnimating(false);
      return;
    }

    // Start the local font load during the bars and keep one face through the morph.
    document.fonts.load(fontSample, "PhoSca").catch(() => {});
    let font;
    let width = 0;
    let height = 0;
    let painted;
    const observer = new ResizeObserver(([{ contentRect }]) => {
      ({ width, height } = contentRect);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      painted = undefined;
    });
    observer.observe(canvas);

    let elapsed = 0;
    let previous;
    let frame = requestAnimationFrame(tick);
    function tick(now) {
      if (width && height) {
        elapsed += now - (previous ?? now);
        // Hold on the completed wordmark until the app can be revealed.
        if (waitingRef.current) elapsed = Math.min(elapsed, PORTAL_DURATION_MS * 0.5);
        const t = elapsed / PORTAL_DURATION_MS;
        if (t >= 1) {
          setAnimating(false);
          return;
        }
        if (t >= 0.18 && !font) font = document.fonts.check(fontSample, "PhoSca") ? PORTAL_FONT : "Georgia, serif";
        if (t !== painted) {
          drawPortalDive(ctx, width, height, t, font);
          painted = t;
        }
        if (t > 0.96) canvas.style.opacity = (1 - t) / 0.04;
      }
      previous = now;
      frame = requestAnimationFrame(tick);
    }

    function skipMotion(event) {
      if (event.matches) setAnimating(false);
    }
    motion.addEventListener("change", skipMotion);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      motion.removeEventListener("change", skipMotion);
    };
  }, [animating]);

  return <>
    <div inert={opening ? "" : undefined}>{children}</div>
    {opening && <div className="ps-startup" role="status" aria-label={label}>
      {animating ? <canvas ref={canvasRef} aria-hidden="true" /> : <span aria-hidden="true">PhoSca</span>}
    </div>}
  </>;
}
