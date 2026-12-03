import React, { useCallback, useState } from "react";
import { createRoot } from "react-dom/client";
import Enterprise from "./enterprise.jsx";
import { StartupAnimation } from "./StartupAnimation.jsx";

function DesktopApp() {
  const [waiting, setWaiting] = useState(true);
  const ready = useCallback(() => setWaiting(false), []);
  return <StartupAnimation label="PhoSca wird geladen…" waiting={waiting}>
    <Enterprise onReady={ready} />
  </StartupAnimation>;
}

createRoot(document.getElementById("root")).render(
  <React.StrictMode><DesktopApp /></React.StrictMode>,
);
