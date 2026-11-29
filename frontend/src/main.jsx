import React from "react";
import { createRoot } from "react-dom/client";
import { lazy, Suspense } from "react";
import CustomerApp from "./CustomerApp.jsx";

import { OpeningLoader } from "./TabLoader.jsx";

const Studio = lazy(async () => {
  await import("./styles.css");
  return import("./App.jsx");
});
const isStudio = ["/studio", "/mobile"].some(path => location.pathname === path || location.pathname.startsWith(path + "/"));
const OwnerDashboard = lazy(() => import("./OwnerDashboard.jsx"));
const isOwner = /^\/admin\/?$/.test(location.pathname);

if (import.meta.env.PROD && "serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/service-worker.js").catch(() => {});
  });
} else if ("serviceWorker" in navigator) {
  navigator.serviceWorker.getRegistrations?.().then((registrations) => {
    registrations.forEach((registration) => registration.unregister());
  });
  window.caches?.keys?.().then((keys) => {
    keys.filter((key) => key.startsWith("album-digitizer-")).forEach((key) => caches.delete(key));
  });
}

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <Suspense fallback={<OpeningLoader />}>
      {isOwner ? <OwnerDashboard /> : isStudio ? <Studio /> : <CustomerApp />}
    </Suspense>
  </React.StrictMode>
);
