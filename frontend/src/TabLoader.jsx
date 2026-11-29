import React, { useEffect, useState } from "react";
import "./tab-loader.css";

export function OpeningLoader({ children = "Opening PhoSca…" }) {
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setVisible(true), 250);
    return () => clearTimeout(timer);
  }, []);

  if (!visible) return null;
  return <div className="ps-opening-mark" role="status" aria-label={children}>
    <img src="/icon.svg" width="40" height="40" alt="" />
  </div>;
}
