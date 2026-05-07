// components/CameraCard.tsx
"use client";

import React, { useEffect, useRef, useState } from "react";

const BACKEND_URL = "http://localhost:8000";
const PREDICT_ROUTE = "/predict-sign";

type Prediction = { idx: number; conf: number };

export default function CameraCard() {
  console.log("CameraCard loaded - v3");
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [running, setRunning] = useState(false);
  const [lastPrediction, setLastPrediction] = useState<Prediction | null>(null);

  useEffect(() => {
    let mounted = true;
    async function startCamera() {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
        if (mounted && videoRef.current) videoRef.current.srcObject = stream;
      } catch (err) {
        console.error("Camera error:", err);
        const t = document.getElementById("transcript");
        if (t) {
          const p = document.createElement("div");
          p.className = "py-1 text-sm text-red-500";
          p.textContent = `Camera error: ${String(err)}`;
          t.prepend(p);
        }
      }
    }
    startCamera();
    return () => {
      mounted = false;
      const stream = videoRef.current?.srcObject as MediaStream | undefined;
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  useEffect(() => {
    let raf = 0;
    let lastSend = 0;
    const intervalMs = 400;
    async function tick() {
      if (!running) return;
      const now = performance.now();
      if (now - lastSend >= intervalMs) {
        lastSend = now;
        await sendFrame();
      }
      raf = requestAnimationFrame(tick);
    }
    if (running) raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [running]);

  async function sendFrame(): Promise<void> {
    const v = videoRef.current, c = canvasRef.current;
    if (!v || !c) return;
    const w = 64, h = 64;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    try { ctx.drawImage(v, 0, 0, w, h); } catch (e) { console.error(e); return; }
    const blob: Blob | null = await new Promise((resolve) => c.toBlob((b) => resolve(b), "image/jpeg", 0.8));
    if (!blob) return;
    const fd = new FormData(); fd.append("file", blob, "frame.jpg");

    async function doFetch() {
      try {
        const resp = await fetch(`${BACKEND_URL}${PREDICT_ROUTE}`, { method: "POST", body: fd });
        if (!resp.ok) { const txt = await resp.text(); console.warn("HTTP", resp.status, txt); return null; }
        return await resp.json();
      } catch (err) { console.error("Fetch error", err); return null; }
    }

    let data = await doFetch();
    if (!data) { data = await doFetch(); }
    if (!data) {
      const t = document.getElementById("transcript");
      if (t) { const p = document.createElement("div"); p.className="py-1 text-sm text-red-500"; p.textContent="Failed to reach backend"; t.prepend(p); }
      return;
    }

    const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let finalLetter = "-", confVal = 0;
    if (typeof data.letter === "string" && data.letter.length) { finalLetter = data.letter; confVal = data.confidence || 0; }
    else if (typeof data.pred_idx !== "undefined") { const pIdx = Number(data.pred_idx); finalLetter = (Number.isFinite(pIdx) && pIdx>=0 && pIdx<alphabet.length)?alphabet[pIdx]:String(pIdx); confVal = data.confidence || 0; }
    else if (typeof data.model === "string" && data.model.length) { finalLetter = data.model; confVal = data.confidence || 0; }

    const numConf = Number.isFinite(confVal) ? confVal : 0;
    const idxBadge = alphabet.indexOf(finalLetter);
    setLastPrediction({ idx: idxBadge >= 0 ? idxBadge : -1, conf: numConf });

    const t = document.getElementById("transcript");
    if (t) {
      const p = document.createElement("div");
      p.className = "py-1 text-sm flex items-center justify-between";
      p.innerHTML = `<span>Letter: <strong>${finalLetter}</strong></span><span class="text-xs text-gray-500">${(numConf*100).toFixed(1)}%</span>`;
      t.prepend(p);
    }
  }

  async function sendSingleFrame() { await sendFrame(); }

  return (
    <div className="bg-white rounded-2xl p-4 shadow-lg">
      <h2 className="text-xl font-semibold mb-3">Live Demo</h2>
      <div className="relative">
        <video ref={videoRef} autoPlay muted playsInline className="w-full rounded-lg bg-black" style={{ maxHeight: 420 }} />
        <div className="absolute bottom-3 left-3 bg-black/40 text-white px-3 py-1 rounded">
          {lastPrediction ? `Pred: ${lastPrediction.idx} · ${Math.round(lastPrediction.conf * 100)}%` : "No prediction yet"}
        </div>
      </div>
      <div className="mt-3 flex gap-3">
        <button onClick={() => setRunning((s) => !s)} className={`px-3 py-2 rounded ${running ? "bg-red-500 text-white":"bg-green-600 text-white"}`}>{running?"Stop":"Start"}</button>
        <button onClick={sendSingleFrame} className="px-3 py-2 rounded bg-gray-200">Send single frame</button>
      </div>
      <canvas ref={canvasRef} width={64} height={64} style={{ display: "none" }} />
    </div>
  );
}