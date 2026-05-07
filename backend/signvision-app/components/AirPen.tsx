// components/AirPen.tsx
"use client";
import React, { useRef, useEffect, useState } from "react";

const BACKEND_URL = "http://localhost:8000";

export default function AirPen() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [drawing, setDrawing] = useState(false);
  const [message, setMessage] = useState<string>("Draw here (mouse / finger). Press Commit when done.");
  const [result, setResult] = useState<string>("");

  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    c.width = 640;
    c.height = 360;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = "#000000";
    ctx.lineWidth = 14;
    ctx.lineCap = "round";
  }, []);

  function getCtx() {
    const c = canvasRef.current;
    if (!c) return null;
    return c.getContext("2d");
  }

  function pointerDown(e: React.PointerEvent) {
    const ctx = getCtx();
    if (!ctx) return;
    setDrawing(true);
    const rect = (e.target as HTMLCanvasElement).getBoundingClientRect();
    ctx.beginPath();
    ctx.moveTo(e.clientX - rect.left, e.clientY - rect.top);
    (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId);
  }

  function pointerMove(e: React.PointerEvent) {
    if (!drawing) return;
    const ctx = getCtx();
    if (!ctx) return;
    const rect = (e.target as HTMLCanvasElement).getBoundingClientRect();
    ctx.lineTo(e.clientX - rect.left, e.clientY - rect.top);
    ctx.stroke();
  }

  function pointerUp(e: React.PointerEvent) {
    const ctx = getCtx();
    if (!ctx) return;
    ctx.closePath();
    setDrawing(false);
  }

  function clearCanvas() {
    const c = canvasRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    ctx!.fillStyle = "#ffffff";
    ctx!.fillRect(0, 0, c.width, c.height);
    setResult("");
  }

  async function commitCanvas() {
    const c = canvasRef.current;
    if (!c) return;
    setMessage("Sending to backend...");
    c.toBlob(async (blob) => {
      if (!blob) {
        setMessage("Failed to read canvas");
        return;
      }
      const fd = new FormData();
      fd.append("file", blob, "ink.png");
      try {
        const resp = await fetch(`${BACKEND_URL}/airpen/recognize`, { method: "POST", body: fd });
        if (!resp.ok) {
          const t = await resp.text();
          setMessage("Server error: " + t);
          return;
        }
        const data = await resp.json();
        setResult(data.text || "");
        setMessage("Done — result:");
      } catch (err) {
        console.error(err);
        setMessage("Network error");
      }
    }, "image/png");
  }

  return (
    <div className="bg-white rounded-2xl p-4 shadow-lg">
      <h3 className="text-lg font-semibold mb-2">Air Pen (Browser)</h3>
      <canvas
        ref={canvasRef}
        onPointerDown={pointerDown}
        onPointerMove={pointerMove}
        onPointerUp={pointerUp}
        onPointerLeave={() => setDrawing(false)}
        className="border rounded"
        style={{ touchAction: "none", width: "100%", maxWidth: 640 }}
      />
      <div className="mt-3 flex gap-2">
        <button className="px-3 py-2 rounded bg-indigo-600 text-white" onClick={commitCanvas}>Commit</button>
        <button className="px-3 py-2 rounded bg-gray-200" onClick={clearCanvas}>Clear</button>
      </div>
      <div className="mt-3">
        <div className="text-sm text-gray-600">{message}</div>
        <div className="mt-2 text-xl font-mono">{result}</div>
      </div>
    </div>
  );
}
