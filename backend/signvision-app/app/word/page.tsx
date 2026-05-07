// app/word/page.tsx
"use client";
import React, { useState } from "react";

const BACKEND = "http://localhost:8000";

export default function WordPage() {
  const [running, setRunning] = useState<boolean>(false);
  const [log, setLog] = useState<string>("");

  async function start() {
    try {
      const resp = await fetch(`${BACKEND}/run-script`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: "word_detect" }),
      });
      const j = await resp.json();
      if (resp.ok && j.ok) setRunning(true);
      else alert("Start failed: " + JSON.stringify(j));
    } catch (e) {
      alert("Start request failed: " + String(e));
    }
  }

  async function stop() {
    try {
      const resp = await fetch(`${BACKEND}/stop-script`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: "word_detect" }),
      });
      const j = await resp.json();
      if (resp.ok && j.ok) setRunning(false);
      else alert("Stop failed: " + JSON.stringify(j));
    } catch (e) {
      alert("Stop request failed: " + String(e));
    }
  }

  async function tail() {
    try {
      const r = await fetch(`${BACKEND}/script-logs?name=word_detect&lines=200`);
      const j = await r.json();
      setLog(j.log || "");
    } catch (e) {
      setLog("Failed to read logs: " + String(e));
    }
  }

  async function check() {
    try {
      const r = await fetch(`${BACKEND}/script-status?name=word_detect`);
      const j = await r.json();
      setRunning(j.running || false);
    } catch (e) {
      alert("Status failed: " + String(e));
    }
  }

  return (
    <main className="p-6 min-h-screen bg-gray-50">
      <div className="max-w-3xl mx-auto bg-white rounded-2xl p-6 shadow">
        <h1 className="text-2xl font-bold mb-4">Word Detection (local)</h1>

        <div className="flex gap-3 mb-4">
          <button onClick={start} className="px-4 py-2 bg-green-600 text-white rounded">Start</button>
          <button onClick={stop} className="px-4 py-2 bg-red-500 text-white rounded">Stop</button>
          <button onClick={check} className="px-4 py-2 bg-gray-200 rounded">Status</button>
          <button onClick={tail} className="px-4 py-2 bg-indigo-600 text-white rounded">Tail Log</button>
        </div>

        <div className="mb-2">Running: <strong>{String(running)}</strong></div>

        <pre className="bg-black text-white p-3 rounded h-72 overflow-auto">{log || "Logs will appear here"}</pre>
        <p className="text-sm text-gray-500 mt-3">Note: Starting the script will open the native OpenCV window on this machine.</p>
      </div>
    </main>
  );
}