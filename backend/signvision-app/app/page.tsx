// app/page.tsx
import React from "react";
import Link from "next/link";

export default function HomePage() {
  return (
    <main className="min-h-screen flex items-center justify-center bg-gray-50 p-6">
      <div className="max-w-4xl w-full grid grid-cols-1 md:grid-cols-2 gap-6">
        <Link href="/airpen" className="cursor-pointer p-8 rounded-2xl bg-white shadow-lg hover:shadow-xl transition block">
          <div>
            <h2 className="text-2xl font-bold mb-2">✍️ Air Pen</h2>
            <p className="text-gray-600">Draw in the air — starts local air_pen.py and opens camera window.</p>
          </div>
        </Link>

        <Link href="/word" className="cursor-pointer p-8 rounded-2xl bg-white shadow-lg hover:shadow-xl transition block">
          <div>
            <h2 className="text-2xl font-bold mb-2">🧠 Word Detection</h2>
            <p className="text-gray-600">Sign detection using test.py (hybrid rules + model).</p>
          </div>
        </Link>
      </div>
    </main>
  );
}