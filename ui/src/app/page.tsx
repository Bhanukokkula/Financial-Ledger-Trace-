"use client";

import { useState } from "react";
import { askQuestion } from "@/lib/api";
import { AskResponse } from "@/lib/types";

const SAMPLE_QUESTIONS = [
  "What were Apple's net sales in fiscal year 2025?",
  "What was Coca-Cola's total assets at the end of fiscal 2025?",
  "How much treasury stock did Coca-Cola hold in fiscal year 2025?",
];

export default function Home() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<AskResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!question.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const response = await askQuestion(question);
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-zinc-50 font-sans text-zinc-900">
      <main className="mx-auto max-w-3xl px-6 py-12">
        <h1 className="text-2xl font-semibold tracking-tight">
          Filings Reasoning Engine
        </h1>
        <p className="mt-2 text-sm text-zinc-600">
          Ask a quantitative question about Apple or Coca-Cola&apos;s most recent 10-K.
          Every answer is produced by executed code over cited source cells,
          and the system abstains when it can&apos;t verify the result.
        </p>

        <form onSubmit={handleSubmit} className="mt-6 flex gap-2">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="e.g. What were Apple's net sales in fiscal year 2025?"
            className="flex-1 rounded-md border border-zinc-300 px-3 py-2 text-sm focus:border-zinc-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading}
            className="rounded-md bg-zinc-900 px-4 py-2 text-sm font-medium text-white disabled:opacity-50"
          >
            {loading ? "Asking..." : "Ask"}
          </button>
        </form>

        <div className="mt-3 flex flex-wrap gap-2">
          {SAMPLE_QUESTIONS.map((q) => (
            <button
              key={q}
              onClick={() => setQuestion(q)}
              className="rounded-full border border-zinc-300 px-3 py-1 text-xs text-zinc-600 hover:bg-zinc-100"
            >
              {q}
            </button>
          ))}
        </div>

        {error && (
          <div className="mt-6 rounded-md border border-red-300 bg-red-50 p-4 text-sm text-red-700">
            {error}
          </div>
        )}

        {result && <ResultView result={result} />}
      </main>
    </div>
  );
}

function ResultView({ result }: { result: AskResponse }) {
  const isConfirmed = result.status === "confirmed";

  return (
    <div className="mt-8 space-y-6">
      <div
        className={`rounded-md border p-4 ${
          isConfirmed
            ? "border-green-300 bg-green-50"
            : "border-amber-300 bg-amber-50"
        }`}
      >
        <div className="flex items-center justify-between">
          <span
            className={`text-sm font-semibold ${
              isConfirmed ? "text-green-800" : "text-amber-800"
            }`}
          >
            {isConfirmed ? "Confirmed" : "Abstained — cannot confirm"}
          </span>
          {isConfirmed && result.final_answer !== null && (
            <span className="text-lg font-semibold text-green-900">
              {result.final_answer.toLocaleString()}
            </span>
          )}
        </div>
        {!isConfirmed && result.abstain_reason && (
          <p className="mt-2 text-sm text-amber-800">{result.abstain_reason}</p>
        )}
      </div>

      {result.code && (
        <div>
          <h2 className="text-sm font-semibold text-zinc-700">Generated program</h2>
          <pre className="mt-2 overflow-x-auto rounded-md bg-zinc-900 p-4 text-xs text-zinc-100">
            {result.code}
          </pre>
        </div>
      )}

      {result.source_cells.length > 0 && (
        <div>
          <h2 className="text-sm font-semibold text-zinc-700">Source cells</h2>
          <table className="mt-2 w-full border-collapse text-sm">
            <thead>
              <tr className="border-b border-zinc-300 text-left text-zinc-500">
                <th className="py-1 pr-3">Ticker</th>
                <th className="py-1 pr-3">Label</th>
                <th className="py-1 pr-3">Value</th>
                <th className="py-1 pr-3">Period</th>
                <th className="py-1 pr-3">Statement</th>
              </tr>
            </thead>
            <tbody>
              {result.source_cells.map((cell) => (
                <tr key={cell.cell_id} className="border-b border-zinc-100">
                  <td className="py-1 pr-3 font-medium">{cell.ticker}</td>
                  <td className="py-1 pr-3">{cell.label}</td>
                  <td className="py-1 pr-3">
                    {cell.value.toLocaleString()} {cell.unit}
                  </td>
                  <td className="py-1 pr-3 text-zinc-500">
                    {cell.period_start ? `${cell.period_start} – ` : ""}
                    {cell.period_end}
                  </td>
                  <td className="py-1 pr-3 text-zinc-500">{cell.statement}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div>
        <h2 className="text-sm font-semibold text-zinc-700">Verification checks</h2>
        <ul className="mt-2 space-y-1 text-sm">
          {Object.entries(result.verification.checks).map(([check, passed]) => (
            <li key={check} className="flex items-center gap-2">
              <span className={passed ? "text-green-600" : "text-red-600"}>
                {passed ? "✓" : "✗"}
              </span>
              <span className="text-zinc-600">{check.replace(/_/g, " ")}</span>
            </li>
          ))}
        </ul>
        {result.verification.reasons.length > 0 && (
          <ul className="mt-2 list-inside list-disc text-sm text-zinc-500">
            {result.verification.reasons.map((reason, i) => (
              <li key={i}>{reason}</li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
