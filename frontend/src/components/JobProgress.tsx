import { useEffect, useState } from "react";
import type { JobStatus } from "../api";

interface Props {
  status: JobStatus | null; // null while the file is still uploading
  startedAt: number;
}

const STEPS: [string, string][] = [
  ["loading", "Load models"],
  ["transcribing", "Transcribe"],
  ["aligning", "Align words"],
  ["detecting", "Detect names"],
  ["muting", "Mute audio"],
];

const fmtElapsed = (ms: number) => {
  const s = Math.floor(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

export default function JobProgress({ status, startedAt }: Props) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);

  const stage = status?.stage ?? "uploading";
  const label = status ? status.stage_label : "Uploading file";
  const pct = Math.round((status?.progress ?? 0) * 100);
  const stagePct = status?.stage_progress;
  const current = STEPS.findIndex(([key]) => key === stage);

  return (
    <section className="job-progress" aria-live="polite">
      <div className="job-progress-header">
        <strong>
          {label}
          {stagePct != null && ` (${Math.round(stagePct * 100)}%)`}
          …
        </strong>
        <span className="muted">
          {pct}% · {fmtElapsed(now - startedAt)} elapsed
        </span>
      </div>

      <div
        className="progress-track"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
      >
        <div className="progress-fill" style={{ width: `${Math.max(pct, 2)}%` }} />
      </div>

      <ol className="steps">
        {STEPS.map(([key, name], i) => (
          <li
            key={key}
            className={current < 0 ? "" : i < current ? "done" : i === current ? "active" : ""}
          >
            {name}
          </li>
        ))}
      </ol>

      {stage === "loading" && (
        <p className="muted hint">
          The first run downloads and loads the models, which can take several minutes.
        </p>
      )}
      {stage === "transcribing" && (
        <p className="muted hint">
          Transcription is the slow step. It first scans the whole file for speech (no
          percentage yet), then transcribes it in batches, updating the percentage after each.
        </p>
      )}
    </section>
  );
}
