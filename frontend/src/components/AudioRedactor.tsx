import { useEffect, useRef, useState } from "react";
import { getJobStatus, startRedaction, type JobStatus, type RedactResponse } from "../api";
import DropZone, { isWav } from "./DropZone";
import JobProgress from "./JobProgress";
import Waveform from "./Waveform";
import { typeLabel } from "../labels";

type Status = "idle" | "processing" | "done" | "error";

const POLL_MS = 1000;
const sleep = (ms: number, signal: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    const t = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => {
      clearTimeout(t);
      reject(new DOMException("Aborted", "AbortError"));
    });
  });

const fmt = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toFixed(2).padStart(5, "0")}`;

export default function AudioRedactor() {
  const [file, setFile] = useState<File | null>(null);
  const [originalUrl, setOriginalUrl] = useState<string | null>(null);
  const [result, setResult] = useState<RedactResponse | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);
  const [paddingMs, setPaddingMs] = useState(75);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [startedAt, setStartedAt] = useState(0);
  const polling = useRef<AbortController | null>(null);

  // Stop polling if the component goes away.
  useEffect(() => () => polling.current?.abort(), []);

  // Local object URL for the "before" waveform.
  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setOriginalUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const onFile = (f: File) => {
    setFile(f);
    setResult(null);
    setError(null);
    setStatus("idle");
  };

  const process = async () => {
    if (!file) return;
    polling.current?.abort();
    const ctrl = new AbortController();
    polling.current = ctrl;

    setStatus("processing");
    setError(null);
    setResult(null);
    setJob(null);
    setStartedAt(Date.now());
    try {
      const jobId = await startRedaction(file, paddingMs);
      for (;;) {
        const s = await getJobStatus(jobId, ctrl.signal);
        setJob(s);
        if (s.state === "done" && s.result) {
          setResult(s.result);
          setStatus("done");
          return;
        }
        if (s.state === "error") throw new Error(s.error ?? "Processing failed");
        await sleep(POLL_MS, ctrl.signal);
      }
    } catch (e) {
      if (ctrl.signal.aborted) return;
      setError(e instanceof Error ? e.message : String(e));
      setStatus("error");
    }
  };

  return (
    <>
      <DropZone
        onFile={onFile}
        disabled={status === "processing"}
        accept=".wav,audio/wav"
        validate={(f) => (isWav(f) ? null : "Please choose a .wav file")}
        prompt="Drag & drop a WAV file here, or click to browse"
      />

      {file && originalUrl && (
        <>
          <div className="controls">
            <span className="filename">{file.name}</span>
            <label>
              Padding: {paddingMs} ms
              <input
                type="range"
                min={0}
                max={200}
                step={5}
                value={paddingMs}
                onChange={(e) => setPaddingMs(Number(e.target.value))}
                disabled={status === "processing"}
              />
            </label>
            <button onClick={process} disabled={status === "processing"}>
              {status === "processing" ? "Processing…" : "Redact"}
            </button>
          </div>

          <Waveform title="Original" url={originalUrl} regions={result?.redactions} />
        </>
      )}

      {status === "processing" && <JobProgress status={job} startedAt={startedAt} />}

      {error && <p className="error">{error}</p>}

      {result && (
        <>
          <Waveform title="Redacted" url={result.audio_url} color="#2fa36b" />

          <div className="actions">
            <a href={result.audio_url} download>
              Download redacted WAV
            </a>
            <a href={result.log_url} download={`redaction-log-${result.job_id.slice(0, 8)}.json`}>
              Download redaction log (JSON)
            </a>
            <a href={result.csv_url} download={`redactions-${result.job_id.slice(0, 8)}.csv`}>
              Download redactions (CSV)
            </a>
          </div>

          <h2>Redactions ({result.redactions.length})</h2>
          {result.redactions.length === 0 ? (
            <p>No names, addresses or postcodes detected.</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>Redacted text</th>
                  <th>Type</th>
                  <th>Score</th>
                  <th>Spoken</th>
                  <th>Muted</th>
                </tr>
              </thead>
              <tbody>
                {result.redactions.map((r, i) => (
                  <tr key={i}>
                    <td>{r.text}</td>
                    <td>{typeLabel(r.entity_type)}</td>
                    <td>{r.score.toFixed(2)}</td>
                    <td>
                      {fmt(r.start)} – {fmt(r.end)}
                    </td>
                    <td>
                      {fmt(r.padded_start)} – {fmt(r.padded_end)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          <details>
            <summary>Transcript</summary>
            <p className="transcript">{result.transcript}</p>
          </details>
        </>
      )}
    </>
  );
}
