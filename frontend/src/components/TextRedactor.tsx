import { useState, type ReactNode } from "react";
import { redactText, type TextRedactResponse } from "../api";
import { typeLabel } from "../labels";
import DropZone from "./DropZone";

type Status = "idle" | "processing" | "done" | "error";

const LABEL_RE = /(\[(?:NAME|ADDRESS|POSTCODE)\])/;

/** Redacted text with the [LABEL] replacements highlighted. */
function Highlighted({ text }: { text: string }) {
  const parts: ReactNode[] = text
    .split(LABEL_RE)
    .map((part, i) => (i % 2 === 1 ? <mark key={i}>{part}</mark> : part));
  return <pre className="text-preview">{parts}</pre>;
}

export default function TextRedactor() {
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<TextRedactResponse | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);

  const onFile = (f: File) => {
    setFile(f);
    setResult(null);
    setError(null);
    setStatus("idle");
  };

  const process = async () => {
    if (!file) return;
    setStatus("processing");
    setError(null);
    setResult(null);
    try {
      setResult(await redactText(file));
      setStatus("done");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setStatus("error");
    }
  };

  const id = result?.job_id.slice(0, 8);

  return (
    <>
      <DropZone
        onFile={onFile}
        disabled={status === "processing"}
        prompt="Drag & drop a text file (e.g. a transcript) here, or click to browse"
      />

      {file && (
        <div className="controls">
          <span className="filename">{file.name}</span>
          <button onClick={process} disabled={status === "processing"}>
            {status === "processing" ? "Processing…" : "Redact"}
          </button>
        </div>
      )}

      {status === "processing" && (
        <p className="muted">
          Detecting names, addresses and postcodes… The first run loads the model, which can take a
          little while.
        </p>
      )}

      {error && <p className="error">{error}</p>}

      {result && (
        <>
          <div className="actions">
            <a href={result.text_url} download={`redacted-${id}.txt`}>
              Download redacted text
            </a>
            <a href={result.log_url} download={`redaction-log-${id}.json`}>
              Download redaction log (JSON)
            </a>
            <a href={result.csv_url} download={`redactions-${id}.csv`}>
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
                  <th>Line</th>
                  <th>Column</th>
                </tr>
              </thead>
              <tbody>
                {result.redactions.map((r, i) => (
                  <tr key={i}>
                    <td>{r.text}</td>
                    <td>{typeLabel(r.entity_type)}</td>
                    <td>{r.score.toFixed(2)}</td>
                    <td>{r.line}</td>
                    <td>{r.column}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          <h2>Redacted text</h2>
          <Highlighted text={result.redacted_text} />
        </>
      )}
    </>
  );
}
