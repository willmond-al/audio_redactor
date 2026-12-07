export interface Redaction {
  text: string;
  entity_type: string;
  score: number;
  start: number;
  end: number;
  padded_start: number;
  padded_end: number;
}

export interface RedactResponse {
  job_id: string;
  filename: string;
  duration: number;
  language: string | null;
  transcript: string;
  redactions: Redaction[];
  settings: Record<string, unknown>;
  audio_url: string;
  log_url: string;
  csv_url: string;
}

export type JobState = "queued" | "running" | "done" | "error";

export interface JobStatus {
  job_id: string;
  filename: string;
  state: JobState;
  stage: string;
  stage_label: string;
  progress: number; // overall, 0..1
  stage_progress: number | null; // within the current stage, if known
  error: string | null;
  result: RedactResponse | null;
}

async function errorDetail(res: Response): Promise<string> {
  try {
    return (await res.json()).detail ?? res.statusText;
  } catch {
    return res.statusText;
  }
}

/** Upload a file and start a background redaction job. Returns the job id. */
export async function startRedaction(file: File, paddingMs?: number): Promise<string> {
  const body = new FormData();
  body.append("file", file);
  const qs = paddingMs !== undefined ? `?padding_ms=${paddingMs}` : "";

  const res = await fetch(`/api/redact${qs}`, { method: "POST", body });
  if (!res.ok) throw new Error(`Upload failed (${res.status}): ${await errorDetail(res)}`);
  return (await res.json()).job_id;
}

export async function getJobStatus(jobId: string, signal?: AbortSignal): Promise<JobStatus> {
  const res = await fetch(`/api/jobs/${jobId}`, { signal });
  if (res.status === 404) {
    throw new Error("The server no longer knows about this job (was the backend restarted?). Please try again.");
  }
  if (!res.ok) throw new Error(`Status check failed (${res.status}): ${await errorDetail(res)}`);
  return res.json();
}

// --- text files ---------------------------------------------------------------

export interface TextRedaction {
  text: string;
  entity_type: string;
  score: number;
  start: number;
  end: number;
  line: number;
  column: number;
}

export interface TextRedactResponse {
  job_id: string;
  filename: string;
  char_count: number;
  line_count: number;
  redactions: TextRedaction[];
  settings: Record<string, unknown>;
  redacted_text: string;
  text_url: string;
  log_url: string;
  csv_url: string;
}

export async function redactText(file: File): Promise<TextRedactResponse> {
  const body = new FormData();
  body.append("file", file);
  const res = await fetch("/api/redact-text", { method: "POST", body });
  if (!res.ok) throw new Error(`Redaction failed (${res.status}): ${await errorDetail(res)}`);
  return res.json();
}
