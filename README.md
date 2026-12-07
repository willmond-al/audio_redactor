# audio_redactor

Upload a WAV file. The app finds spoken names, street addresses and UK postcodes and mutes them, then gives you back the redacted audio plus a JSON log and a CSV report of what was removed. While it runs, the page shows the current stage and a progress bar.

There's also a **Text file** tab. Upload any text file (a transcript, notes, an email) and it runs the same detection, replacing each item with `[NAME]`, `[ADDRESS]` or `[POSTCODE]`. You get back the redacted text, plus a JSON log and a CSV listing each redaction with its line and column.

```
frontend/  React + Vite + wavesurfer.js (drag-and-drop upload, before/after waveforms)
backend/   FastAPI + WhisperX + Presidio + NumPy/soundfile
```

## Pipeline

1. **Transcribe + align** ([transcribe.py](backend/app/transcribe.py)). WhisperX runs Whisper, then uses forced alignment to get word-level start/end times. Words left without timestamps (often numerals) borrow the boundaries of the words next to them.
2. **NER** ([ner.py](backend/app/ner.py)). The words are joined into a transcript, keeping each word's character offsets. Presidio then flags:
   - `PERSON`: names, found by spaCy `en_core_web_trf` or a Hugging Face BERT model (`dslim/bert-base-NER`).
   - `STREET_ADDRESS` ([recognizers.py](backend/app/recognizers.py)):
     - **Streets:** an optional flat/unit, an optional house number (`12`, `12a`, `22-24`, or in words), 1–3 capitalised words, then one of about 100 UK street types (Street, Road, Mews, Close, Croft, Wynd, Paddocks…). For example "Flat 3, 12 Queen's Gate Mews" or "Station Road".
     - **Named buildings:** words like Cottage, Farm, Rectory or Mansions match on their own ("Apple Tree Farm"). Words that also appear in other names, like House, Hall or Lodge, only count with a number or a street after them. So "Ivy House, 3 High Street" matches, but "the Opera House" doesn't.
     - **Avoiding everyday phrases:** without a house number, a phrase starting with "The", "My" and similar only counts if its last word is clearly a street word. So "The Mews" matches, but "The End" doesn't.
   - `UK_POSTCODE` ([recognizers.py](backend/app/recognizers.py)): full postcodes, however Whisper splits them into words. For example "SW1A 1AA", "sw1a1aa", "S W 1 A 1 A A" or "M one one double A". Presidio's built-in postcode recognizer only matches typed-out codes and scores below the threshold.
3. **Redact** ([redact.py](backend/app/redact.py)). Each entity's character span is mapped to the aligned words it overlaps. The span is padded (75 ms on each side by default) and overlapping ranges are merged. Those ranges are set to zero, with short linear fades just outside them to avoid clicks. The result is written as WAV with soundfile, keeping the original sample format.

## Running

### Backend (Python 3.10–3.12 recommended)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_trf
python -m uvicorn app.main:app --reload --port 8000
```

Run `python -m uvicorn` with the venv active (or `.venv/bin/python -m uvicorn ...`). A bare `uvicorn` can resolve to a global install, such as Anaconda's, which doesn't have the project's packages and fails with `No module named 'soundfile'`.

The commands above have no trailing comments on purpose: zsh doesn't treat `#` as a comment by default, so pasted comments get passed on as arguments.

WhisperX needs `ffmpeg` on your PATH (`brew install ffmpeg`). The first request downloads the models, so it will be slow.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server proxies `/api` to port 8000.

### Tests

```bash
cd backend && pytest
```

These cover timestamp mapping, padding, interval merging, fades, the CSV report and the background job flow. They don't need the ML models.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/redact?padding_ms=75` | multipart `file` (WAV). Starts a background job and returns `202` with `job_id` and `status_url` |
| `GET` | `/api/jobs/{id}` | job status: `state` (`queued`/`running`/`done`/`error`), `stage`, `stage_label`, overall `progress` (0–1), `stage_progress`, `error`, and `result` (the redaction log plus `audio_url`, `log_url`, `csv_url`) once done |
| `GET` | `/api/jobs/{id}/audio` | redacted WAV |
| `GET` | `/api/jobs/{id}/log` | JSON redaction log |
| `GET` | `/api/jobs/{id}/log.csv` | CSV report: one row per redaction, with spoken and muted times as `HH:MM:SS.mmm` and in seconds |
| `POST` | `/api/redact-text` | multipart `file` (any text file, up to `MAX_TEXT_MB`). Returns the redacted text, the redactions (with `line`, `column`, char `start`/`end`) and `text_url`, `log_url`, `csv_url` |
| `GET` | `/api/text-jobs/{id}/text` | redacted text file. Original line endings are kept |
| `GET` | `/api/text-jobs/{id}/log` | JSON redaction log |
| `GET` | `/api/text-jobs/{id}/log.csv` | CSV: one row per redaction, with line and column |
| `GET` | `/api/health` | health check |

Each entry in the log looks like this:

```json
{ "text": "John Smith", "entity_type": "PERSON", "score": 0.85,
  "start": 1.24, "end": 1.98, "padded_start": 1.165, "padded_end": 2.055 }
```

## Configuration (env vars)

| Var | Default | Notes |
|---|---|---|
| `WHISPER_MODEL` | `large-v2` | e.g. `small`, `medium` for speed |
| `DEVICE` / `COMPUTE_TYPE` | `cpu` / `int8` | use `cuda` / `float16` on GPU |
| `WHISPER_THREADS` | min(8, CPU cores) | CPU threads for Whisper |
| `WHISPER_BATCH_SIZE` | `4` on CPU, `16` on CUDA | larger is slightly faster but gives fewer progress updates |
| `WHISPER_LANGUAGE` | auto | e.g. `en` |
| `NER_BACKEND` | `spacy` | `spacy` or `transformers` |
| `SPACY_MODEL` / `HF_NER_MODEL` | `en_core_web_trf` / `dslim/bert-base-NER` | |
| `NER_SCORE_THRESHOLD` | `0.5` | |
| `REDACT_ENTITIES` | `PERSON,STREET_ADDRESS,UK_POSTCODE` | comma-separated; any Presidio entity also works, e.g. add `LOCATION` to mute towns and cities |
| `REDACT_PADDING_MS` / `REDACT_FADE_MS` | `75` / `10` | |
| `MAX_UPLOAD_MB` / `MAX_TEXT_MB` | `200` / `10` | upload limits for audio and text files |
| `JOBS_DIR` | `./jobs` | where uploads and outputs are stored |
