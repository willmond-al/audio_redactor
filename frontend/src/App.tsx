import { useState } from "react";
import AudioRedactor from "./components/AudioRedactor";
import TextRedactor from "./components/TextRedactor";

type Mode = "audio" | "text";

export default function App() {
  const [mode, setMode] = useState<Mode>("audio");

  return (
    <main>
      <h1>Redactor</h1>
      <p className="subtitle">
        Finds names, street addresses and postcodes. Mutes them in audio, or replaces them with
        labels in text.
      </p>

      <div className="tabs" role="tablist">
        <button
          role="tab"
          aria-selected={mode === "audio"}
          className={mode === "audio" ? "tab active" : "tab"}
          onClick={() => setMode("audio")}
        >
          Audio file (WAV)
        </button>
        <button
          role="tab"
          aria-selected={mode === "text"}
          className={mode === "text" ? "tab active" : "tab"}
          onClick={() => setMode("text")}
        >
          Text file
        </button>
      </div>

      {/* Both stay mounted so switching tabs doesn't lose a result or a running job. */}
      <div hidden={mode !== "audio"}>
        <AudioRedactor />
      </div>
      <div hidden={mode !== "text"}>
        <TextRedactor />
      </div>
    </main>
  );
}
