import { useRef, useState, type DragEvent } from "react";

interface Props {
  onFile: (file: File) => void;
  disabled?: boolean;
  /** Value for the file picker's accept attribute; omit to allow any file. */
  accept?: string;
  /** Return an error message to reject a file, or null to accept it. */
  validate?: (file: File) => string | null;
  prompt?: string;
}

export const isWav = (f: File) => f.name.toLowerCase().endsWith(".wav") || f.type.includes("wav");

export default function DropZone({
  onFile,
  disabled,
  accept: acceptAttr,
  validate,
  prompt = "Drag & drop a file here, or click to browse",
}: Props) {
  const [over, setOver] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  const accept = (file?: File) => {
    if (!file) return;
    const problem = validate?.(file) ?? null;
    if (problem) {
      setError(problem);
      return;
    }
    setError(null);
    onFile(file);
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    if (!disabled) accept(e.dataTransfer.files[0]);
  };

  return (
    <div
      className={`dropzone${over ? " over" : ""}${disabled ? " disabled" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={onDrop}
      onClick={() => !disabled && input.current?.click()}
      role="button"
      tabIndex={0}
    >
      <input
        ref={input}
        type="file"
        accept={acceptAttr}
        hidden
        onChange={(e) => {
          accept(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
      <p>{prompt}</p>
      {error && <p className="error">{error}</p>}
    </div>
  );
}
