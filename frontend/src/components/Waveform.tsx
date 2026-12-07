import { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import RegionsPlugin from "wavesurfer.js/dist/plugins/regions.esm.js";
import type { Redaction } from "../api";

interface Props {
  title: string;
  url: string;
  regions?: Redaction[];
  color?: string;
}

const NO_REGIONS: Redaction[] = [];

export default function Waveform({ title, url, regions = NO_REGIONS, color = "#4f7cff" }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const ws = useRef<WaveSurfer | null>(null);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!container.current) return;
    const regionsPlugin = RegionsPlugin.create();
    const instance = WaveSurfer.create({
      container: container.current,
      url,
      height: 96,
      waveColor: color,
      progressColor: "#1d2b5c",
      cursorColor: "#222",
      plugins: [regionsPlugin],
    });

    instance.on("decode", () => {
      for (const r of regions) {
        regionsPlugin.addRegion({
          start: r.padded_start,
          end: r.padded_end,
          color: "rgba(255, 60, 60, 0.25)",
          drag: false,
          resize: false,
          content: r.text,
        });
      }
    });
    instance.on("play", () => setPlaying(true));
    instance.on("pause", () => setPlaying(false));
    instance.on("finish", () => setPlaying(false));

    ws.current = instance;
    return () => {
      instance.destroy();
      ws.current = null;
    };
  }, [url, regions, color]);

  return (
    <section className="waveform">
      <header>
        <h3>{title}</h3>
        <button onClick={() => ws.current?.playPause()}>{playing ? "Pause" : "Play"}</button>
      </header>
      <div ref={container} />
    </section>
  );
}
