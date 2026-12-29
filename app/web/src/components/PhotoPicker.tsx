import { useEffect, useRef } from "react";
import { BASE, type Photo, type Sample, SAMPLES_ONLY } from "../lib/api";
import { samplePhoto } from "../lib/photo";

interface Props {
  samples: Sample[];
  /** Photos that the visitor added since the page was opened. */
  own: Photo[];
  uploads: boolean;
  photo: Photo;
  problem: string | null;
  onPhoto: (photo: Photo) => void;
  onFiles: (files: File[]) => void;
}

export function PhotoPicker({ samples, own, uploads, photo, problem, onPhoto, onFiles }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const row = useRef<HTMLUListElement>(null);
  useEffect(() => {
    row.current?.querySelector("[aria-pressed=true]")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [photo.key]);

  const thumb = (p: Photo, name: string, small: string, width: number) => (
    <li key={p.key}>
      <button type="button" className="thumb" aria-label={name} title={name} aria-pressed={photo.key === p.key} onClick={() => onPhoto(p)}>
        <img src={small} alt="" width={width} height={64} />
      </button>
    </li>
  );
  return (
    <section className="picker" aria-label="Photo">
      <div className="photos">
        {uploads && <button type="button" className="button" onClick={() => input.current?.click()}>Add your photos</button>}
        <input ref={input} type="file" accept="image/*,.heic,.heif" multiple hidden onChange={(e) => {
          const files = [...(e.target.files ?? [])];
          e.target.value = "";
          if (files.length) onFiles(files);
        }} />
        <ul ref={row}>
          {own.map((p) => thumb(p, p.kind === "upload" ? p.name : "", p.url, Math.round((64 * p.width) / p.height)))}
          {samples.map((s) => thumb(samplePhoto(s), s.name, `${BASE}samples/${s.small}`, Math.round((64 * s.width) / s.height)))}
        </ul>
      </div>
      {problem ? <p className="problem" role="alert">{problem}</p> : (
        <p className="note credit">
          {photo.kind === "sample" ? (
            <>Photo by <a href={photo.sample.source} target="_blank" rel="noreferrer">{photo.sample.author}</a>,{" "}
              <a href={photo.sample.deed} target="_blank" rel="noreferrer">{photo.sample.licence}</a>. No model saw it in training.
              {!uploads && ` ${SAMPLES_ONLY}`}</>
          ) : `${photo.name}. Your photos are only used to write the captions. They are not saved.`}
        </p>
      )}
    </section>
  );
}
