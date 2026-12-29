import { useCallback, useEffect, useMemo, useState } from "react";
import { loadSetup, SAMPLES_ONLY, type Mode, type Model, type Photo, type Result, type Setup as SetupData } from "./lib/api";
import { clearestWord } from "./lib/attention";
import { problemWith, samplePhoto, uploadedPhoto } from "./lib/photo";
import { photoHue } from "./lib/tint";
import { useCaption } from "./lib/useCaption";
import { Caption } from "./components/Caption";
import { PhotoPicker } from "./components/PhotoPicker";
import { Comparison, ModelTable, Scores } from "./components/Scores";
import { type Choice, Setup } from "./components/Setup";
import { Stage } from "./components/Stage";

export function App() {
  const [setup, setSetup] = useState<SetupData | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const load = () => {
    setProblem(null);
    loadSetup().then(setSetup, (e: Error) => setProblem(e.message));
  };
  useEffect(load, []);

  if (problem)
    return (
      <main className="empty" role="alert">
        <h1>The models could not be loaded</h1>
        <p>{problem}</p>
        <button type="button" className="button" onClick={load}>Load the models again</button>
      </main>
    );
  return setup ? <Workspace setup={setup} /> : <main className="empty" aria-busy="true"><p className="note">Loading the models</p></main>;
}

/** The setup in the address, so that a comparison can be bookmarked or sent. */
function fromAddress(setup: SetupData): { sides: Choice[]; photo: Photo } {
  const query = new URLSearchParams(location.search);
  const find = (id: string | null) => setup.models.find((m) => m.id === id);
  const mode = (name: string): Mode => (query.get(name) === "greedy" ? "greedy" : "beam");
  const best = find(setup.best)!;
  const sides: Choice[] = [{ model: find(query.get("model")) ?? best, mode: mode("words") }];
  const second = find(query.get("with"));
  if (second) sides.push({ model: second, mode: mode("words2") });
  return { sides, photo: samplePhoto(setup.samples.find((s) => s.id === query.get("photo")) ?? setup.samples[0]) };
}

function Workspace({ setup }: { setup: SetupData }) {
  const start = useMemo(() => fromAddress(setup), [setup]);
  const [photo, setPhoto] = useState<Photo>(start.photo);
  const [own, setOwn] = useState<Photo[]>([]);
  const [sides, setSides] = useState<Choice[]>(start.sides);
  const [results, setResults] = useState<(Result | null)[]>([null, null]);
  const [problem, setProblem] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const two = sides.length > 1;

  useEffect(() => {
    const query = new URLSearchParams();
    if (photo.kind === "sample") query.set("photo", photo.sample.id);
    query.set("model", sides[0].model.id);
    query.set("words", sides[0].mode);
    if (sides[1]) {
      query.set("with", sides[1].model.id);
      query.set("words2", sides[1].mode);
    }
    history.replaceState(null, "", `?${query}`);
  }, [photo, sides]);

  const change = (side: number, choice: Choice) => setSides((s) => s.map((c, i) => (i === side ? choice : c)));
  const compare = (on: boolean) => {
    if (on === two) return;
    // A comparison starts with the largest contrast: the current model next to the weakest one (or the best one).
    const ranked = [...setup.models].sort((a, b) => a.scores.beam.CIDEr - b.scores.beam.CIDEr);
    const other = ranked[0].id === sides[0].model.id ? ranked[ranked.length - 1] : ranked[0];
    setSides(on ? [sides[0], { model: other, mode: "beam" }] : [sides[0]]);
  };

  const uploads = setup.max_upload_mb > 0;
  const openFiles = useCallback(async (files: File[]) => {
    if (!uploads) return setProblem(SAMPLES_ONLY);
    setProblem(null);
    const failed: { name: string; message: string }[] = [];
    let first = true;
    for (const file of files) {
      try {
        const added = await uploadedPhoto(file);
        setOwn((photos) => [...photos.filter((p) => p.key !== added.key), added]);
        if (first) setPhoto(added);
        first = false;
      } catch (e) {
        failed.push({ name: file.name, message: (e as Error).message });
      }
    }
    setProblem(problemWith(failed, files.length));
  }, [uploads]);
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const files = [...(e.clipboardData?.files ?? [])].filter((f) => f.type.startsWith("image/"));
      if (files.length) openFiles(files);
    };
    addEventListener("paste", onPaste);
    return () => removeEventListener("paste", onPaste);
  }, [openFiles]);

  const tint = useCallback((image: HTMLImageElement) => {
    const hue = photoHue(image);
    const root = document.documentElement.style;
    root.setProperty("--hue", String(hue ?? 100));
    root.setProperty("--colour", hue === null ? "0" : "1");
  }, []);
  const remember = useCallback((side: number, result: Result | null) => {
    setResults((r) => (r[side] === result ? r : r.map((old, i) => (i === side ? result : old))));
  }, []);

  return (
    <main
      data-two={two || undefined} data-dragging={dragging || undefined}
      onDragOver={(e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); setDragging(true); } }}
      onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragging(false); }}
      onDrop={(e) => { e.preventDefault(); setDragging(false); if (e.dataTransfer.files.length) openFiles([...e.dataTransfer.files]); }}
    >
      <header>
        <h1>Compare image captioning models</h1>
        <div className="view" role="group" aria-label="View">
          <button type="button" aria-pressed={!two} onClick={() => compare(false)}>One model</button>
          <button type="button" aria-pressed={two} onClick={() => compare(true)}>Two side by side</button>
        </div>
      </header>

      <div className="work">
        <PhotoPicker samples={setup.samples} own={own} uploads={uploads} photo={photo} problem={problem} onFiles={openFiles}
                     onPhoto={(p) => { setProblem(null); setPhoto(p); }} />
        {sides.map((choice, i) => (
          <Side key={i} setup={setup} photo={photo} choice={choice} two={two} name={i ? "Model B" : "Model A"}
                onChange={(c) => change(i, c)} onResult={(r) => remember(i, r)} onLoad={i ? undefined : tint} />
        ))}
        {!two && <People photo={photo} open={matchMedia("(min-width: 62.01rem)").matches} />}
        {!two && (
          <aside aria-label="Model">
            <Setup setup={setup} choice={sides[0]} onChange={(c) => change(0, c)} />
            <Scores setup={setup} choice={sides[0]} result={results[0]} />
          </aside>
        )}
      </div>
      {two && <Comparison sides={sides.map((choice, i) => ({ choice, result: results[i] }))} />}
      {two && <People photo={photo} />}
      <ModelTable setup={setup} mode={sides[0].mode} shown={sides.map((s) => s.model.id)}
                  onShow={(model: Model, side) => { change(side, { ...sides[side], model }); scrollTo({ top: 0, behavior: "smooth" }); }} />
    </main>
  );
}

/** Photos from the validation set come with five captions by people, the ones the scores are measured against. */
function People({ photo, open }: { photo: Photo; open?: boolean }) {
  if (photo.kind !== "sample") return null;
  return (
    <details className="people" open={open}>
      <summary>What five people wrote about this photo</summary>
      <ul>{photo.sample.people_wrote.map((text, i) => <li key={i}>{text}</li>)}</ul>
    </details>
  );
}

interface SideProps {
  setup: SetupData;
  photo: Photo;
  choice: Choice;
  two: boolean;
  name: string;
  onChange: (choice: Choice) => void;
  onResult: (result: Result | null) => void;
  onLoad?: (image: HTMLImageElement) => void;
}

/** One model at work: its photo, its caption and, in the comparison, its own menus. */
function Side({ setup, photo, choice, two, name, onChange, onResult, onLoad }: SideProps) {
  const answer = useCaption(photo, choice.model.id, choice.mode);
  const { result } = answer;
  const [chosen, setChosen] = useState<number | null>(null);
  const [hovered, setHovered] = useState<number | null>(null);

  useEffect(() => {
    setHovered(null);
    setChosen(result && clearestWord(result.words, result.attention));
  }, [result]);
  const current = !answer.running && result?.model === choice.model.id && result.mode === choice.mode ? result : null;
  useEffect(() => onResult(current), [current, onResult]);

  const active = hovered ?? chosen;
  const weights = useMemo(() => (current?.attention && active !== null ? current.attention[active] ?? null : null), [current, active]);
  return (
    <section className="side" aria-label={two ? name : "Caption"}>
      {two && <h2>{name}</h2>}
      {two && <Setup setup={setup} choice={choice} onChange={onChange} compact />}
      <Stage photo={photo} weights={weights} grid={result?.grid ?? 12} onLoad={onLoad} />
      <Caption answer={answer} chosen={chosen} hovered={hovered} onChoose={setChosen} onHover={setHovered} />
    </section>
  );
}
