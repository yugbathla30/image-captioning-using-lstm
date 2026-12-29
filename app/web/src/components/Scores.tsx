import { type CSSProperties, useState } from "react";
import { type Mode, type Model, type Result, type Setup, STATIC } from "../lib/api";
import { splitName, three, title, training } from "../lib/models";
import type { Choice } from "./Setup";

const METRICS = ["CIDEr", "BLEU-4", "METEOR", "ROUGE-L"] as const;
const count = new Intl.NumberFormat("en");
export const seconds = (ms: number) => (ms >= 995 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`);
const millions = (m: Model) => `${(m.parameters / 1e6).toFixed(1)} million`;

export function Scores({ setup, choice, result }: { setup: Setup; choice: Choice; result: Result | null }) {
  const scores = choice.model.scores[choice.mode];
  return (
    <section className="scores" aria-label="Scores and speed of this model">
      <h2>Measured scores</h2>
      <dl>
        {METRICS.map((m) => (
          <div key={m}>
            <dt>{m}</dt>
            <dd>{three(scores[m])}</dd>
          </div>
        ))}
      </dl>
      <p className="note">
        Agreement with five human captions each for {count.format(setup.scored_photos)} COCO {splitName(setup)} photos. Higher is better.
      </p>
      <h2>Speed</h2>
      {result ? <Speed result={result} /> : <p className="note">Shown after the caption.</p>}
    </section>
  );
}

function Speed({ result }: { result: Result }) {
  const { photo, encoder, decoder, total } = result.milliseconds;
  const eyes = photo + encoder;
  return (
    <div className="speed">
      <p><strong>{seconds(total)}</strong> for this photo {STATIC ? "on a CPU, measured in advance" : "on this server"}</p>
      <div className="bar" aria-hidden="true" style={{ "--share": `${(100 * eyes) / total}%` } as CSSProperties}><span /><span /></div>
      <p className="note">Image encoder {seconds(eyes)}, text decoder {seconds(decoder)}</p>
    </div>
  );
}

export function Comparison({ sides }: { sides: { choice: Choice; result: Result | null }[] }) {
  const [first, second] = sides;
  const rows = METRICS.map((m) => {
    const [a, b] = sides.map((s) => three(s.choice.model.scores[s.choice.mode][m]));
    return { name: m as string, a, b, better: Math.sign(+a - +b), gap: three(Math.abs(+a - +b)) };
  });
  const [ta, tb] = sides.map((s) => s.result?.milliseconds.total);
  return (
    <section className="comparison">
      <h2>How they compare</h2>
      <table>
        <thead><tr><td /><th scope="col">Model A</th><th scope="col">Model B</th><th scope="col">Difference</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}>
              <th scope="row">{r.name}</th>
              <td data-better={r.better > 0 || undefined}>{r.a}</td>
              <td data-better={r.better < 0 || undefined}>{r.b}</td>
              <td>{r.better === 0 ? "equal" : `${r.better > 0 ? "A" : "B"} +${r.gap}`}</td>
            </tr>
          ))}
          <tr>
            <th scope="row">Time for this photo</th>
            <td data-better={(ta && tb && ta < tb) || undefined}>{ta ? seconds(ta) : "–"}</td>
            <td data-better={(ta && tb && tb < ta) || undefined}>{tb ? seconds(tb) : "–"}</td>
            <td>{ta && tb ? `${ta < tb ? "A" : "B"} ${(Math.max(ta, tb) / Math.min(ta, tb)).toFixed(1)}× faster` : ""}</td>
          </tr>
          <tr>
            <th scope="row">Decoder weights</th>
            <td>{millions(first.choice.model)}</td>
            <td>{millions(second.choice.model)}</td>
            <td />
          </tr>
        </tbody>
      </table>
    </section>
  );
}

interface TableProps {
  setup: Setup;
  mode: Mode;
  shown: string[];
  onShow: (model: Model, side: number) => void;
}

const FIRST = 8;

export function ModelTable({ setup, mode, shown, onShow }: TableProps) {
  const [all, setAll] = useState(setup.models.length <= FIRST + 2);
  const models = [...setup.models].sort((a, b) => b.scores[mode].CIDEr - a.scores[mode].CIDEr).slice(0, all ? undefined : FIRST);
  const two = shown.length > 1;
  return (
    <section className="models">
      <h2>All trained models</h2>
      <p className="note">
        Scores with {mode === "beam" ? "beam search" : "greedy decoding"} on the same {count.format(setup.scored_photos)} {splitName(setup)} photos.
      </p>
      <table>
        <thead>
          <tr><th scope="col">Model</th><th scope="col">Training</th>{METRICS.map((m) => <th key={m} scope="col">{m}</th>)}<td /></tr>
        </thead>
        <tbody>
          {models.map((m) => (
            <tr key={m.id} data-shown={shown.includes(m.id) || undefined}>
              <th scope="row">{title(setup, m)}</th>
              <td data-label="Training">{training(m)}</td>
              {METRICS.map((metric) => <td key={metric} data-label={metric}>{three(m.scores[mode][metric])}</td>)}
              <td className="use">
                {(two ? ["Use as A", "Use as B"] : ["Show"]).map((label, side) => (
                  <button key={label} type="button" className="quiet" disabled={shown[side] === m.id} onClick={() => onShow(m, side)}
                          aria-label={`${label}: ${title(setup, m)}, ${training(m)}`}>
                    {shown[side] === m.id ? (two ? (side ? "Model B" : "Model A") : "Shown above") : label}
                  </button>
                ))}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {!all && <button type="button" className="quiet more" onClick={() => setAll(true)}>Show all {setup.models.length} models</button>}
    </section>
  );
}
