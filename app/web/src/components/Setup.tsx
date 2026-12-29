import { useId } from "react";
import type { Mode, Model, Setup as SetupData } from "../lib/api";
import { choices, cider, type Part, pick, sideEffects, training, variants } from "../lib/models";

export interface Choice {
  model: Model;
  mode: Mode;
}

interface Props {
  setup: SetupData;
  choice: Choice;
  onChange: (choice: Choice) => void;
  /** Menus instead of open lists, for two setups next to each other. */
  compact?: boolean;
}

interface Option {
  value: string;
  label: string;
  /** How the CIDEr score changes with this option. Null: nothing was trained with it. */
  change: number | null;
  extra?: string;
}

const LEGENDS: Record<Part, string> = { encoder: "Image encoder", cell: "Text decoder", attention: "Attention" };
const MODES: [Mode, string][] = [["greedy", "Greedy"], ["beam", "Beam search"]];
const signed = (change: number) => (Math.abs(change) < 0.005 ? "same" : `${change > 0 ? "+" : "−"}${Math.abs(change).toFixed(2)}`);

export function Setup({ setup, choice, onChange, compact }: Props) {
  const { model, mode } = choice;
  const now = cider(model, mode);
  const parts = (Object.keys(LEGENDS) as Part[]).map((part) => ({
    legend: LEGENDS[part],
    value: model[part],
    options: choices(setup, part).map(([value, label]): Option => {
      const next = value === model[part] ? model : pick(setup.models, model, part, value, mode);
      const extra = next && sideEffects(setup, model, next, part).join(", ");
      return { value, label, change: next ? cider(next, mode) - now : null, extra: extra ? `with ${extra}` : undefined };
    }),
    choose: (value: string) => {
      const next = pick(setup.models, model, part, value, mode);
      if (next && value !== model[part]) onChange({ model: next, mode });
    },
  }));
  const trainings = variants(setup.models, model, mode);
  const groups = [
    ...parts,
    {
      legend: "Choosing words",
      value: mode as string,
      options: MODES.map(([value, label]): Option => ({ value, label, change: cider(model, value) - now })),
      choose: (value: string) => onChange({ model, mode: value as Mode }),
    },
    ...(trainings.length > 1 ? [{
      legend: "Training",
      value: model.id,
      options: trainings.map((m): Option => ({ value: m.id, label: training(m), change: cider(m, mode) - now })),
      choose: (id: string) => onChange({ model: trainings.find((m) => m.id === id)!, mode }),
      long: true,
    }] : []),
  ];

  if (compact)
    return (
      <div className="menus">
        {groups.map((g) => <Menu key={g.legend} {...g} />)}
      </div>
    );
  return (
    <div className="setup">
      {groups.map((g) => (g.options.length > 3 ? <Menu key={g.legend} {...g} /> : <List key={g.legend} {...g} />))}
      <p className="note">
        The numbers show how the CIDEr score would change.
        {groups.some((g) => g.options.some((o) => o.change === null)) && " Faint options are not in this copy."}
      </p>
    </div>
  );
}

interface GroupProps {
  legend: string;
  value: string;
  options: Option[];
  choose: (value: string) => void;
  long?: boolean;
}

function List({ legend, value, options, choose, long }: GroupProps) {
  const name = useId();
  return (
    <fieldset className={long ? "options long" : "options"}>
      <legend>{legend}</legend>
      <div>
        {options.map((o) => (
          <label key={o.value} data-untrained={o.change === null || undefined}>
            <input type="radio" name={name} value={o.value} checked={o.value === value} disabled={o.change === null} onChange={() => choose(o.value)} />
            <span className="name">{o.label}</span>
            {o.value !== value && (
              <span className="score">{o.change === null ? <span className="unseen">not in this copy</span> : signed(o.change)}</span>
            )}
            {o.extra && <span className="extra">{o.extra}</span>}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

function Menu({ legend, value, options, choose, long }: GroupProps) {
  const id = useId();
  return (
    <div className="menu" data-long={long || undefined}>
      <label htmlFor={id}>{legend}</label>
      <select id={id} value={value} onChange={(e) => choose(e.target.value)}>
        {options.map((o) => (
          <option key={o.value} value={o.value} disabled={o.change === null}>
            {o.label}{o.value !== value && ` (${o.change === null ? "not in this copy" : signed(o.change)}${o.extra ? ` ${o.extra}` : ""})`}
          </option>
        ))}
      </select>
    </div>
  );
}
