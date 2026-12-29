import type { Mode, Model, Setup } from "./api";

export type Part = "encoder" | "cell" | "attention";

export const CELLS: Record<string, string> = { rnn: "SimpleRNN", lstm: "LSTM", gru: "GRU" };
export const ATTENTIONS: Record<string, string> = { none: "None", bahdanau: "Bahdanau", luong: "Luong" };
/** Shown even while no model with them has been trained. */
const PLANNED_ENCODERS: Record<string, string> = { resnet50: "ResNet50", inceptionv3: "InceptionV3", convnext_base: "ConvNeXt\u2011B" };

export function choices(setup: Setup, part: Part): [string, string][] {
  if (part === "cell") return Object.entries(CELLS);
  if (part === "attention") return Object.entries(ATTENTIONS);
  const trained = Object.entries(setup.encoders).map(([id, e]) => [id, e.label] as [string, string]);
  const planned = Object.entries(PLANNED_ENCODERS); // with hyphens that never break a name
  return [...planned, ...trained.filter(([id]) => !(id in PLANNED_ENCODERS))];
}

/** A score with three decimals. `toFixed` alone turns 0.3715 into 0.371, because that number is stored as 0.37149999. */
export const three = (score: number) => (Math.round(Math.round(score * 1e4) / 10) / 1000).toFixed(3);

export const cider = (model: Model, mode: Mode) => model.scores[mode].CIDEr;

/** The trained models with one combination of parts, best first. */
export function variants(models: Model[], like: Model, mode: Mode): Model[] {
  return models
    .filter((m) => m.encoder === like.encoder && m.cell === like.cell && m.attention === like.attention)
    .sort((a, b) => cider(b, mode) - cider(a, mode));
}

/**
 * The model you get by changing one part. Not every combination has been trained, so the other parts stay the same where
 * that is possible, and the model trained most like the current one wins. Undefined when nothing was trained with it.
 */
export function pick(models: Model[], current: Model, part: Part, value: string, mode: Mode): Model | undefined {
  const parts: Part[] = ["encoder", "cell", "attention"];
  const closeness = (m: Model) =>
    100 * parts.filter((p) => p !== part && m[p] === current[p]).length +
    10 * Number(m.train_images === current.train_images) +
    5 * Number(m.layers === current.layers) +
    2 * Number(m.reward_tuned === current.reward_tuned) +
    Number(m.recipe === current.recipe) +
    Number(m.scheduled_sampling === current.scheduled_sampling);
  return models
    .filter((m) => m[part] === value)
    .sort((a, b) => closeness(b) - closeness(a) || cider(b, mode) - cider(a, mode))[0];
}

/** What else would change, so that nobody takes a difference in score for the effect of one part alone. */
export function sideEffects(setup: Setup, current: Model, next: Model, part: Part): string[] {
  const parts = (["encoder", "cell", "attention"] as Part[])
    .filter((p) => p !== part && next[p] !== current[p])
    .map((p) => partName(setup, p, next[p]));
  const trained = [
    next.train_images !== current.train_images && photos(next),
    next.layers !== current.layers && (next.layers === 2 ? "two layers" : "one layer"),
    next.reward_tuned !== current.reward_tuned && (next.reward_tuned ? "CIDEr tuning" : "no CIDEr tuning"),
    next.recipe !== current.recipe && recipe(next),
    next.scheduled_sampling !== current.scheduled_sampling && (next.scheduled_sampling ? "scheduled sampling" : "no scheduled sampling"),
  ].filter((t): t is string => Boolean(t));
  return [...parts, ...(trained.length > 1 ? ["other training"] : trained)];
}

export function partName(setup: Setup, part: Part, value: string): string {
  if (part === "attention") return value === "none" ? "no attention" : `${ATTENTIONS[value] ?? value} attention`;
  return choices(setup, part).find(([id]) => id === value)?.[1] ?? value;
}

export const title = (setup: Setup, m: Model) =>
  (["encoder", "cell", "attention"] as Part[]).map((p) => partName(setup, p, m[p])).join(", ");

/** Which photos the shown scores come from. */
export const splitName = (setup: Setup) => (setup.scored_split === "test" ? "test" : "validation");

const count = new Intl.NumberFormat("en");
const photos = (m: Model) => `${count.format(m.train_images ?? 113287)} photos`;
const recipe = (m: Model) => (m.recipe === "basic" ? "basic recipe" : "improved recipe");

/** How a model was trained, in a few words. */
export function training(m: Model): string {
  const details = [
    m.layers === 2 ? "two layers" : "",
    m.reward_tuned ? "tuned on CIDEr" : recipe(m),
    m.scheduled_sampling ? "scheduled sampling" : "",
    m.seed > 1 ? `repeat ${m.seed}` : "",
  ].filter(Boolean);
  return [photos(m), ...details].join(", ");
}
