export type Mode = "greedy" | "beam";

export interface Scores {
  "BLEU-1": number;
  "BLEU-4": number;
  METEOR: number;
  "ROUGE-L": number;
  CIDEr: number;
}

export interface Model {
  id: string;
  encoder: string;
  cell: string;
  attention: string;
  layers: number;
  train_images: number | null;
  recipe: "basic" | "modern";
  reward_tuned: boolean;
  scheduled_sampling: boolean;
  seed: number;
  parameters: number;
  megabytes: number;
  scores: Record<Mode, Scores>;
}

export interface Sample {
  id: string;
  name: string;
  file: string;
  small: string;
  width: number;
  height: number;
  author: string;
  source: string;
  licence: string;
  deed: string;
  people_wrote: string[];
}

export interface Setup {
  models: Model[];
  encoders: Record<string, { label: string; input_size: number; grid: number; megabytes: number }>;
  best: string;
  scored_split: "val" | "test";
  scored_photos: number;
  samples: Sample[];
  max_upload_mb: number;
}

export interface Result {
  model: string;
  mode: Mode;
  caption: string;
  words: string[];
  attention: number[][] | null;
  grid: number;
  width: number;
  height: number;
  milliseconds: { photo: number; encoder: number; decoder: number; total: number };
}

export type Photo =
  | { kind: "sample"; key: string; url: string; width: number; height: number; sample: Sample }
  | { kind: "upload"; key: string; url: string; width: number; height: number; name: string; file: File };

/** Where the page lives. It also works in a folder of a website. */
export const BASE = import.meta.env.BASE_URL;

/** A copy built by `tools/make_static.py` needs no server. The captions of the sample photos were written in advance. */
export const STATIC = import.meta.env.VITE_STATIC === "1";
/** Shown by the copy without uploads. */
export const SAMPLES_ONLY = "This copy of the page only captions these sample photos.";

/** An error whose message can be shown as it is. */
export class ApiError extends Error {}

async function read<T>(request: Promise<Response>): Promise<T> {
  let response: Response;
  try {
    response = await request;
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("The server did not answer. Check your connection and try again.");
  }
  if (response.ok) return (await response.json()) as T;
  const body = await response.json().catch(() => null);
  throw new ApiError(typeof body?.detail === "string" ? body.detail : `The server could not caption this photo (error ${response.status}).`);
}

/** A JPEG copy of a photo that this browser cannot show. */
export async function convertPhoto(file: File): Promise<File> {
  const form = new FormData();
  form.set("photo", file);
  let response: Response;
  try {
    response = await fetch(`${BASE}api/photo`, { method: "POST", body: form });
  } catch {
    throw new ApiError("The server did not answer. Check that the app is still running.");
  }
  if (!response.ok) throw new ApiError((await response.json().catch(() => null))?.detail ?? "This file could not be read as a photo.");
  return new File([await response.blob()], file.name, { type: "image/jpeg" });
}

let answers: Promise<{ setup: Setup; captions: Record<string, Result> }>;

export function loadSetup(): Promise<Setup> {
  if (!STATIC) return read<Setup>(fetch(`${BASE}api/setup`));
  answers = read(fetch(`${BASE}answers.json`));
  return answers.then((a) => a.setup);
}

const known = new Map<string, Result>();

export async function requestCaption(photo: Photo, model: string, mode: Mode, signal: AbortSignal): Promise<Result> {
  const key = `${photo.key}|${model}|${mode}`;
  const before = known.get(key);
  if (before) return before;
  if (STATIC) return (await answers).captions[key];
  const form = new FormData();
  form.set("model", model);
  form.set("mode", mode);
  if (photo.kind === "sample") form.set("sample", photo.sample.id);
  else form.set("photo", photo.file);
  const result = await read<Result>(fetch(`${BASE}api/caption`, { method: "POST", body: form, signal }));
  known.set(key, result);
  return result;
}
