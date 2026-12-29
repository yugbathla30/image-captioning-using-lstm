const LITTLE = new Set(
  "a an the of with in on at to and or for by from is are was be it its his her their there this that some up down out over next near top front back side while as has have each other two three couple group bunch pair close large small big tall long little old young white black red blue green yellow brown".split(" "),
);

/** One word's attention stretched to 0..1, as in the heatmaps of the report. */
export function stretch(weights: number[]): number[] {
  const low = Math.min(...weights);
  const span = Math.max(...weights) - low;
  return weights.map((w) => (span > 1e-6 ? (w - low) / span : 0));
}

/** Weights of four neighbouring cells between the second (t = 0) and the third (t = 1): a cubic B-spline. */
const blend = (a: number, b: number, c: number, d: number, t: number) =>
  ((1 - t) ** 3 * a + (3 * t ** 3 - 6 * t ** 2 + 4) * b + (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) * c + t ** 3 * d) / 6;

/**
 * Enlarges a grid to round, soft spots of light, stretched to 0..1 again. The curve is the same in all directions, so every spot
 * stays centred on its cell.
 */
export function enlarge(cells: number[], grid: number, factor: number): Float32Array {
  const size = grid * factor;
  const at = (r: number, c: number) => cells[Math.min(grid - 1, Math.max(0, r)) * grid + Math.min(grid - 1, Math.max(0, c))];
  const place = Array.from({ length: size }, (_, i) => {
    const x = (i + 0.5) / factor - 0.5;
    const cell = Math.floor(x);
    return [cell, x - cell] as const;
  });
  const wide = new Float32Array(grid * size); // first along the rows ...
  for (let r = 0; r < grid; r++)
    for (let i = 0; i < size; i++) {
      const [c, t] = place[i];
      wide[r * size + i] = blend(at(r, c - 1), at(r, c), at(r, c + 1), at(r, c + 2), t);
    }
  const out = new Float32Array(size * size); // ... then along the columns
  const row = (r: number) => Math.min(grid - 1, Math.max(0, r)) * size;
  for (let j = 0; j < size; j++) {
    const [r, t] = place[j];
    for (let i = 0; i < size; i++) {
      out[j * size + i] = blend(wide[row(r - 1) + i], wide[row(r) + i], wide[row(r + 1) + i], wide[row(r + 2) + i], t);
    }
  }
  let low = Infinity, high = -Infinity;
  for (const v of out) {
    low = Math.min(low, v);
    high = Math.max(high, v);
  }
  return high - low > 1e-6 ? out.map((v) => (v - low) / (high - low)) : out;
}

/** Share of the attention that lies on the strongest tenth of the regions. An even spread gives 0.1. */
function focus(weights: number[]): number {
  const top = [...weights].sort((a, b) => b - a).slice(0, Math.max(1, Math.round(weights.length / 10)));
  return top.reduce((s, w) => s + w, 0) / weights.reduce((s, w) => s + w, 0);
}

/** The word that shows best what attention does: a content word with a narrow focus. */
export function clearestWord(words: string[], attention: number[][] | null): number | null {
  if (!attention) return null;
  let best: number | null = null;
  words.forEach((word, i) => {
    if (!LITTLE.has(word) && (best === null || focus(attention[i]) > focus(attention[best]))) best = i;
  });
  return best;
}

/** In words, where one word's attention lies. */
export function whereabouts(weights: number[], grid: number): string {
  if (focus(weights) < 0.22) return "spread over the whole photo";
  const cut = [...weights].sort((a, b) => b - a)[Math.max(0, Math.round(weights.length / 10) - 1)];
  let sum = 0, x = 0, y = 0;
  weights.forEach((w, i) => {
    if (w < cut) return;
    sum += w;
    x += w * (((i % grid) + 0.5) / grid);
    y += w * ((Math.floor(i / grid) + 0.5) / grid);
  });
  const zone = (v: number, names: [string, string, string]) => names[v / sum < 0.4 ? 0 : v / sum <= 0.6 ? 1 : 2];
  const row = zone(y, ["top", "middle", "bottom"]);
  const column = zone(x, ["left", "centre", "right"]);
  if (row === "middle") return column === "centre" ? "in the centre" : `on the ${column}`;
  return column === "centre" ? `towards the ${row}` : `in the ${row} ${column}`;
}
