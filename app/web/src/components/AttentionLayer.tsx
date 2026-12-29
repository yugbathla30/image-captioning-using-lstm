import { useEffect, useRef } from "react";
import { enlarge, stretch } from "../lib/attention";

const DARKEST = 0.68;
const DURATION = 260;
const FACTOR = 8;

/** Darkens the photo everywhere except where the model looked. Changing the word moves the light instead of switching it. */
export function AttentionLayer({ weights, grid }: { weights: number[] | null; grid: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const shown = useRef({ grid: 0, cells: [] as number[], strength: 0 });

  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    const size = grid * FACTOR;
    if (shown.current.grid !== grid) {
      context.canvas.width = context.canvas.height = size;
      shown.current = { grid, cells: weights ? stretch(weights) : Array(grid * grid).fill(1), strength: 0 };
    }
    const from = shown.current;
    const target = { grid, cells: weights ? stretch(weights) : from.cells, strength: weights ? 1 : 0 };
    const image = context.createImageData(size, size);

    const draw = (t: number) => {
      const mix = (a: number, b: number) => a + (b - a) * t;
      const cells = from.cells.map((c, i) => mix(c, target.cells[i]));
      const strength = mix(from.strength, target.strength);
      enlarge(cells, grid, FACTOR).forEach((heat, i) => {
        image.data[4 * i + 3] = 255 * DARKEST * strength * (1 - heat);
      });
      context.putImageData(image, 0, 0);
      shown.current = { grid, cells, strength };
    };

    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return draw(1);
    let frame = 0;
    const began = performance.now();
    const next = (now: number) => {
      const t = Math.min(1, (now - began) / DURATION);
      draw(1 - (1 - t) ** 3);
      if (t < 1) frame = requestAnimationFrame(next);
    };
    frame = requestAnimationFrame(next);
    return () => cancelAnimationFrame(frame);
  }, [weights, grid]);

  return <canvas ref={canvas} className="attention" aria-hidden="true" />;
}
