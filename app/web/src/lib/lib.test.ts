import { describe, expect, it } from "vitest";
import type { Model, Setup } from "./api";
import { clearestWord, enlarge, stretch, whereabouts } from "./attention";
import { pick, sideEffects, three, training, variants } from "./models";
import { problemWith } from "./photo";
import { dominantHue } from "./tint";

const model = (id: string, encoder: string, cell: string, attention: string, cider: number, more: Partial<Model> = {}): Model => {
  const scores = { "BLEU-1": 0, "BLEU-4": 0, METEOR: 0, "ROUGE-L": 0, CIDEr: cider };
  return { id, encoder, cell, attention, layers: 1, train_images: 30000, recipe: "modern", reward_tuned: false, scheduled_sampling: false, seed: 1, parameters: 1, megabytes: 1,
           scores: { greedy: scores, beam: scores }, ...more };
};
const models = [
  model("a", "convnext_base", "lstm", "bahdanau", 1.07),
  model("b", "convnext_base", "gru", "luong", 1.02),
  model("c", "resnet50", "lstm", "bahdanau", 0.82),
  model("d", "convnext_base", "lstm", "bahdanau", 1.2, { layers: 2, train_images: null }),
];

describe("choosing models", () => {
  it("keeps the other parts and the kind of training", () => {
    expect(pick(models, models[0], "encoder", "resnet50", "beam")?.id).toBe("c");
    expect(pick(models, models[2], "encoder", "convnext_base", "beam")?.id).toBe("a");
  });
  it("switches other parts only when that combination was never trained", () => {
    expect(pick(models, models[1], "encoder", "resnet50", "beam")?.id).toBe("c");
  });
  it("names everything else that changes with an option", () => {
    const setup = { models, encoders: {} } as unknown as Setup;
    expect(sideEffects(setup, models[1], models[2], "encoder")).toEqual(["LSTM", "Bahdanau attention"]);
    expect(sideEffects(setup, models[3], models[0], "attention")).toEqual(["other training"]);
    expect(sideEffects(setup, models[0], { ...models[0], train_images: null }, "attention")).toEqual(["113,287 photos"]);
    expect(sideEffects(setup, models[0], { ...models[2], recipe: "basic" }, "encoder")).toEqual(["basic recipe"]);
    expect(sideEffects(setup, models[0], models[2], "encoder")).toEqual([]);
  });
  it("offers nothing for parts without any model", () => {
    expect(pick(models, models[0], "encoder", "inceptionv3", "beam")).toBeUndefined();
  });
  it("lists the trainings of one combination, best first", () => {
    expect(variants(models, models[0], "beam").map((m) => m.id)).toEqual(["d", "a"]);
    expect(training(models[3])).toBe("113,287 photos, two layers, improved recipe");
    expect(training({ ...models[3], scheduled_sampling: true })).toBe("113,287 photos, two layers, improved recipe, scheduled sampling");
  });
});

describe("scores", () => {
  it("rounds a final 5 up, as the report does", () => {
    expect([0.3715, 0.3714, 1.2247, 0.5, 1.0095].map(three)).toEqual(["0.372", "0.371", "1.225", "0.500", "1.010"]);
  });
});

describe("attention", () => {
  const grid = 7;
  const peak = (r: number, c: number) => Array.from({ length: 49 }, (_, i) => (i === r * grid + c ? 0.52 : 0.01));
  it("keeps the strongest place where it is when enlarged", () => {
    const big = enlarge(stretch(peak(1, 5)), grid, 8);
    const top = big.indexOf(Math.max(...big));
    expect([Math.floor(top / 56 / 8), Math.floor((top % 56) / 8)]).toEqual([1, 5]);
    expect(Math.max(...big)).toBeLessThanOrEqual(1);
    expect(Math.min(...big)).toBeGreaterThanOrEqual(0);
  });
  it("describes the place in words", () => {
    expect(whereabouts(peak(0, 0), grid)).toBe("in the top left");
    expect(whereabouts(peak(3, 3), grid)).toBe("in the centre");
    expect(whereabouts(peak(6, 3), grid)).toBe("towards the bottom");
    expect(whereabouts(Array(49).fill(1 / 49), grid)).toBe("spread over the whole photo");
  });
  it("starts with a content word that has a clear focus", () => {
    const flat = Array(49).fill(1 / 49);
    expect(clearestWord(["a", "dog", "on", "grass"], [peak(1, 1), flat, peak(2, 2), peak(5, 5)])).toBe(3);
    expect(clearestWord(["a"], null)).toBeNull();
  });
});

describe("own photos", () => {
  it("names the files that did not work", () => {
    const bad = { name: "notes.txt", message: "This file is not a photo." };
    expect(problemWith([], 3)).toBeNull();
    expect(problemWith([bad], 1)).toBe("This file is not a photo. Choose another one.");
    expect(problemWith([bad], 3)).toBe("notes.txt: This file is not a photo.");
    expect(problemWith([bad, { ...bad, name: "a.pdf" }], 3)).toBe("2 files could not be opened as photos: notes.txt, a.pdf.");
  });
});

describe("tint", () => {
  const fill = (r: number, g: number, b: number) => Array.from({ length: 400 }, () => [r, g, b, 255]).flat();
  it("finds the hue of a colourful photo", () => {
    const hue = dominantHue(fill(210, 90, 20));
    expect(hue).toBeGreaterThan(30);
    expect(hue).toBeLessThan(75);
  });
  it("ignores photos without colour and avoids violet", () => {
    expect(dominantHue(fill(120, 120, 122))).toBeNull();
    expect([285, 345]).toContain(dominantHue(fill(140, 40, 200)));
  });
});
