/** Hue of the most colourful part of a photo in degrees, or null for photos without much colour. */
export function photoHue(image: HTMLImageElement): number | null {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 40;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) return null;
  context.drawImage(image, 0, 0, 40, 40);
  return dominantHue(context.getImageData(0, 0, 40, 40).data);
}

export function dominantHue(pixels: ArrayLike<number>): number | null {
  const bins = new Float64Array(36);
  let colour = 0;
  for (let i = 0; i < pixels.length; i += 4) {
    // OKLab keeps equal-looking colours equally strong, which plain RGB does not.
    const [r, g, b] = [pixels[i], pixels[i + 1], pixels[i + 2]].map((v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4));
    const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    const a = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s;
    const c = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s;
    const strength = Math.hypot(a, c);
    if (strength < 0.03) continue;
    colour += strength;
    bins[Math.floor(((Math.atan2(c, a) * 180) / Math.PI + 360) % 360 / 10) % 36] += strength * strength;
  }
  if (colour / (pixels.length / 4) < 0.012) return null;
  const smooth = Array.from(bins, (_, i) => bins[(i + 35) % 36] + 2 * bins[i] + bins[(i + 1) % 36]);
  const hue = smooth.indexOf(Math.max(...smooth)) * 10 + 5;
  return hue > 285 && hue < 345 ? (hue < 315 ? 285 : 345) : hue; // keep away from violet
}
