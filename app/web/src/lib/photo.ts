import { BASE, convertPhoto, type Photo, type Sample } from "./api";

const LONGEST = 1600;

export const samplePhoto = (sample: Sample): Photo => ({
  kind: "sample", key: `sample-${sample.id}`, url: `${BASE}samples/${sample.file}`, width: sample.width, height: sample.height, sample,
});

async function open(file: File): Promise<HTMLImageElement | null> {
  const image = new Image();
  image.src = URL.createObjectURL(file);
  try {
    await image.decode();
    return image;
  } catch {
    URL.revokeObjectURL(image.src);
    return null;
  }
}

/** Turns a chosen file into a photo. Large ones are made smaller first, because the models only see 384 pixels anyway. */
export async function uploadedPhoto(file: File): Promise<Photo> {
  if (file.type && !file.type.startsWith("image/")) throw new Error("This file is not a photo.");
  const facts = { kind: "upload", name: file.name, key: `upload-${file.name}-${file.size}-${file.lastModified}` } as const;
  let image = await open(file);
  if (!image) {
    file = await convertPhoto(file); // HEIC from an iPhone, for example
    image = await open(file);
  }
  if (!image) throw new Error("This photo could not be opened.");

  const { naturalWidth: width, naturalHeight: height } = image;
  const scale = LONGEST / Math.max(width, height);
  const asItIs: Photo = { ...facts, url: image.src, width, height, file };
  if (scale >= 1) return asItIs;
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  canvas.getContext("2d")!.drawImage(image, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise<Blob | null>((done) => canvas.toBlob(done, "image/jpeg", 0.92));
  if (!blob) return asItIs;
  URL.revokeObjectURL(image.src);
  return { ...facts, url: URL.createObjectURL(blob), width: canvas.width, height: canvas.height, file: new File([blob], "photo.jpg", { type: "image/jpeg" }) };
}

/** One sentence about the files that did not work. */
export function problemWith(failed: { name: string; message: string }[], chosen: number): string | null {
  if (!failed.length) return null;
  if (chosen === 1) return `${failed[0].message} Choose another one.`;
  return failed.length === 1 ? `${failed[0].name}: ${failed[0].message}` : `${failed.length} files could not be opened as photos: ${failed.map((f) => f.name).join(", ")}.`;
}
