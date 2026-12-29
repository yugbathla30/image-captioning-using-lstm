import type { CSSProperties } from "react";
import type { Photo } from "../lib/api";
import { AttentionLayer } from "./AttentionLayer";

interface Props {
  photo: Photo;
  weights: number[] | null;
  grid: number;
  onLoad?: (image: HTMLImageElement) => void;
}

export function Stage({ photo, weights, grid, onLoad }: Props) {
  const name = photo.kind === "sample" ? photo.sample.name : photo.name;
  return (
    <div className="stage">
      <div className="photo" style={{ "--ratio": photo.width / photo.height } as CSSProperties}>
        <img key={photo.url} src={photo.url} alt={name} width={photo.width} height={photo.height} onLoad={(e) => onLoad?.(e.currentTarget)} />
        <AttentionLayer weights={weights} grid={grid} />
      </div>
    </div>
  );
}
