import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { whereabouts } from "../lib/attention";
import type { Answer } from "../lib/useCaption";

interface Props {
  answer: Answer;
  /** The word whose attention is shown: chosen by a click or the keyboard. */
  chosen: number | null;
  hovered: number | null;
  onChoose: (word: number | null) => void;
  onHover: (word: number | null) => void;
}

const STEP = 750;

export function Caption({ answer, chosen, hovered, onChoose, onHover }: Props) {
  const { result, running, slow, error, retry } = answer;
  const words = result?.words ?? [];
  const attention = result?.attention ?? null;
  const [playing, setPlaying] = useState(false);
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);

  useEffect(() => setPlaying(false), [result]);
  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(() => {
      if (chosen !== null && chosen + 1 >= words.length) setPlaying(false);
      else onChoose((chosen ?? -1) + 1);
    }, STEP);
    return () => clearTimeout(timer);
  }, [playing, chosen, words.length, onChoose]);

  const play = () => {
    if (!playing) onChoose(0);
    setPlaying(!playing);
  };

  const onKeyDown = (e: KeyboardEvent, i: number) => {
    const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: words.length - 1 }[e.key];
    if (e.key === "Escape") onChoose(null);
    if (to === undefined || !words[to]) return;
    e.preventDefault();
    setPlaying(false);
    onChoose(to);
    buttons.current[to]?.focus();
  };

  if (error)
    return (
      <div className="caption" role="alert">
        <p className="problem">{error}</p>
        <button type="button" className="button" onClick={retry}>Caption it again</button>
      </div>
    );

  if (!result)
    return (
      <div className="caption">
        <p className="words waiting" aria-hidden="true">{[3, 7, 5, 9, 4].map((n, i) => <span key={i} style={{ width: `${n * 0.55}em` }} />)}</p>
        <p className="note" role="status">{slow ? "Loading this model for the first time. This takes a few seconds." : "Captioning the photo"}</p>
      </div>
    );

  const active = hovered ?? chosen;
  return (
    <div className="caption">
      <p className="words" data-running={running || undefined} onPointerLeave={() => onHover(null)}>
        {words.map((word, i) => {
          const joined = /^('|n't)/.test(word) || undefined;
          if (!attention) return <span key={i} data-joined={joined}>{word}</span>;
          return (
            <button
              key={i} type="button" data-joined={joined} aria-pressed={i === chosen} data-active={i === active || undefined}
              ref={(b) => { buttons.current[i] = b; }}
              tabIndex={i === (chosen ?? 0) ? 0 : -1}
              onPointerEnter={(e) => e.pointerType === "mouse" && onHover(i)}
              onClick={() => { setPlaying(false); onHover(null); onChoose(i === chosen ? null : i); }}
              onKeyDown={(e) => onKeyDown(e, i)}
            >
              {word}
            </button>
          );
        })}
      </p>
      <div className="below">
        <p className="note" aria-live="polite">
          {running ? (slow ? "Loading this model for the first time. This takes a few seconds." : "Captioning with the new choice")
            : !attention ? "This model has no attention. It sees the average of the whole photo for every word."
            : active === null ? "Select a word to see where the model looked."
            : <>For <strong>{words[active]}</strong>, the model’s attention was {whereabouts(attention[active], result.grid)}.</>}
        </p>
        {attention && (
          <button type="button" className="quiet" onClick={play} disabled={running}>
            <svg viewBox="0 0 16 16" aria-hidden="true">{playing ? <path d="M4 3h3v10H4zM9 3h3v10H9z" /> : <path d="M4 2.5v11l9-5.5z" />}</svg>
            {playing ? "Pause" : "Play word by word"}
          </button>
        )}
      </div>
    </div>
  );
}
