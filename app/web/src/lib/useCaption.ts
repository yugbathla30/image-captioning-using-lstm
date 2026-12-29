import { useEffect, useState } from "react";
import { type Mode, type Photo, type Result, requestCaption } from "./api";

export interface Answer {
  /** The newest result for this photo. It stays visible while the next model is running. */
  result: Result | null;
  running: boolean;
  /** Set when a request takes long, which usually means that the server is loading the model. */
  slow: boolean;
  error: string | null;
  retry: () => void;
}

export function useCaption(photo: Photo, model: string, mode: Mode): Answer {
  const [result, setResult] = useState<{ photo: string; value: Result } | null>(null);
  const [running, setRunning] = useState(true);
  const [slow, setSlow] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const abort = new AbortController();
    const timer = setTimeout(() => setSlow(true), 2500);
    setRunning(true);
    setSlow(false);
    setError(null);
    requestCaption(photo, model, mode, abort.signal)
      .then((value) => setResult({ photo: photo.key, value }))
      .catch((e: Error) => !abort.signal.aborted && setError(e.message))
      .finally(() => {
        clearTimeout(timer);
        if (!abort.signal.aborted) {
          setRunning(false);
          setSlow(false);
        }
      });
    return () => {
      clearTimeout(timer);
      abort.abort();
    };
  }, [photo, model, mode, attempt]);

  return { result: result?.photo === photo.key ? result.value : null, running, slow, error, retry: () => setAttempt((n) => n + 1) };
}
