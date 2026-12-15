import { useEffect, useRef } from "react";
import type * as React from "react";

export interface OrbAudioAnalyzer {
  allAvg: number;
  lowAvg: number;
  midAvg: number;
  highAvg: number;
  update: () => void;
}

export function useOrbAudio(
  _audioMode: "ambient" | "mic" | "file",
  _audioElement?: React.RefObject<HTMLAudioElement | null>,
  _audioSrc?: string,
) {
  return useRef<OrbAudioAnalyzer | null>(null);
}

export function useCorsAudioSrc(src: string): string {
  return src;
}
