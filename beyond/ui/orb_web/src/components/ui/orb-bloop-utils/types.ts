import type * as React from "react";

export enum BloopState {
  idle = "idle",
  listen = "listen",
  think = "think",
  speak = "speak",
}

export type RgbTuple = [number, number, number];

export interface OrbBloopProps {
  audioMode?: "ambient" | "mic" | "file";
  audioElement?: React.RefObject<HTMLAudioElement | null>;
  audioSrc?: string;
  state?: BloopState;
  bloopColorMain?: RgbTuple;
  bloopColorLow?: RgbTuple;
  bloopColorMid?: RgbTuple;
  bloopColorHigh?: RgbTuple;
  size?: number;
  level?: number;
  watercolorStrength?: number;
  watercolorAnimated?: boolean;
  className?: string;
  style?: React.CSSProperties;
}
