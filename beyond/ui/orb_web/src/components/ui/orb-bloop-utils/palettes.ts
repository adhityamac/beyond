import type { RgbTuple } from "./types";

export enum BloopPaletteName {
  blue = "blue",
  crimson = "crimson",
  emerald = "emerald",
  amber = "amber",
}

export interface BloopPalette {
  main: RgbTuple;
  low: RgbTuple;
  mid: RgbTuple;
  high: RgbTuple;
}

export const BLOOP_PALETTES: Record<BloopPaletteName, BloopPalette> = {
  [BloopPaletteName.blue]: {
    main: [0.06, 0.48, 1.0],
    low: [0.02, 0.2, 0.85],
    mid: [0.22, 0.65, 1.0],
    high: [0.92, 0.99, 1.0],
  },
  [BloopPaletteName.crimson]: {
    main: [0.95, 0.18, 0.18],
    low: [0.45, 0.04, 0.08],
    mid: [1.0, 0.42, 0.2],
    high: [1.0, 0.92, 0.82],
  },
  [BloopPaletteName.emerald]: {
    main: [0.06, 0.72, 0.5],
    low: [0.02, 0.28, 0.22],
    mid: [0.2, 0.85, 0.68],
    high: [0.85, 1.0, 0.95],
  },
  [BloopPaletteName.amber]: {
    main: [0.96, 0.62, 0.06],
    low: [0.45, 0.18, 0.02],
    mid: [1.0, 0.76, 0.25],
    high: [1.0, 0.96, 0.82],
  },
};
