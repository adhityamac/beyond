"use client";

import React, { useEffect, useRef } from "react";
import { cn } from "@/lib/utils";
import {
  attachGpuGate,
  deferUntilVisible,
} from "@/components/ui/orb-bloop-utils/gpu-runtime";
import { logger } from "@/components/ui/orb-bloop-utils/logger";
import {
  BloopState,
  type OrbBloopProps,
} from "@/components/ui/orb-bloop-utils/types";
import { useOrbAudio } from "@/components/ui/orb-bloop-utils/use-orb-audio";
import {
  BLOOP_WGSL,
  mountWebGLBloop,
} from "@/components/ui/orb-bloop-utils/bloop-wgsl";

export function OrbBloop({
  audioMode = "ambient",
  audioElement,
  audioSrc,
  state = BloopState.idle,
  bloopColorMain = [0.06, 0.48, 1.0],
  bloopColorLow = [0.02, 0.2, 0.85],
  bloopColorMid = [0.22, 0.65, 1.0],
  bloopColorHigh = [0.92, 0.99, 1.0],
  size = 144,
  level,
  watercolorStrength = 0.5,
  watercolorAnimated = false,
  className = "",
  style,
}: OrbBloopProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioAnalyzerRef = useOrbAudio(audioMode, audioElement, audioSrc);
  const startTime = useRef(Date.now());
  const stateTrackingRef = useRef({ current: state, enteredAt: 0 });
  const audioAverageRef = useRef([0, 0, 0, 0]);
  const cumulativeAudioRef = useRef([0, 0, 0, 0]);
  const lastTimeRef = useRef(Date.now());
  const propsRef = useRef({
    state,
    audioMode,
    level,
    bloopColorMain,
    bloopColorLow,
    bloopColorMid,
    bloopColorHigh,
    watercolorStrength,
    watercolorAnimated,
  });
  propsRef.current = {
    state,
    audioMode,
    level,
    bloopColorMain,
    bloopColorLow,
    bloopColorMid,
    bloopColorHigh,
    watercolorStrength,
    watercolorAnimated,
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let cancelled = false;
    let stop: (() => void) | undefined;
    let disposeGpu: (() => void) | undefined;
    let disposeGate: (() => void) | undefined;
    let disposeDefer: (() => void) | undefined;

    const reducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;

    const sampleFrame = () => {
      const now = Date.now();
      const time = reducedMotion ? 0 : (now - startTime.current) / 1000;
      let avg = [0, 0, 0, 0];
      let micLevel = 0;
      const extLevel = propsRef.current.level;
      if (audioAnalyzerRef.current) {
        audioAnalyzerRef.current.update();
        const a = audioAnalyzerRef.current;
        avg = [a.allAvg / 255, a.lowAvg / 255, a.midAvg / 255, a.highAvg / 255];
        micLevel = avg[0];
      } else if (typeof extLevel === "number" && extLevel > 0) {
        micLevel = Math.min(1, Math.max(0, extLevel));
        avg = [micLevel, micLevel * 0.6, micLevel * 0.4, micLevel];
      } else if (propsRef.current.audioMode === "ambient" && !reducedMotion) {
        micLevel = Math.sin(time * 2.0) * 0.1 + 0.1;
        avg = [micLevel, micLevel * 0.6, micLevel * 0.4, micLevel];
      }
      const dt = Math.min(now - lastTimeRef.current, 100) / 1000;
      lastTimeRef.current = now;
      for (let i = 0; i < 4; i++) {
        audioAverageRef.current[i] += (avg[i] - audioAverageRef.current[i]) * 0.55;
        cumulativeAudioRef.current[i] += audioAverageRef.current[i] * (60 * dt) * 0.25;
      }
      const p = propsRef.current;
      const activeState = p.state;
      if (stateTrackingRef.current.current !== activeState) {
        stateTrackingRef.current.current = activeState;
        stateTrackingRef.current.enteredAt = time;
      }
      return { now, time, micLevel, activeState, enteredAt: stateTrackingRef.current.enteredAt, p };
    };

    async function mount() {
      const isQtWebEngine = typeof navigator !== "undefined" && /QtWebEngine/i.test(navigator.userAgent);
      const hasWebGpu = !isQtWebEngine && typeof navigator !== "undefined" && "gpu" in navigator;
      if (!hasWebGpu) {
        stop = mountWebGLBloop(canvas!, () => {
          const s = sampleFrame();
          return {
            time: s.time,
            micLevel: s.micLevel,
            stateListen: s.activeState === BloopState.listen ? 1 : 0,
            stateThink: s.activeState === BloopState.think ? 1 : 0,
            stateSpeak: s.activeState === BloopState.speak ? 1 : 0,
            avgMag: audioAverageRef.current,
            cumulativeAudio: cumulativeAudioRef.current,
            watercolorStrength: s.p.watercolorStrength,
            bloopColorMain: s.p.bloopColorMain,
            bloopColorLow: s.p.bloopColorLow,
            bloopColorMid: s.p.bloopColorMid,
            bloopColorHigh: s.p.bloopColorHigh,
          };
        });
        return;
      }

      const { init, effect, surface, frameLoop } = await import("vgpu");
      if (cancelled || !canvasRef.current) return;
      const gpu = await init();
      if (cancelled) {
        gpu.dispose();
        return;
      }

      const gate = attachGpuGate(canvas!);
      disposeGate = gate.dispose;
      if (gate.state.lowPower) {
        canvas!.width = 160;
        canvas!.height = 160;
      }
      const canvasSurface = surface(gpu, canvasRef.current, {
        format: "bgra8unorm",
        alphaMode: "premultiplied",
        ...(gate.state.lowPower ? { dpr: 1 } : {}),
      });
      const fx = effect(gpu, BLOOP_WGSL as unknown as Parameters<typeof effect>[1], { blend: "premultiplied" });
      let lastDraw = 0;
      const loop = frameLoop(gpu, (frame) => {
        if (gate.state.paused) return;
        const { now, time, micLevel, activeState, enteredAt, p } = sampleFrame();
        if (gate.frameMs && now - lastDraw < gate.frameMs) return;
        lastDraw = now;

        fx.set({
          ubo: {
            time,
            micLevel,
            stateListen: activeState === BloopState.listen ? 1 : 0,
            listenTimestamp: activeState === BloopState.listen ? enteredAt : 0,
            stateThink: activeState === BloopState.think ? 1 : 0,
            thinkTimestamp: activeState === BloopState.think ? enteredAt : 0,
            stateSpeak: activeState === BloopState.speak ? 1 : 0,
            speakTimestamp: activeState === BloopState.speak ? enteredAt : 0,
            avgMag: audioAverageRef.current,
            cumulativeAudio: cumulativeAudioRef.current,
            viewport: [
              canvasRef.current?.width || size,
              canvasRef.current?.height || size,
            ],
            watercolorStrength: gate.state.lowPower ? 0 : p.watercolorStrength,
            watercolorAnimated: 0,
            bloopColorMain: [...p.bloopColorMain, 1],
            bloopColorLow: [...p.bloopColorLow, 1],
            bloopColorMid: [...p.bloopColorMid, 1],
            bloopColorHigh: [...p.bloopColorHigh, 1],
          },
        });
        frame.pass({ target: canvasSurface, clear: [0, 0, 0, 0] }, fx);
      });
      stop = () => loop.stop();
      disposeGpu = () => gpu.dispose();
    }

    disposeDefer = deferUntilVisible(canvas, () => {
      mount().catch((error) => {
        logger.warn("OrbBloop WebGPU unavailable, using WebGL2:", error);
        if (!cancelled && canvasRef.current) {
          stop = mountWebGLBloop(canvasRef.current, () => {
            const s = sampleFrame();
            return {
              time: s.time,
              micLevel: s.micLevel,
              stateListen: s.activeState === BloopState.listen ? 1 : 0,
              stateThink: s.activeState === BloopState.think ? 1 : 0,
              stateSpeak: s.activeState === BloopState.speak ? 1 : 0,
              avgMag: audioAverageRef.current,
              cumulativeAudio: cumulativeAudioRef.current,
              watercolorStrength: s.p.watercolorStrength,
              bloopColorMain: s.p.bloopColorMain,
              bloopColorLow: s.p.bloopColorLow,
              bloopColorMid: s.p.bloopColorMid,
              bloopColorHigh: s.p.bloopColorHigh,
            };
          });
        }
      });
    });
    return () => {
      cancelled = true;
      disposeDefer?.();
      stop?.();
      disposeGate?.();
      disposeGpu?.();
    };
  }, []);

  const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
  const backingSize = Math.min(512, Math.max(128, Math.round((size ?? 144) * dpr)));

  return (
    <canvas
      ref={canvasRef}
      role="img"
      aria-label={`Beyond orb: ${state}`}
      width={backingSize}
      height={backingSize}
      className={cn("aspect-square", className)}
      style={{
        width: size !== undefined ? `${size}px` : "100%",
        height: size !== undefined ? `${size}px` : "100%",
        ...style,
      }}
    />
  );
}

export default OrbBloop;
