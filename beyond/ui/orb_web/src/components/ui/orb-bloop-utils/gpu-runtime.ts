export interface GpuGate {
  state: {
    paused: boolean;
    lowPower: boolean;
  };
  frameMs: number;
  dispose: () => void;
}

export function attachGpuGate(_canvas: HTMLCanvasElement): GpuGate {
  let paused = typeof document !== "undefined" && document.visibilityState === "hidden";
  const onVis = () => {
    paused = document.visibilityState === "hidden";
  };
  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", onVis);
  }
  return {
    state: {
      get paused() {
        return paused;
      },
      lowPower: false,
    },
    frameMs: 16,
    dispose: () => {
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVis);
      }
    },
  };
}

export function deferUntilVisible(el: Element, cb: () => void): () => void {
  if (typeof IntersectionObserver === "undefined") {
    cb();
    return () => {};
  }
  let fired = false;
  const obs = new IntersectionObserver((entries) => {
    if (!fired && entries.some((e) => e.isIntersecting)) {
      fired = true;
      obs.disconnect();
      cb();
    }
  });
  obs.observe(el);
  return () => obs.disconnect();
}
