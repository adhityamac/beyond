import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import OrbBloop from '@/components/ui/orb-bloop';
import { BLOOP_PALETTES, BloopPaletteName } from '@/components/ui/orb-bloop-utils/palettes';
import { BloopState } from '@/components/ui/orb-bloop-utils/types';

type BridgePayload = {
  state?: 'idle' | 'listening' | 'thinking' | 'speaking' | 'error';
  inputVolume?: number;
  outputVolume?: number;
  size?: number;
  accent?: string;
};

declare global {
  interface Window {
    beyondOrb?: {
      update: (next: BridgePayload) => void;
    };
  }
}

let pushState: ((next: BridgePayload) => void) | null = null;
let pending: BridgePayload = { state: 'idle', inputVolume: 0, outputVolume: 0, size: 84 };

window.beyondOrb = {
  update(next: BridgePayload) {
    pending = { ...pending, ...next };
    if (pushState) pushState(pending);
  },
};

function mapState(s?: BridgePayload['state']): BloopState {
  if (s === 'listening') return BloopState.listen;
  if (s === 'thinking') return BloopState.think;
  if (s === 'speaking') return BloopState.speak;
  return BloopState.idle;
}

function mapPalette(accent?: string) {
  const a = (accent || '').toLowerCase();
  if (a.includes('10b981')) return BLOOP_PALETTES[BloopPaletteName.emerald];
  if (a.includes('f59e0b')) return BLOOP_PALETTES[BloopPaletteName.amber];
  if (a.includes('ef4444') || a.includes('ff2a1f')) return BLOOP_PALETTES[BloopPaletteName.crimson];
  return BLOOP_PALETTES[BloopPaletteName.blue];
}

function App() {
  const [cfg, setCfg] = useState<BridgePayload>(pending);

  useEffect(() => {
    pushState = (next: BridgePayload) => setCfg({ ...next });
    setCfg(pending);
    return () => {
      pushState = null;
    };
  }, []);

  const colors = mapPalette(cfg.accent);
  const volume =
    cfg.state === 'listening'
      ? (cfg.inputVolume ?? 0)
      : cfg.state === 'speaking'
        ? (cfg.outputVolume ?? 0)
        : Math.max(cfg.inputVolume ?? 0, cfg.outputVolume ?? 0);

  return (
    <div
      style={{
        width: '100vw',
        height: '100vh',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        background: 'transparent',
        overflow: 'hidden',
      }}
    >
      <OrbBloop
        size={cfg.size ?? 84}
        audioMode="ambient"
        level={volume}
        state={mapState(cfg.state)}
        bloopColorMain={colors.main}
        bloopColorLow={colors.low}
        bloopColorMid={colors.mid}
        bloopColorHigh={colors.high}
        watercolorStrength={0.55}
      />
    </div>
  );
}

const el = document.getElementById('root');
if (el) {
  createRoot(el).render(<App />);
}
