export const BLOOP_WGSL = /* wgsl */ `
struct Uniforms {
  time: f32,
  micLevel: f32,
  stateListen: f32,
  listenTimestamp: f32,
  stateThink: f32,
  thinkTimestamp: f32,
  stateSpeak: f32,
  speakTimestamp: f32,
  avgMag: vec4<f32>,
  cumulativeAudio: vec4<f32>,
  viewport: vec2<f32>,
  watercolorStrength: f32,
  watercolorAnimated: f32,
  bloopColorMain: vec4<f32>,
  bloopColorLow: vec4<f32>,
  bloopColorMid: vec4<f32>,
  bloopColorHigh: vec4<f32>,
};
@group(0) @binding(0) var<uniform> ubo: Uniforms;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = (pos.xy / ubo.viewport) * 2.0 - 1.0;
  let r = length(uv);
  if (r > 1.0) {
    return vec4<f32>(0.0);
  }
  let top = clamp((uv.y * -0.5 + 0.5), 0.0, 1.0);
  let col = mix(ubo.bloopColorLow.rgb, ubo.bloopColorHigh.rgb, pow(top, 2.2));
  let a = smoothstep(1.0, 0.97, r);
  return vec4<f32>(col * a, a);
}
`;

export interface BloopFrameUniforms {
  time: number;
  micLevel: number;
  stateListen: number;
  stateThink: number;
  stateSpeak: number;
  avgMag: number[];
  cumulativeAudio: number[];
  watercolorStrength: number;
  bloopColorMain: number[];
  bloopColorLow: number[];
  bloopColorMid: number[];
  bloopColorHigh: number[];
}

const VS = `#version 300 es
const vec2 p[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 vUv;
void main() {
  vUv = p[gl_VertexID];
  gl_Position = vec4(p[gl_VertexID], 0.0, 1.0);
}`;

const FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 o;
uniform float uTime, uMic, uListen, uThink, uSpeak, uWater;
uniform vec3 uMain, uLow, uMid, uHigh;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash(i);
  float b = hash(i + vec2(1.0, 0.0));
  float c = hash(i + vec2(0.0, 1.0));
  float d = hash(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 4; i++) {
    v += a * noise(p);
    p = rot * p * 2.03;
    a *= 0.5;
  }
  return v;
}

void main() {
  vec2 uv = vUv;
  float scale = 0.90 + 0.05 * sin(uTime * 1.6) + 0.08 * uMic * (uListen + uSpeak);
  vec2 q = uv / scale;
  float r = length(q);
  float mask = smoothstep(1.0, 0.975, r);
  if (mask <= 0.001) {
    o = vec4(0.0);
    return;
  }

  float speed = 0.25 + 0.35 * uListen + 0.65 * uThink + 0.55 * uSpeak + 0.8 * uMic;
  float t = uTime * speed;

  // Soft watercolor/cloud plumes rising inside the sphere
  vec2 p1 = vec2(q.x * 1.6, q.y * 1.15 - t * 0.35);
  float n1 = fbm(p1 + vec2(sin(t * 0.4) * 0.6, cos(t * 0.3) * 0.4));
  float n2 = fbm(q * 2.4 + vec2(n1 * 1.2, -t * 0.5));
  float plume = mix(0.5, smoothstep(0.2, 0.85, n1 * 0.65 + n2 * 0.45), clamp(uWater + 0.35, 0.0, 1.0));

  // Upper luminous cloud highlight like the ChatGPT blue bloop
  float topGlow = clamp(q.y * 0.55 + 0.52 + (n1 - 0.5) * 0.55, 0.0, 1.0);
  float streak = smoothstep(0.35, 0.95, n2) * smoothstep(-0.3, 0.9, q.y);

  vec3 col = mix(uLow, uMain, clamp(0.35 + plume * 0.7 + q.y * 0.2, 0.0, 1.0));
  col = mix(col, uMid, clamp(streak * 0.85 + 0.25 * (uListen + uSpeak) * plume, 0.0, 1.0));

  float whiteBloom = pow(topGlow, 2.35) * (0.75 + 0.45 * n1) + 0.18 * uMic * plume;
  if (uThink > 0.5) {
    float spin = atan(q.y, q.x) + uTime * 2.2;
    whiteBloom += 0.22 * smoothstep(0.2, 1.0, cos(spin)) * smoothstep(0.2, 0.95, r);
  }
  col = mix(col, uHigh, clamp(whiteBloom, 0.0, 1.0));

  // Subtle rim darkening for spherical depth
  float rim = smoothstep(1.0, 0.55, r);
  col *= 0.88 + 0.12 * rim;

  o = vec4(col * mask, mask);
}`;

export function mountWebGLBloop(
  canvas: HTMLCanvasElement,
  getUniforms: () => BloopFrameUniforms,
): () => void {
  const gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: true });
  if (!gl) return () => {};

  const compile = (type: number, src: string) => {
    const sh = gl.createShader(type);
    if (!sh) return null;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  };

  const vs = compile(gl.VERTEX_SHADER, VS);
  const fs = compile(gl.FRAGMENT_SHADER, FS);
  if (!vs || !fs) return () => {};
  const prog = gl.createProgram()!;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  const vao = gl.createVertexArray();

  let raf = 0;
  const draw = () => {
    const u = getUniforms();
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(prog);
    gl.bindVertexArray(vao);
    gl.uniform1f(gl.getUniformLocation(prog, "uTime"), u.time);
    gl.uniform1f(gl.getUniformLocation(prog, "uMic"), u.micLevel);
    gl.uniform1f(gl.getUniformLocation(prog, "uListen"), u.stateListen);
    gl.uniform1f(gl.getUniformLocation(prog, "uThink"), u.stateThink);
    gl.uniform1f(gl.getUniformLocation(prog, "uSpeak"), u.stateSpeak);
    gl.uniform1f(gl.getUniformLocation(prog, "uWater"), u.watercolorStrength);
    gl.uniform3f(gl.getUniformLocation(prog, "uMain"), u.bloopColorMain[0], u.bloopColorMain[1], u.bloopColorMain[2]);
    gl.uniform3f(gl.getUniformLocation(prog, "uLow"), u.bloopColorLow[0], u.bloopColorLow[1], u.bloopColorLow[2]);
    gl.uniform3f(gl.getUniformLocation(prog, "uMid"), u.bloopColorMid[0], u.bloopColorMid[1], u.bloopColorMid[2]);
    gl.uniform3f(gl.getUniformLocation(prog, "uHigh"), u.bloopColorHigh[0], u.bloopColorHigh[1], u.bloopColorHigh[2]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    raf = requestAnimationFrame(draw);
  };
  raf = requestAnimationFrame(draw);

  return () => {
    cancelAnimationFrame(raf);
    gl.deleteProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (vao) gl.deleteVertexArray(vao);
  };
}
