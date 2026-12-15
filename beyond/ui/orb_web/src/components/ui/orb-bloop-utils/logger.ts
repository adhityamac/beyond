export const logger = {
  warn: (...args: unknown[]) => console.warn("[orb-bloop]", ...args),
  error: (...args: unknown[]) => console.error("[orb-bloop]", ...args),
};
