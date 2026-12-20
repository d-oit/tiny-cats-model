import type { Page } from '@playwright/test';

/**
 * Probe whether ONNX Runtime Web can actually start in this environment.
 *
 * In some sandboxes the WASM session dies immediately ("session closed"), and
 * every inference test then waits out its full timeout. Probing once turns
 * that into a fast, explicit skip; CI's Browser E2E job, where the runtime
 * works, runs the tests for real.
 */
export async function probeInferenceRuntime(page: Page): Promise<boolean> {
  await page.goto('/#/benchmark');
  const runButton = page.locator('button:has-text("Run Benchmark")');
  if (!(await runButton.isVisible({ timeout: 15_000 }).catch(() => false))) {
    return false;
  }
  await runButton.click();
  // The page renders progress before inference starts, and a dead runtime
  // only blocks the main thread a few seconds in (measured: responsive at
  // 2s, unresponsive at 5s). So wait, then check the page can still execute
  // script; a hung page never gets a slot and the race reports failure.
  await delay(5_000);
  const responsive = page
    .evaluate(() => true)
    .catch(() => false);
  return raceWithTimeout(responsive, 5_000, false);
}

function delay(ms: number): Promise<void> {
  // CI pins Node 20, which has no Promise.withResolvers.
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function raceWithTimeout<T>(promise: Promise<T>, ms: number, fallback: T): Promise<T> {
  const timeout = new Promise<T>((resolve) => setTimeout(() => resolve(fallback), ms));
  return Promise.race([promise, timeout]);
}
