/**
 * Remote generator API client.
 *
 * Talks to the Modal-hosted Flux endpoint behind the shared API contract:
 * `POST {apiUrl}/generate` with a bearer token, a `breed_index` and a nullable
 * `seed`, returning raw PNG bytes plus `X-Seed` / `X-Generation-Seconds` headers.
 * The browser performs no local generation and never stores the access token.
 */

export interface RemoteGenerationOptions {
  /** Canonical breed index 0..12 (see `CAT_BREEDS`). */
  breedIndex: number;
  /** Explicit 32-bit seed, or null for a server-chosen seed. */
  seed: number | null;
}

export interface RemoteGenerationResult {
  /** PNG response body from the remote generator. */
  image: Blob;
  /** Resolved 32-bit seed (server echo, or the server-chosen seed). */
  seed: number;
  /** Seconds of server-side generation, from X-Generation-Seconds. */
  generationSeconds: number;
}

export type GeneratorErrorKind =
  | "auth"
  | "quota"
  | "unavailable"
  | "invalid"
  | "network"
  | "aborted"
  | "unknown";

/** True when a fetch rejection came from aborting the request. */
export function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

export class GeneratorApiError extends Error {
  readonly kind: GeneratorErrorKind;
  readonly status?: number;

  constructor(kind: GeneratorErrorKind, message: string, status?: number) {
    super(message);
    this.name = "GeneratorApiError";
    this.kind = kind;
    this.status = status;
  }
}

export const MAX_GENERATOR_SEED = 4294967295;

function parseSeedHeader(raw: string | null): number {
  if (raw === null || raw.trim() === "") return NaN;
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 0 || value > MAX_GENERATOR_SEED) {
    return NaN;
  }
  return value;
}

export async function generateRemoteImage(
  apiUrl: string,
  options: RemoteGenerationOptions,
  token: string,
  signal?: AbortSignal
): Promise<RemoteGenerationResult> {
  const base = apiUrl.replace(/\/+$/, "");

  let response: Response;
  try {
    response = await fetch(`${base}/generate`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        breed_index: options.breedIndex,
        seed: options.seed,
      }),
      signal,
    });
  } catch (error) {
    if (isAbortError(error)) {
      // Cancellation is the user's own action, not a failure to surface.
      throw new GeneratorApiError("aborted", "Generation cancelled.");
    }
    if (error instanceof TypeError) {
      throw new GeneratorApiError(
        "network",
        "Could not reach the remote generator. Check your connection and try again."
      );
    }
    throw error;
  }

  if (response.status === 401) {
    throw new GeneratorApiError(
      "auth",
      "Invalid or missing access token. Enter a valid token and try again.",
      401
    );
  }
  if (response.status === 429) {
    throw new GeneratorApiError(
      "quota",
      "Daily generation limit reached. Try again later.",
      429
    );
  }
  if (response.status === 503) {
    throw new GeneratorApiError(
      "unavailable",
      "The remote generator is not ready yet (the model may be warming up). Try again in a moment.",
      503
    );
  }
  if (response.status === 422) {
    throw new GeneratorApiError(
      "invalid",
      "The server rejected the request. Refresh the page and try a valid breed and seed.",
      422
    );
  }
  if (!response.ok) {
    throw new GeneratorApiError(
      "unknown",
      `Generation failed with HTTP ${response.status}.`,
      response.status
    );
  }

  const contentType = response.headers.get("content-type") ?? "";
  if (!contentType.toLowerCase().includes("image/png")) {
    throw new GeneratorApiError(
      "unknown",
      "The remote generator returned an unexpected response type."
    );
  }

  const seed = parseSeedHeader(response.headers.get("x-seed"));
  if (Number.isNaN(seed)) {
    throw new GeneratorApiError(
      "unknown",
      "The remote generator did not return a valid seed header."
    );
  }

  const secondsRaw = response.headers.get("x-generation-seconds");
  const generationSeconds = secondsRaw === null ? 0 : Number(secondsRaw);

  const image = await response.blob();
  return {
    image,
    seed,
    generationSeconds: Number.isFinite(generationSeconds) ? generationSeconds : 0,
  };
}
