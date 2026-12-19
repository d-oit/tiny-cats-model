import { useCallback, useEffect, useRef, useState } from "react";

import {
  generateRemoteImage,
  GeneratorApiError,
  type RemoteGenerationOptions,
  type RemoteGenerationResult,
} from "../api/generatorApi";

/**
 * Remote generator hook.
 *
 * No local model or worker is loaded: generation happens on the remote Modal GPU
 * behind `VITE_GENERATOR_API_URL`. The page owns the access token (React state
 * only) and passes it per request; it is never read from or written to browser
 * storage.
 */

export type GenerationStatus =
  | { kind: "idle" }
  | { kind: "generating"; coldStart: boolean }
  | { kind: "success"; result: RemoteGenerationResult; coldStart: boolean }
  | { kind: "error"; error: GeneratorApiError; coldStart: boolean };

export const GENERATOR_API_UNCONFIGURED_MESSAGE =
  "Generator API is not configured. Set the VITE_GENERATOR_API_URL build variable to enable remote generation.";

export function useGeneration() {
  const apiUrl =
    (import.meta.env.VITE_GENERATOR_API_URL as string | undefined)?.trim() || undefined;

  const [status, setStatus] = useState<GenerationStatus>(() =>
    apiUrl
      ? { kind: "idle" }
      : {
          kind: "error",
          error: new GeneratorApiError(
            "unavailable",
            GENERATOR_API_UNCONFIGURED_MESSAGE
          ),
          coldStart: true,
        }
  );

  // The first request may hit a cold remote GPU and take noticeably longer.
  const coldStartRef = useRef(true);
  const aliveRef = useRef(true);
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    aliveRef.current = true;
    return () => {
      aliveRef.current = false;
      // Abort in-flight work on unmount so nothing resolves into a dead tree.
      controllerRef.current?.abort();
    };
  }, []);

  const generate = useCallback(
    async (
      options: RemoteGenerationOptions,
      token: string
    ): Promise<RemoteGenerationResult> => {
      if (!apiUrl) {
        const error = new GeneratorApiError(
          "unavailable",
          GENERATOR_API_UNCONFIGURED_MESSAGE
        );
        if (aliveRef.current) {
          setStatus({ kind: "error", error, coldStart: true });
        }
        throw error;
      }

      const coldStart = coldStartRef.current;
      const controller = new AbortController();
      controllerRef.current = controller;
      if (aliveRef.current) {
        setStatus({ kind: "generating", coldStart });
      }

      try {
        const result = await generateRemoteImage(
          apiUrl,
          options,
          token,
          controller.signal
        );
        coldStartRef.current = false;
        if (aliveRef.current && !controller.signal.aborted) {
          setStatus({ kind: "success", result, coldStart: false });
        }
        return result;
      } catch (error) {
        const wrapped =
          error instanceof GeneratorApiError
            ? error
            : new GeneratorApiError("unknown", "Generation failed unexpectedly.");
        if (aliveRef.current && !controller.signal.aborted) {
          setStatus({ kind: "error", error: wrapped, coldStart });
        }
        throw wrapped;
      } finally {
        if (controllerRef.current === controller) controllerRef.current = null;
      }
    },
    [apiUrl]
  );

  // Cancels the browser request. The server may still finish the work and
  // count quota; this only stops the client from waiting or updating.
  const cancel = useCallback(() => {
    controllerRef.current?.abort();
    controllerRef.current = null;
    if (aliveRef.current) setStatus({ kind: "idle" });
  }, []);

  return { apiUrl, status, generate, cancel };
}
