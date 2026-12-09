# ADR-069: Migrate the Production Generator from FLUX.1-schnell to FLUX 3 Image Klein

- **Status:** Proposed
- **Date:** 2026-12-09
- **Related:** ADR-048/051/054 (Modal paths), ADR-057 (Modal CLI),
  README "Production Generator", `frontend/src/api/generatorApi.ts`
- **Owner:** d-oit (the Modal serving repository is not this one)

## Context

The production web generator is a GPU-served FLUX.1-schnell breed LoRA behind
the Modal API. The browser only talks to that API (`POST {apiUrl}/generate`,
`breed_index`, nullable `seed`, bearer token; raw PNG plus `X-Seed` and
`X-Generation-Seconds`), so this repository holds the client, docs, captions and
e2e mocks only. The FLUX training and serving code lives elsewhere.

As of 2026-12-09, Black Forest Labs lists FLUX.1 only under "Earlier FLUX
models". The current lineup (verified against
[the official release notes](https://docs.bfl.ml/release-notes)):

| Model | Status | Notes |
| - | - | - |
| FLUX 3.1 Image | Latest image model, GA 2026-12-03 | Up to 4K, editing, multi-reference, bounding boxes |
| FLUX 3.1 Video | Latest video model, GA 2026-12-09 | Not relevant here |
| FLUX 3 Image Klein | Latest **open weights**, released 2026-10-15 | 5.6B parameters, Distilled + Base variants |
| FLUX.1-schnell | Earlier model | Current base of the breed LoRA |

FLUX.1-schnell is Apache-2.0. Klein's weights are under the **FLUX Kommunity
License v1.0** ([LICENSE.md](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md)):
commercial use of outputs, and production use solely to generate them, is
licensed only while the licensee and its affiliates have gross annualized
revenue below **US$5,000,000**; above that a commercial license from BFL is
required. Qualifying users must keep content filters or review outputs and
disclose AI generation where the law requires it.

## Decision

Migrate the generator base to **FLUX 3 Image Klein**, training on **Klein Base**
and serving with **Klein Distilled**. Keep the existing browser API contract
unchanged; only the server behind it changes.

### Why Klein rather than FLUX 3.1 Image

1. Klein is open weights and explicitly intended for LoRA training; the
   3.1 Image API is a hosted endpoint with no published open weights.
2. The current architecture trains a breed LoRA, so a fine-tunable base is
   required. BFL designates Klein Base (50 steps, CFG 3.5) for fine-tuning,
   LoRA training and research; the Distilled variant (16 steps, CFG 1) is for
   fast inference ([Klein docs](https://docs.bfl.ml/flux_3/flux3_image_klein.md)).
3. A rank-32 LoRA trained on Base loads into Distilled without conversion
   (LoRA scale ~0.75, 0.5-1.0 acceptable).
4. 5.6B parameters runs on consumer GPUs down to an RTX 3090; BFL's LoRA guide
   asks for at least 24 GB VRAM, which every Modal GPU class used here meets.

### Training plan (Klein Base)

Starting point is BFL's published recipe
([LoRA guide](https://docs.bfl.ml/flux_3/flux3_image_klein_lora_guide.md)),
adapted to 13 breed conditions:

| Setting | BFL recipe | Proposed here |
| - | - | - |
| Base model | `black-forest-labs/flux-3-image-klein-base` (gated; accept license on HF) | same |
| Tooling | AI Toolkit (`arch: flux3`) or Diffusers DreamBooth | AI Toolkit first, Diffusers as fallback |
| LoRA rank / alpha | 32 / 32 | 32 / 32 |
| Resolution | ~1 MP, native aspect ratio | 1024x1024 to match the API output |
| Optimizer | AdamW, betas (0.9, 0.95) | same |
| Learning rate | 1e-4, 200 warmup, constant | same; `cosine` is the documented alternative |
| Timesteps | `timestep_type: shift` | same; the guide calls it the highest-impact setting |
| Steps | 4,000, checkpoint every 250 | Tune on validation loss; start at 4,000 |
| Dataset | 20 images, trigger-word captions | Oxford-IIIT Pet cat images, captions naming the breed |
| Hardware | 1 GPU, ~4.5 h | Modal GPU, one session per training slice |

The breed condition is carried by the caption (the breed name is the
conditioning signal), so the dataset must have one caption per image that
names the breed. Whether the current breed LoRA was trained with a trigger
token or breed-index conditioning is unknown from this repository
[INFERENCE: the server-side training code decides this].

### Serving plan (Klein Distilled)

| Setting | Value |
| - | - |
| Endpoint contract | Unchanged: `POST {apiUrl}/generate`, `{breed_index, seed}`, bearer auth, PNG body, `X-Seed`, `X-Generation-Seconds` |
| Model | Klein Distilled + breed LoRA at scale ~0.75 |
| Steps / CFG | 16 / 1 |
| Prompt upsampler | `black-forest-labs/flux-3-image-klein-pup`; BFL says always run it (adds a 9B model to GPU memory) |
| Output | 1024x1024 PNG by default |
| Suggested GPU | A100 40GB or larger to hold the model plus the upsampler; measure cold start on Modal |

The frontend needs no protocol change. Its caption and docs must change
(`GeneratePage.tsx`, `README.md`) once the server actually runs the new model.

## Consequences

- Better image quality and a supported, current base model.
- A license change from Apache-2.0 to the FLUX Kommunity License: the $5M
  revenue condition must be checked by the deployment owner, and the README's
  licensing paragraph must be rewritten.
- The weights are large (Klein is 5.6B parameters, plus the 9B prompt
  upsampler), so VRAM and cold start will likely exceed the current service;
  measure on Modal before switching.
- The breed LoRA must be retrained, so old and new outputs are not comparable;
  keep the old checkpoint for rollback.
- This repository's e2e suite is unaffected (mock API), but the docs, caption
  and license text are not correct until the server is migrated.

