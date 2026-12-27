# LoopMix

Loop residual dynamics for latent action-thinking in small MLLMs.

`h += (g/R) * F(h)` — gated residual accumulation in a weight-shared looped core.
Action enters latent via rectified flow. No action head. No external modules.

Base: Qwen3.5-0.8B. Prelude 0-11 frozen → looped core 12-15 (83M, R=8) → coda 16-23 frozen.
Language as real token sequence. Register x4.

## Key result (Phase3, BridgeData V2 8192 episodes)
unified g 0.9671±0.0136 vs split g_think/g_action 0.9690±0.0123.
Global damping suffices. Shuffle-lang 1.2617 proves language use.

## Structure
- `docs/` spec, plan, records
- `src/model/` loop block, phase3 core, rectified flow
- `src/pipeline/` data split, mixer, cache, preencode
- `experiments/` phase0-3 logs, kaggle scripts
- `results/` summary numbers
- `tests/`

Weights and data caches not included. See docs/ for reproduction.
