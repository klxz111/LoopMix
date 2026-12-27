# Loop-Latent Phase3 阶段记录 2026-12-27

## 结论
unified g 赢 split。三 seed 全赢。差 -0.0019。小但一致。全局阻尼够。split 不需要。架构简单。scale 上 unified。

## 6 run 数值（best=final, best_step 1999, velocity MSE）
| run | best/final |
|---|---|
| split s0 | 0.951684 |
| split s1 | 0.979063 |
| split s2 | 0.976243 |
| unified s0 | 0.947969 |
| unified s1 | 0.978070 |
| unified s2 | 0.975256 |

## AGGREGATE
- split 0.9690 ± 0.0123
- unified 0.9671 ± 0.0136
- unified-split -0.0019。配对 s0 -0.003715 / s1 -0.000993 / s2 -0.000987
- floor s0 2.162541。std_v 1.463439
- eval_shuffle unified s0 1.0304。shuffle train run best 1.261675 final 1.262668。语言真用。

## 架构
Qwen3.5-0.8B。prelude 0-11 冻结。looped core 12-15 全解冻 ~83M。coda 16-23 冻结。R=8。h+=(g/R)F(h)。unified 单 g vs split g_context/g_action。语言真实 token 序列。register×4。action slot Rectified Flow。DDP micro64×2=global128。ck=all。eval2048/500步。finitefix init_scale64。grad_clip1.0。2000步/run。ms/step ~2590。util 99.2/99.2。peak ~5054MB/卡。samples/s ~49.4。

## 数据量
BridgeData V2 8192 language episodes。120037 windows。train105404 val14633。latent cache ~527MB Kaggle。本地 data 124M（probe+pusht）。原始全集 117GB train。语言上限 ~37k episodes。

## Quota / Kaggle
notebook notebooka1bef3bc3f。dataset loop-latent-smoke v16 private（ddpfix zip）。Version #5 Successful 保存 6runs+shuffle。quota 约剩 3h/30h（19:36 时 5h37m，后续消耗）。停。

## 代码清单（本地 ~/workspace/projects/loop-latent/）
- model/: phase3_core.py, loop_block.py, rectified_flow.py, qwen_encoder.py, lang_encoder.py, role_gated_loop.py, flow.py
- train_phase3.py（主）, train_phase2.py, train_phase0.py, train.py, train_real.py, train_v2.py, train_phase3_prep.py
- kaggle/: phase3_matrix.py（主）, phase3_smoke.py, phase3_probe_smoke.py, phase3_ddp_probe_smoke.py, phase2_*.py, phase1_*.py, phase0_smoke.py, formal_matrix.py, audit_checkpoint.py
- pipeline/: bridge_rlds.py, preencode_bridge.py, preencode_pusht.py, extract_languages.py, split.py, mixer.py, cache.py, stats.py, subset.py, pusht.py
- tests/, analyze_phase1/2.py, measure.py, backfill_probe.py, diag_mix.py
- 文档: PHASE3.md, PHASE3_MATRIX.md, PHASE3_FINITE_FIX.md, PHASE3_OOM_FIX.md, PHASE3_PROBE_SMOKE.md, PHASE3_DDP_PROBE.md, PHASE2.md, PHASE1.md, PHASE0.md, PREP.md, README.md
- weights/ 1.7G Qwen3.5-0.8B。runs/ 162M 本地。data/ 124M。
- zip: loop-latent-phase3-matrix-ddpfix.zip 95K（当前）, matrix 96K, ddpprobe 88K, probesmoke 79K, finitefix 68K, oomfix 61K, phase3 55K, phase2 系列, phase1/0 系列。

## 已知问题
- 日志 step500 val 与 result history 口径差（1.2024 vs 1.1548）待查。
- session 多次断开/Starting。输出冻结。done.json 续跑救回。
- unified DDP bug 已修（find_unused+readout外算loss，dummy-zero入图）。

## Next scale
数据 8k→20k episodes。锁 val 切分。固定 2000 步。D20 比基线 0.9480 好 0.02+ 数据轴成立。打平转步数/容量。提案 workspace/proactivity/2026-12-27-evening/phase4-scale-gate-2026-12-27.md。等 evan/Gemini 定。未跑。
