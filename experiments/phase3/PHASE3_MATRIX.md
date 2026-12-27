# Phase3 正式矩阵（2026-12-27，evan 指令）

## 不再 probe

不再跑任何 micro-probe，不拆 smoke。直接稳配置开跑，闸门内联。

## 固定配置

- 双卡 DDP：micro_batch 64 × 2 = global 128，accum 1。DataParallel 禁用。
- ck=all（保底，不赌 ck=off/frozen）。
- eval_max_val=2048，每 500 步 eval（step 0/500/1000/1500/1999）。
- collect_stats 只在 log/eval 步：训练 forward 恒 collect_stats=False，step0 与 eval 首 batch 开。
- finitefix：init_scale=64，unscale 后测 norm，有限才 clip，跳步不推 lr。
- done.json 断点续跑：已完成 run 跳过并打印 summary。
- R8，warmup 100，core lr 2e-4，slot/gate lr 1e-3，grad_clip 1.0，λ=0。

## 顺序与闸门

split s0 → unified s0 → split s1 → unified s1 → split s2 → unified s2，各 2000 步。交错顺序，中途停也有成对 seed。

闸门内联首 run 第 200 步（train_phase3.py `--gate-check-step 200`，仅 split s0）：

- 校验 loss_nf=0、unmanaged=0、params_finite、skipped≤2。计数跨 rank 取最差，双 rank 同分支。
- 通过：打印 GATE200_PASS + gate200.json，同 run 不停车继续，矩阵跑完。
- 失败：打印 GATE200_FAIL + GATE200_SCENE（计数/分组/g/rel_updates/floor/std_v/peak），exit 3 abort。矩阵脚本打印 log 尾 40 行 + gate200.json + util，整矩阵 abort，不继续后续 run。

上限 7h 硬卡：每 run subprocess timeout = 剩余时间；到 cap abort 吐现场。每 run 后打印投影 6-run 总时长。

## 每 run 报告

RUN_SUMMARY 一行 JSON：std_v、floor、best/best_step、final、eval_shuffle、grad_peak、loss_nf、managed、unmanaged、skipped、params_finite、g_context、g_action、rel_updates（step0+final）、gate_check、ms/step、samples/s（steady+wall）、peak/卡、util 双卡 mean/p90（nvidia-smi 1s，去前 15%）+ mem peak、wall。

矩阵后 AGGREGATE：split/unified best/final mean±std、floor、std_v、g 列表。

## shuffle 最后

矩阵后时间够才跑 unified shuffle-lang 200 步（val_every 100）。旧 smoke 已验语言真用上（shuffle 1.7047 vs split 1.3523）。时间不够打印 SHUFFLE_SKIPPED，不硬挤。

## 本地验证（无 CUDA）

- py_compile：train_phase3.py、kaggle/phase3_matrix.py 过。
- tests/test_phase3_matrix.py ALL PASS（顺序/固定配置/闸门判定表/shuffle cmd）。
- tests/test_phase3.py、test_phase3_finite.py ALL PASS。
- dry-run 打印 6 条命令核对：gate200 只首 run。
- toy CPU bridge_probe split R2 batch8 3 步 gate-step2：GATE200_PASS（loss_nf0 unmanaged0 skipped0 params_finite），best/final 2.1069，floor 2.157，std_v 1.4671。
- DDP/NCCL 本地未验证（无 CUDA，VM TCP 拦截）。首 run 即验证；闸门在 200 步兜底，DDP 启动失败则首 run 直接 abort 吐 log。

## 时间估算

旧单卡 ck=all batch128：2960ms/step。DDP micro64/卡未知，samples/s 以首 run RUN_SUMMARY 为准。6×2000 步：若 ms/step（global128）1500ms，纯训练 5.0h；2000ms 则 6.7h 贴 cap。脚本每 run 投影，超 cap 硬停。

## Kaggle 单 cell（主 agent）

dataset 更新 = loop-latent-phase3-matrix.zip（private，删旧 zip）。
notebook 单 code cell：恢复 bridge cache（含 parts/）+ weights，复制代码保留 runs/cache/weights，然后 draft 直接跑（不要后台排队）：

```bash
cd /kaggle/working/loop-latent && python -u kaggle/phase3_matrix.py
```

断了重跑同一命令：done.json 跳过已完成 run。注意首 run 若已完成，闸门已在其 gate200.json/result 里，不重验。

## DDP unified bugfix（2026-12-27）

split s0 正常，unified DDP backward 崩 `Expected to mark a variable ready only once`。
根因：unified 独有 `find_unused_parameters=True`（gate_logit_action 未用）与
`special.velocity`/readout 参数在 DDP wrapper forward 外算 loss 叠加——unused
图遍历与 autograd hook 把 readout 参数重复标记 ready。checkpoint 无关
（本地 gloo toy：unified+find_unused 崩、split+find_unused 崩、去 checkpoint
同崩、readout 移入 forward 不崩）。
修：unified 的 gate_logit_action 以 0 系数入图（g 值与 gate_logit 梯度不变，
action 梯度恒 0，wd=0 不动），两臂统一 `find_unused_parameters=False`。
语义零变化，split 结果不受影响，done.json 已完成 run 不必重跑。
