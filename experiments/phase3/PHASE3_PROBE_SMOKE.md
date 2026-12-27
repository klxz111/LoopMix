# Phase3 合并 Probe + Finite Smoke（Gemini 裁定执行，2026-12-27）

一次后台 run 两段。不用 draft。FAIL 不进矩阵。

## 裁定落实

1. eval_max_val 8192→2048（trainer 默认）；smoke val-every 100，矩阵 250；每步 24 次 float() 同步已干掉（collect_stats 只 step0/eval 首 batch）。
2. checkpointing 探 ck=none 与 ck=frozen（四档保留：all/frozen/core/none）。
3. batch 探 128/256/512，accum=1。
4. 双卡只 DDP（torchrun --nproc_per_node=2），DataParallel 已删（代码无 nn.DataParallel）。DDP allreduce 只有可训梯度（core 83M）；矩阵 per-rank batch=selected//2，有效 batch=selected，样本/步与 smoke 一致。
5. fla、torch.compile 砍掉，不赌。
6. util 目标 40–70%（T≈15 参考实现）；主指标 samples/s、ms/step、peak_gpu_mb。nvidia-smi 1s 采样，稳态=段后 85%（去加载/warmup），报 mean/p90。eval 窗口未单独剔除（eval2048 很短，近似已注明）。
7. 步数不砍：矩阵 2000 步。DDP 估算 >7h 才 --steps 1500（脚本打印 REDUCE_TO_1500）。
8. 已改一半保留：ck 四档、collect_stats、mask 缓存、eval2048、gpu-cache、fused AdamW。finitefix 保留：scaler init64、growth 拉满、unscale 后测 norm、有限才 clip、跳步不推进 lr。
9. prelude/coda/embed/final_norm requires_grad=False，core 全 True，启动断言打印 FROZEN_ASSERT，写入 result.json。

## 两段设计（kaggle/phase3_probe_smoke.py）

- A probe：ck{none,frozen} × batch{128,256,512}，各 20 步 unified R8。OOM 记 FAIL 继续。选档：peak≤12500MB 且 steady samples/s 最高（step_times[5:] 中位，实际 avg_batch 记录）。probe.json resumable。
- B smoke：胜出 ck/batch，200 步 unified/split/shuffle-lang，val-every 100。done.json resumable。
- 闸门：finite（loss_nf=0、unmanaged=0、params_finite、skipped≤2/200）+ rel_update 1–30% + language_used（>0.02）+ below_floor。FAIL 抛错停，矩阵脚本也拒绝。
- 打印：PROBE 表、SELECTED、每 run std_v/floor、best/final、grad_peak、loss_nf/managed/unmanaged/skipped、params_finite、scaler、group_nf、frozen、step0 rel_updates、g、ms/step、peak、util、MATRIX_ESTIMATE、SMOKE_CHECKS/GATE。
- summary：runs/phase3_probe_smoke_summary.json（+ phase3_smoke_summary.json 副本）。

## 本地验证（2026-12-27，本机无 CUDA）

- py_compile：train_phase3.py、model/phase3_core.py、kaggle/phase3_probe_smoke.py、kaggle/phase3_matrix.py 全过。
- tests/test_phase3.py ALL PASS；tests/test_phase3_finite.py 5 项 ALL PASS。
- toy 1 步（bridge_probe、split、R2、batch8、ck=none、CPU）：FROZEN_ASSERT 全 true，train 2.5722 val 2.3648 floor 2.268 std_v 1.5043，RESULT 正常。
- DDP 双进程 CPU toy 本地未验证：VM loopback TCP 被拦截（TCPStore magic mismatch，任意端口），手动双进程 file-store 又 OOM（两份全模型超 RAM）。DDP 代码路径已审查（wrapper 同步 core+special+gate、find_unused_parameters、rank 分片、rank0 写结果），NCCL 真验证只能 Kaggle 矩阵首 run。PHASE3_INIT_METHOD env 可覆盖 init store。
- 未测：T4 上 ck=none 显存、batch512 是否 OOM、真实 util、DDP NCCL 加速（1.7x 为估算假设）。

## 时间估算（quota 剩 ~15.2h）

- probe 6 配置 ×（加载+20 步）：约 10–20 分钟（加载占大头）。
- smoke 3×200 步：按胜出 ms/step，batch256 预计 15–30 分钟。
- 合计目标 0.5–0.8h。矩阵 6×2000 DDP 目标 3–6h、上限 7h。保留 ≥5h 不动。

## Kaggle 单 cell（主 agent）

dataset 更新 v14 = loop-latent-phase3-probesmoke.zip（private，删旧 zip）。
notebook 单 code cell：恢复 bridge cache（含 parts/）+ weights，复制代码保留 runs/cache/weights，然后：

```bash
cd /kaggle/working/loop-latent && python -u kaggle/phase3_probe_smoke.py
```

Save & Run All 后台提交，保存 output。PASS 后矩阵（另一次提交）：

```bash
cd /kaggle/working/loop-latent && python -u kaggle/phase3_matrix.py
```
