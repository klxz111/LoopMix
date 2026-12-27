# Phase3 DDP Probe + Finite Smoke（2026-12-27）

## 为什么改

单卡 probe ck{none,frozen}×batch{128,256,512} 全 OOM。peak 14739/15360MiB。util mean 7–20%。smoke 未开始。

代码审查发现根因 bug：`device="cuda:0"` 后 `device=="cuda"` 全 False。

- autocast 关
- gpu-cache 关
- 冻结层 dtype bf16。T4 无 bf16 tensor core
- fused AdamW 关
- peak_gpu_mem_mb=None

已修 `is_cuda=device.startswith("cuda")`。这解释全 OOM。ck=all batch128 旧 peak 4.9GB 是 bug 引入前。

## DDP 代码审查修复

1. step0 rel_updates 改 pre-loop no_grad raw forward。旧代码首个训练 micro 走 raw。梯度不 allreduce。双 rank 首步后发散。
2. eval 全程 raw。旧代码 eval 后续 batch 走 DDP forward。no_grad 下仍触发 collective。
3. make_batches epoch 种子。双 rank 批次表一致。旧代码 rng 消耗不同会分叉。
4. DDP：broadcast_buffers=False。bucket_cap_mb=100。find_unused 只 unified（split 双 gate 都用）。
5. init_process_group timeout 3min。单 rank OOM 不挂 peer 30min。
6. finite 计数、peak 跨 rank MAX 聚合。samples_seen×world。闸门看最差 rank。
7. eval-batch=128。防 eval batch256 在 ck=none 下 OOM。训练 per-rank 小不代表 eval 安全。
8. torchrun 用 `sys.executable -m torch.distributed.run`。每配置换 master_port。防 TIME_WAIT。
9. probe 子进程 timeout 900s。smoke 3600s。log 落盘。失败分类 OOM/DDP_STARTUP/TIMEOUT/OTHER 并打印尾 15 行。

DDP 本地仍未验证。VM loopback TCP 被拦截。无 CUDA。NCCL 真验证在 Kaggle 首个 probe 配置。

## Probe 设计（kaggle/phase3_ddp_probe_smoke.py）

- DDP 优先：ck{none,frozen,all} × 有效 batch{128,256,512}。per-rank 64/128/256。各 20 步 R8 unified accum1。共 9 配置。
- 选档：peak≤12.5GB/卡（alloc peak 与 nvidia-smi peak 取大）且 steady samples/s（有效）最高。
- util 双卡 nvidia-smi 1s。steady mean/p90（去前 15%）。mem peak 全段。
- 无 DDP 配置 ok：fallback 单卡 ck=all batch{256,512}。打印原因分类。summary 记 ddp_ok=False。矩阵届时保持单卡。
- 胜出配置 smoke 200 步 unified/split/shuffle。DDP 胜出则 smoke DDP。有效 batch 不变。
- finite 闸不变：loss_nf=0、unmanaged=0、params_finite、skipped≤2/200。加 rel_update、language_used、below_floor。
- MATRIX_ESTIMATE 用实测 ms/step 直接算 6×2000。无 1.7x 假设。>7h 打印 REDUCE_TO_1500。
- 新 run 名 phase3ddpprobe-* / *-ddpprobe。不复用旧单卡 probe.json。done/probe resumable。
- summary：runs/phase3_ddp_probe_smoke_summary.json + phase3_probe_smoke_summary.json（矩阵读后者，selected 含 mode/ck/有效 batch/per_rank/ddp_ok）。

## 时间估算

- probe 9 配置。每配置双进程加载权重+cache。约 15–30 分钟。OOM 配置快失败。
- smoke 3×200 步。按胜出 ms/step。预计 10–25 分钟。
- 合计约 0.5–0.9h。quota 剩约 14.5h。

## Kaggle 单 cell（主 agent）

dataset 更新 = loop-latent-phase3-ddpprobe.zip（private，删旧 zip）。
notebook 单 code cell：恢复 bridge cache（含 parts/）+ weights，复制代码保留 runs/cache/weights，然后：

```bash
cd /kaggle/working/loop-latent && python -u kaggle/phase3_ddp_probe_smoke.py
```

直接 draft 跑（evan 决定不要后台排队）。PASS 后矩阵：

```bash
cd /kaggle/working/loop-latent && python -u kaggle/phase3_matrix.py
```
