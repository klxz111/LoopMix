# loop-latent 阶段性记录（2026-12-27）

口径统一：best/final val_loss = Rectified Flow velocity MSE（标准化 action 空间，v*=a−ε 全 detach），不是 action MSE。anytime_action_mse = 单步外推 MSE(x_t+(1−t)v_pred, a)，带 (1−t)² 因子，量级约 velocity/3。

## 1. 代码清单

根目录 `~/workspace/projects/loop-latent/`（本机核对 2026-12-27）：
- 文档：README.md、PHASE0.md、PHASE1.md、PHASE1_FIX.md、PHASE2.md、TIME_ESTIMATE.md、matrix-2026-12-26.md（v1 作废）
- model/：loop_block.py（4 更新 add/replace/gated/mix × 3 norm pre/post/reset + step_scale）、rectified_flow.py、flow.py、qwen_encoder.py、lang_encoder.py
- pipeline/：split.py、mixer.py、cache.py、stats.py、pusht.py、preencode_pusht.py、bridge_rlds.py（纯 Python TFRecord 解析）、preencode_bridge.py、subset.py
- 训练：train.py、train_real.py、train_phase0.py、train_phase2.py、train_v2.py、measure.py、diag_mix.py、backfill_probe.py、analyze_phase1.py、analyze_phase2.py
- kaggle/：smoke_scan.py、formal_matrix.py、phase0_smoke.py、phase1_matrix.py、phase1_supplement.py、audit_checkpoint.py、phase2_preencode.py、phase2_matrix.py、phase2_step_ablation.py、phase2_gated_euler_repro.py、phase2_fixed_eta.py
- tests/：smoke_test.py、test_loop_block.py、test_phase0.py、test_phase2.py、test_v2.py
- data/ 124M（pusht 全量、cache、bridge_probe shard0）；runs/ 162M（本机 6 runs）；weights/ 1.7G

zip 包（~/workspace/projects/，本机 ls 核对）：
- loop-latent-smoke.zip 174K → Kaggle dataset v1
- loop-latent-formal.zip 5.8M → v2
- loop-latent-phase0.zip 11M → v3
- loop-latent-phase1.zip 11M → v4
- loop-latent-phase1-fix.zip 11M → v5
- loop-latent-audit.zip 5.9M → v6
- loop-latent-phase2.zip 94K → v7
- loop-latent-phase2-step.zip 98K → v8
- loop-latent-phase2-repro.zip 101K → v9
- loop-latent-phase2-fixed.zip 104K → v10

Kaggle：私有 dataset hangyulv/loop-latent-smoke（v1–v10 均 Private）；私有 notebook notebooka1bef3bc3f，交互式 GPU T4 x2，禁用后台 commit（曾排队 60 分钟）。2026-12-27 00:30 session 已运行 9h29m/12h，剩 2h31m，GPU 配额 10:18/30h。Bridge cache 与全部 runs 结果只在该 session /kaggle/working，熔断前须保存/回传。

## 2. 数据集

- PushT：206 集 / 25,650 帧 / 96×96，MIT。episode 级 split tr/va/te=174/25/7，窗口 tr 4746 / va 731。Qwen 视觉塔预编码 latent cache 本机 data/cache/pusht_qwen_latents_fp16.npy（5674 帧，1024 维）。std(v_target)=1.4373，零速度地板 2.0691。
- BridgeData V2：OXE RLDS 公开 GCS，train 53,191 集/1024 shards/117.1GB，CC BY 4.0。流式抽 218 shards 达标停，8192 有语言集，120,037 窗口（tr 105,404 / va 14,633），action chunk 8×7=56 维 per-dim 标准化，语言冻结 Qwen 文本塔 mean-pool 1024 维（512 维自带 embedding 存回退）。cache 约 268MB，在 Kaggle working data/cache/bridge，本机仅 bridge_probe（shard0，35 集/497 窗口）。std(v_target)=1.3765，零速度地板 1.8950（val 前 512 窗口估计，噪声 ±0.01）。
- 权重：Qwen/Qwen3.5-0.8B，Apache-2.0，1.77GB，sha256 04b1c301…4696，本机 weights/Qwen3.5-0.8B/；Kaggle working 另有一份（HF 缓存命中）。只用冻结视觉塔（153 tensors）+ 文本塔，底座 LLM 本体未用。
- 人类数据（Ego4D/SSv2/EPIC）4:6 方案未执行，Ego4D 未签约。

## 3. 结果账本

### Phase 0（PushT，mix+pre R4 dim1024）
防塌缩单测全过（∇target=0、零映射 loss=地板 2.2237）。Kaggle 步时 16.8ms，显存 300MB，val 12.52→1.51（旧 val 6 集）。末轮范数 51.7→19.4 为结构收缩非 fp16（fp32 同样，slot 输入范数 116 未归一化主导）。

### Phase 1（PushT，4 配置 × R{4,16} × 3 seeds + R1/R2 补充 = 36 runs，1500 步）
明细表为准（analyze 汇总有 bug，见 §4）。best val：
- add+pre：R1 1.065 / R2 1.065 / R4 1.035 / R16 0.990
- gated+pre：R1 1.065 / R2 1.062 / R4 1.039 / R16 1.011
- mix+pre：R4 1.056 / R16 1.60（1.61 来源，三种子一致）
- replace+post：R4 种子分化（1.98/1.14/1.04），R16 全崩 ~2.0
探针：position R2 全程 ~0.99，action R2 0.34→0.42 缓升；replace 第 2 轮 position 崩至 0.15 后为负（信息洗掉）；mix position 衰减至 0.46。
H 判定（spec 对齐）：H1 不显著（范数涨 29→72，性能差在噪声内）；H2 支持（不动点钉 32，cosine 恒 1）；H3 不显著（gated 最低差 0.005）；H4 支持（探针时序）；H5 不显著/优势不成立（mix 方向为负）。
mix 452–676 排查：α=sigmoid 恒 0.502 未越界，非发散，是收缩映射不动点量级，未归一化 embedding 撑大 F(h)。修复方向 slot 输入归一化，记账未重跑。

### Phase 2（Bridge，add/gated × R{2,4,16} × 3 seeds = 18 runs，4000 步 batch64）
best/final mean±std：add R2 1.122±0.002 flow / R4 1.313 collapse / R16 1.162 final 爆 166；gated R2 1.123 flow / R4 1.165 / R16 1.158 final 4.73。R 增大不拉增益反而崩，R2 最稳。地板 1.895，R2 低 41%。

### 步长消融（seed0，8 runs）
gated+euler(1/R) R16 best 1.082 attractor grad 峰 1.2，vs none final 11.93 grad 峰 188 万；gated none R4 1.110 > euler R4 1.151；add euler R16 塌 1.258。判定步长单独不够（add），gated 吃步长。

### gated+euler 复现（18 runs，3 seeds）
best：R2 1.116±0.005 / R4 1.148±0.031 / R8 1.093±0.005 attractor 最稳 / R16 1.106±0.025（seed1 final 1.60）。判定 partial，seed0 1.082 为幸运种子。gated none R8 1.363 collapse，1/R 在 R8 已必须（R*≤8）。add euler R16 1.289 collapse 三种子。
门控曲线 g(r) 平：门控是单个可学习标量，g=sigmoid(logit)，全轮/token/batch 共享，输入无关。euler 下 g 学到 ~0.12，none 下 ~0.41。有效步长 g/R：R8 ~0.015，R16 ~0.009。机制是全局阻尼，不是逐轮刹车。

### 固定 η 对照（add，6 runs）
fixed R8 η=0.015 best 1.130±0.036 final 1.356，vs gated 1.093±0.005 差 0.037；fixed R16 η=0.009 best 1.176±0.026 final 1.727，vs gated 1.106 差 0.070。grad 峰上千。判定：可学习门控关键，小步长 alone 不够。门控无按样本/通道方差，差异来自可学习性（g 0.5→0.12 隐式调度 + F 尺度共适应）。

### 机制结论
甜点 gated+euler R8（1.093±0.005）。英雄是可学习标量门控 × 1/R 全局阻尼。replace 洗信息，mix 不稳，add 不吃步长。

## 4. 红线、作废与已知缺陷

红线：v1 60-cell 矩阵排名与 attractor 10/12 结论全部作废不引用；λ（dynamics 正则）=0 锁定；Kaggle 交互式 only；done.json 断点续跑；不全量下载/预编码未经批准。
作废数字：0.311 是 action MSE 误标 velocity（1.0105/3≈0.337）；地板曾误写 1.0，实为 ~2.0（PushT 2.0691 / Bridge 1.895）；analyze_phase1 汇总与明细表趋势相反，明细表为准。
缺陷：探针变量遮蔽（probes={}）致 Phase1 首报探针全空，已修并补算；backfill 整份回写 result.json 更新 mtime（不重算 val）；git hash 字段 Phase1 缺失，Phase2 已补 config/code hash 且混合版本拒绝判定；grad_norm 日志口径 Phase2 步长消融起改为 unscale 真单位，与矩阵期不可直接比；Kaggle 结果只在 session working，未 Save Version（禁后台 commit），有熔断丢失风险。

## 5. 下一步候选（均未批准）

- slot 输入归一化（mix/add 稳定性）
- 逐轮/通道/输入依赖门控（真 g(r) 曲线，验逐轮刹车假设）
- obs 历史帧（R 差距拉不开时的下一变量）
- 语言消融（lang512/置零，查语言捷径）
- 人类数据 4:6（Ego4D 签约待 evan）
- 结果快照冻结（runs 哈希清单，防数字漂移）
