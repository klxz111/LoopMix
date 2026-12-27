# Phase 1 — 最小证伪矩阵准备（2026-12-26）

红线：v1 结论作废不引用；λ=0 锁定；Kaggle 交互式 T4 only（禁用后台
commit）；done.json 断点续跑；不开 Phase 2 预编码。

## 三项微调
1. val 扩容：episode 级 tr/va/te = 174/25/7（val_frac=0.11,
   test_frac=0.035, split seed 0 固定），窗口 tr 4746 / va 731
   （原 193/6/7、5354/123）。预编码 latent 缓存覆盖全部 episode
   窗口起点（5674 帧），新 val 窗口全覆盖，无需补编码。
   记录 best_val_loss + best_val_step 与 final_val_loss；
   val 评估用全部 731 窗口（原截断前 512 已修）。
2. 末轮范数骤降排查（mix+pre R=4，本机 fp32 训 300 步同权重对照）：
   - fp32 范数（mean 两 token）77.5→62.7→69.4→58.2→27.2，
     末轮骤降在 fp32 同样出现。
   - 同权重 fp16-cast 前向：77.5→62.7→69.5→58.2→27.2，
     与 fp32 差 <0.1%；t=1 边界 105.9→80.2→80.3→59.8→25.5，
     fp16 同样 <0.1%；全程 finite，max|h|=19（远离 fp16 上限）。
   - 结论：结构收缩，非 fp16 溢出/精度抖动。逐 token 看：
     slot 输入范数 116.5（x_embed+time_mlp 未归一化）逐轮衰减
     84.5→59.7→39.3→21.3；think 38.5→40.9→79.2→77.0→33.0；
     alpha=sigmoid(alpha_logit)=0.502。mean 范数被 slot 大范数主导，
     Phase 1 结果含 residual_norms_think/slot 分开报。
   - 注：本机范数绝对值大于 Kaggle Phase 0（43→19.4），因 val
     扩容后 train 标准化统计变化；形态一致。
3. 矩阵：kaggle/phase1_matrix.py，4 配置（add+pre / replace+post /
   gated+pre / mix+pre）× R∈{4,16} × 3 种子 = 24 runs，
   1500 步/run（batch32，≈10.1 epoch），λ=0，done.json 跳过已完成，
   汇总 runs/phase1_summary.json。探针只在终局评估（原每 val 都算
   ridge，已改，省时且不影响终局指标）。

## 动力学分类（λ=0，规则预先写死，train_phase0.dynamics_class）
- collapse：范数/loss 非有限，或末范数 >3× 输入，或 <0.1× 输入，
  或 final_val_loss > 2.0（零速度地板 ~1.0 的 2 倍）。
- attractor：末相邻 cosine > 0.99 且末范数比 ∈ [0.95, 1.05]。
- flow：其余（范数有界、状态仍在动）。

## 汇总与判定
analyze_phase1.py：24 runs → best/final val mean±std、R16 动力学与
逐轮范数/cosine、anytime MSE 与 position/action R2 时序、H1-H5
支持/证伪/不显著。判定标准预先写死在脚本 docstring（效应须超
pooled seed std 且 >0.05）。合成 24 runs 已验证脚本跑通。

## 本机验证
- test_phase0.py 全过（防塌缩等）。
- phase1_matrix.py 小步逻辑：PHASE1_STEPS=3 LIMIT=2 跑通 2 runs，
  done.json/result.json 落盘（测试产物已删）。
- 本机 fp32 单 cell 300 步：best_val 1.240@200，final_val 1.330。

## 时长估算（标估算）
R4 步时实测 16.8ms（Kaggle Phase 0）；R16 外推 45-67ms/步
（固定开销+轮数线性，上界纯线性）。纯训练：12×1500×16.8ms=5.0min
+ 12×1500×(45-67)ms=13.5-20.1min；加 val 评估/探针/启动开销
30-60%，总计约 25-40 分钟，单次交互式会话内。

## Kaggle 运行（主 agent）
更新私有 dataset（loop-latent-phase1.zip）→ 交互式 session T4 →
复制 loop-latent 到 /kaggle/working → `python kaggle/phase1_matrix.py`
→ `python analyze_phase1.py --runs runs --out runs/phase1_report.md`
→ 回传报告四项。禁止后台 commit。
