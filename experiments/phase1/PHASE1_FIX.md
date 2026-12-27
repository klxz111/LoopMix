# Phase 1 回传修正（2026-12-26，evan 要求）

## Metric 定义（代码核对 train_phase0.py / model/rectified_flow.py）
- **best_val_loss / final_val_loss = Rectified Flow velocity MSE**，
  不是 action MSE。标准化 action 空间（train 集 mean/std）：
  a 标准化 action，eps~N(0,I)，t~U[0,1]（val 固定 seed 999），
  x_t=(1-t)eps+t·a，target v*=a-eps 全 detach 不经可学习投影，
  loss=MSE(v_pred, v*)，v_pred 为末轮 slot 残差经 velocity_readout。
  零速度地板 E||v*||²/2≈1.0。best=val 评估点（每 50 步）最小值，
  final=训练结束评估值。
- **anytime_action_mse[r]**（r=1..R）= MSE(x_t+(1-t)·v_pred_r, a)，
  标准化 action 空间一步外推误差，不是采样 action 误差。
- anytime_velocity_mse[r] = MSE(v_pred_r, v*)。
- probe_r2：think token 残差逐轮（含输入轮 0）ridge λ=10，
  val 前半 fit / 后半 R2；position=标准化 agent_pos，
  action=标准化 action。
- result.json 新增 metric_definitions 字段同上。

## 24 runs mean±std（3 seeds，velocity MSE）
| config | R4 best | R4 final | R16 best | R16 final |
|---|---|---|---|---|
| add+pre | 0.311±0.005 | 0.319±0.007 | 0.314±0.007 | 0.322±0.008 |
| replace+post | 0.761±0.003 | 0.761±0.003 | 0.758±0.002 | 0.759±0.002 |
| gated+pre | 0.308±0.007 | 0.317±0.006 | 0.309±0.004 | 0.311±0.005 |
| mix+pre | 0.317±0.006 | 0.330±0.014 | 0.346±0.024 | 0.355±0.030 |

## H 编号对齐 spec（analyze_phase1.py 已按此判定，标准预先写死：
## 效应须超 pooled seed std 且 >0.05）
- H1 add+pre 范数涨/饱和/先升后降：范数 29→72 涨实锤，best R16
  vs R4 差 +0.003 不超噪声 → **不显著**（涨成立，性能降不成立）。
- H2 replace+post 范数恒定/不动点/梯度截断：范数钉 32、cosine 恒
  1.000、fixed-point 3/3 → **支持**（梯度截断子项仅描述性报告）。
- H3 gated 涨速可学/最优：R16 best 最低（0.309）但与 add 差
  0.005 不超噪声/0.05 → **不显著**（弱方向）。
- H4 任务信息早/action 晚：探针缺失 → **无法判定**，补算后重判。
- H5 mix 优于纯 add/replace（plan 后加）：R16 比 add 差 +0.032、
  0/3 种子、动力学 attractor/collapse/flow 不稳 → 按预注册
  >0.05 门槛为**不显著**；方向为负，mix 优势主张不成立。
  （此前回传 H 标签为配对比较误标，已作废，以本表为准。）

## 探针 bug 根因与修复
evaluate() 内 `probes = {}` 遮蔽同名参数，`if probes:` 恒假，
终局探针从未计算，probe_r2={}，analyze KeyError。已改名 probe_out
修复；本机 2 步验证 probe 非空（position [0.999,0.999]）。
analyze 改容错：缺失报 MISSING，H4 报无法判定，不再崩。
24 runs 探针补算：backfill_probe.py 从 Kaggle working 的
checkpoint.pt 重载算探针写回 result.json，无需重训；
补充 runs 自带探针并断言非空。

## 51.7→19.4 复核（mix+pre R4 末轮范数骤降）
结构收缩，非 fp16。证据：本机 fp32 范数 77.5→62.7→69.4→58.2→27.2
末轮骤降同样出现；同权重 fp16-cast 前向差 <0.1%（含 t=1 边界
105.9→80.2→80.3→59.8→25.5）；全程 finite，max|h|=19 远离 fp16
上限 65504。逐 token：slot 输入范数 116.5（x_embed+time_mlp 未
归一化）逐轮衰减 84.5→59.7→39.3→21.3，think 38.5→79.2→33.0，
alpha=0.502；mean 范数被 slot 大范数主导。注：本机绝对值大于
Kaggle Phase 0（43→19.4）因 val 扩容后标准化统计变化，形态一致。

## mix+pre 452–676 排查
alpha=sigmoid(alpha_logit)∈(0,1) 恒成立，参数不可能越界；
pre-norm 下 F 只看 LN(h)，||F|| 由 block 权重决定与 ||h|| 无关；
稳态 ||h||≤max||F||。范数冲 452–676 必然意味着 ||F|| 本身在
训练中长大（MLP/attn 权重增长），是权重发散而非 alpha 越界。
本机 diag_mix.py 复现（mix+pre R16 seed0，CPU 300 步）：init
alpha=0.500、||F||≈14.5、||h||≈13.9 收敛；step100 alpha=0.502
（alpha_logit=0.0079，此后基本不动，梯度极小）、slot 输入范数
240.9（x_embed+time_mlp 未归一化长大）、||F|| 冲到 434–565、
||h|| 逐轮收敛到 ~429 不动点；step300 ||F|| 回落 169–432、
||h||→183.5。block 权重范数几乎没变（mlp 26.1/18.5→27.3/20.0），
||F|| 暴涨来自未归一化 embedding/bias/LN 尺度项。结论：452–676
是 mix 迭代收敛到的不动点量级（alpha=0.5 收缩映射，不发散），
量级由 ||F|| 决定，根源是 slot embedding 与 F 输出无归一化；
alpha 未越界（恒 0.502）。

## 补充 runs（Kaggle 交互式，禁后台 commit）
add+pre、gated+pre × R∈{1,2} × 3 seeds = 12 runs，λ=0，
1500 步/run，done.json 断点续跑；随后 backfill_probe.py 补
24 runs 探针；最后 analyze_phase1.py 出 36 runs 报告（含
R1/R2/R4/R16 对照表）。估时：R1/R2 步时 < R4 实测 16.8ms，
12×1500 步约 3–5 分钟 + 补算约 1–2 分钟（估算）。
注意：复制新 zip 时保留 Kaggle working 的 runs/（含 checkpoint），
勿覆盖删除。

## 口径排查账本（2026-12-26，0.311 vs 1.0105）
- 结论：1.0105 是 velocity MSE 量级，0.311 是 anytime action MSE 量级。
  v*=a-eps，a/eps 各 var~1 => std(v*)~sqrt2=1.414，零速度地板
  mean(v*^2)~2.0（此前文档写 ~1.0 是因子错误，已修正 METRIC_DEFS/
  analyze 头部；dynamics collapse 阈值 final_val>2.0 实际等于地板本身，
  注释"地板2倍"错误，阈值未追溯修改，解读 collapse 时注意）。
  anytime_action = MSE(x_t+(1-t)v_pred, a)，误差带 (1-t)^2 因子，
  E[(1-t)^2]=1/3，故 action MSE ~ velocity MSE/3；零速度 action 地板 ~2/3。
  1.0105/3=0.337 ~ 0.311 量级吻合。
- 代码审计：train_phase0.py evaluate() val_loss=slot.loss=TF.mse_loss
  (velocity, v_star) 全程同一口径，phase1 zip 与 fix zip diff 仅探针
  改名+metric_definitions，val 计算零改动；best=min(val_hist val_loss)；
  analyze 读 r["best_val_loss"] 无字段错位；backfill_probe.py 只写
  final_val.probe_r2 + probe_backfilled 后整份 json.dump 回写（不重算
  val，但会更新 result.json mtime，覆盖痕迹在此）。
  故 0.311 不可能由现行代码的 best_val_loss 产生；疑似首报表格把
  anytime_action_mse 末轮（add R16 0.309/gated 0.301/replace 0.764/
  mix final 0.355 与 anytime 末轮逐项吻合）误标为 best/final val，
  或 Kaggle 侧 result 在补充阶段被重跑覆盖（add/replace 动力学范数
  两报不同、gated/mix 相同，提示部分 runs 可能被重训）。
  定案靠 kaggle/audit_checkpoint.py --all 打印 mtime/sha 与重算四数。
- 本机复现：diag checkpoint 重算 velocity 1.3301=记录 final，
  anytime_a 0.3653，std(v*)=1.4102，地板 1.9898；add+pre R2 本机
  300 步 train_last50 1.165 / val 1.176 / anytime_a 0.279。
  train 与 val 同量级 ~1.1-1.2，显著低于地板 2.0，未卡死；
  判读规则：train 卡 ~2.0 地板=优化/归一化问题；train 显著低于
  地板而 val 卡高位=过拟合/泛化。本例 train~val~1.0-1.2，
  属正常学习、泛化间隙小，R 增益 R2 到顶是真信号候选。
- mix 修复记账（暂不重跑大矩阵）：alpha=sigmoid 恒 (0,1) 实测 0.502
  未越界；452-676 是 alpha=0.5 收缩映射不动点量级，由未归一化
  slot embedding/time_mlp 撑大的 ||F|| 决定，非数学发散；
  修复方向=slot 输入归一化（x_embed/time_mlp 输出 LN 或缩放），
  待口径定案后与 Bridge 决策一并裁定。
