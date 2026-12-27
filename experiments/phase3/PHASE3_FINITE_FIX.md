# Phase 3 smoke finite 修复（2026-12-27）

事实：smoke 闸门 FAIL 唯一 finite=False。unified grad_nf=7 overflow=7
best1.5336；split 8/8 best1.3523；shuffle 9/9 best1.7047。
loss_nf 全 0，floor2.312 std_v1.5138，peak4.9GB micro128 accum1，
ms/step≈2960。大矩阵未开，本修复只为重跑 smoke。

## 1. 根因（证据链）

**GradScaler 默认 init_scale=65536 对这个梯度量级太高，scaled 梯度
在冻结 fp16 prelude/coda 的反向路径里溢出 fp16。**

- grad_nf 与 overflow 逐 run 相等（7/7、8/8、9/9）：每一次非有限
  梯度都对应一次 scaler overflow 跳步+backoff，没有一次是 loss
  前向爆炸（loss_nf=0），best/final 全程有限且改善，参数未被污染
  （scaler.step 在 found_inf 时内部跳过，旧代码顺序
  unscale→clip→scaler.step 靠 unscale 时捕获的 found_inf 跳步）。
- backoff 算术（growth_interval 默认 2000 > 200 步，scale 只降不升，
  每次 overflow 减半）：unified 7 次 → 末次 overflow 发生在
  scale=1024，之后 scale=512 干净跑完；split 8 次 → 末次在 512，
  256 干净；shuffle 9 次 → 末次在 256，128 干净。
  即溢出阈值在 scale 256–1024 区间，默认 65536 高出 64–256 倍。
- 量级对照：preclip grad norm 峰值仅 9.1/9.1/26.1，loss O(1)。
  这不是梯度爆炸量级，是 loss scale 把正常梯度尖峰乘出 fp16
  上限（65504）。T4 无 bf16，fp16 autocast 是既定约束。
- 排除项：特殊 token 尺度已对齐 embed（范数≈0.63，非 32）；
  clip 顺序本身不是溢出来源（unscale 后 clip 顺序正确），但旧
  代码 clip_grad_norm_ 直接吃 inf 梯度会写 NaN（clip 系数 1/inf=0，
  inf×0=NaN，本机 torch2.16 实测），靠 scaler found_inf 兜底才没
  污染参数——脆弱且销毁证据，一并修。
  lr/warmup 不动：loss 有限、best 改善，无证据指向 lr；改 lr 会
  污染 unified vs split 对照与 smoke 可比性。
  clip 触发 191–193/200 步是独立问题（隐式 lr 缩放），记录在案，
  不在本修复范围。
  linear_attn 参考实现内部 fp32 计算；溢出具体层位无 Kaggle
  插桩数据不能定位，本修复加了分组 grad norm 记录（core/
  special/gate 分组非有限计数）供重跑时定位。

## 2. 改动（架构语义不变）

unified vs split、1/R、register×4、真实语言序列、prelude0-11 冻结/
core12-15 全解冻/coda16-23 冻结、batch128、grad_clip=1.0、lr、
warmup 全部不动。只改 `train_phase3.py` + `kaggle/phase3_smoke.py`：

1. **init_scale 65536→64**（`--scaler-init-scale` 默认 64）：
   低于所有实测干净 scale（128/256/512），距末次 overflow scale
   （256）还有 4 倍余量。underflow 侧：grad_h 元素量级
   1e-3..1e-1，×64 后 0.064..6.4，fp16 最小正规数 6e-5，
   余量 >1000 倍；core 梯度 fp32 累积，只有冻结段中间梯度过
   fp16。选 64 而非 128/256：shuffle 在 256 溢出过，128 只是
   「跑完剩余步数没再溢出」，尖峰分布最大值未知，留余量。
2. **growth_interval=100000**（`--scaler-growth-interval`）：
   run 内 scale 只 backoff 不增长。避免 scale 涨回去再溢出跳步，
   两臂跳步数差异是 unified/split 对照的混杂变量，能少则少。
3. **optimizer_step 有限守卫**（新函数，单测覆盖）：
   unscale → get_total_norm 只测不改（分组 core/special/gate）→
   gn 有限才 clip → scaler.step（enabled 时内部跳过 inf 步；
   disabled/CPU 时显式跳过，旧行为会把 inf 梯度写进参数）→
   scaler.update → **scheduler 只在真步进时推进**（旧代码跳步也
   推进 lr 计划，7–9/200 步 lr 白走）。
4. **计数拆分**：skipped_steps、grad_nf_managed（scaler 跳步、
   参数未动）、grad_nf_unmanaged（非有限梯度到达 optimizer）、
   grad_nonfinite_by_group、scaler_init_scale/scale_final、
   params_finite + param_nonfinite_count（结束时全可训参数检查）。
   train.jsonl 每步记 grad_norm_groups/scaler_scale/skipped。

## 3. 预登记判定（重跑前定死，旧 run 不追溯通过）

finite 定义（`kaggle/phase3_smoke.py:finite_check`）：
`loss_nf==0 AND grad_nf_unmanaged==0 AND params_finite
AND skipped_steps<=2/200`。

- 理由：scaler-managed 跳步是 AMP 设计内的正常机制，参数未动、
  loss 有限，不等于训练污染；但跳步太多说明尖峰 regime 本身
  有问题且有效步数打折，所以设 1% 上限，超限即使 managed
  也 FAIL。
- 旧三 run 按新定义仍 FAIL（skipped 7/8/9 > 2），单测断言。
  这不是改口径放行旧结果，是修完重跑的新口径。
- 其余三项门禁不变：rel_update 均值 ∈[1%,30%]、语言真被用
  （>0.02）、best<floor。
- 预期：init_scale=64 下 skipped=0。若仍 >2，下一步查
  grad_nonfinite_by_group 定位组别，再议冻结段 dtype/lr，
  不直接开矩阵。

## 4. 本机验证（实测，无 GPU 项明说）

- `tests/test_phase3_finite.py` 5 项全过：有限步 clip+步进+
  sched 推进；inf 梯度跳步/参数未动/不写 NaN/sched 不推进；
  nan 梯度跳步；finite_check 判定表（0–2 managed 过、旧 7/8/9
  不过、loss/unmanaged/params 硬失败、缺字段 fail-closed）；
  scaler 默认值接线断言。
  测试中抓到真 bug：get_total_norm 传参数对象会静默 norm 权重
  而非梯度，已修为传 grad 张量并注释。
- `tests/test_phase3.py`（默认项）全过：token 范数 0.627/0.619/
  0.627、语言文本恢复。
- toy trainer 步：bridge_probe cache、split、R2、batch8、2 步
  probe-only 跑通，loss 2.572→2.548，grad_peak 14.45，
  loss_nf/grad_nf/skipped 全 0，probe.json 新字段齐。
  （首跑抓到变量名 st 遮蔽 state 数组，已改名 ostep。）
- py_compile：train_phase3/smoke/matrix/phase3_core/新单测全过。
- **未测**：fp16 overflow 本身（本机无 CUDA，scaler disabled
  路径测的是守卫逻辑）；init_scale=64 在 T4 上是否真零跳步，
  只能 Kaggle 重跑验证。peak/ms/step 预计不变（改动不在热路径，
  分组 norm 每步多读一遍梯度，83M fp32≈332MB，相对 2960ms
  可忽略，估算）。

## 5. Kaggle 重跑步骤（主 agent，交互式禁后台 commit）

1. 更新私有 dataset `loop-latent-smoke` 为
   `loop-latent-phase3-finitefix.zip`（新版本，私有）。
2. notebook `notebooka1bef3bc3f` 交互 session GPU T4x2：
   恢复 Bridge cache（含 parts/ 或 bridge_languages.json；
   来源 notebook Version2 输出
   `/kaggle/input/notebooks/hangyulv/notebooka1bef3bc3f/loop-latent/data/cache/bridge`）
   与 weights（HF 下载 Qwen/Qwen3.5-0.8B 到
   `weights/Qwen3.5-0.8B` 或恢复已有），复制新代码保留
   runs/cache/weights。注意旧 smoke run 名无 -ff 后缀，新 run
   名 `phase3smoke-*-b128a1-ff`，不会被旧 done.json 误跳；
   显存阶梯 probe.json 若在会跳过阶梯直接选 micro128（峰值
   已实测 4.9GB，可接受）。
3. `python kaggle/phase3_smoke.py`
4. 回传固定块：std_v/floor、best/final velocity MSE、
   grad_peak、loss_nf/grad_nf/managed/unmanaged/skipped、
   params_finite、scaler 起止 scale、group_nf、rel_updates、
   g_context/g_action 曲线、SMOKE_CHECKS 四项。
5. PASS 后才 `python kaggle/phase3_matrix.py`（矩阵自动吃新
   scaler 默认值；2000 步 skipped 上限按比例 20 步内为正常，
   矩阵报告需带 skipped 数）。

## 6. 时间估计

纯训练 3 runs×200 步×2960ms ≈ 29.6 分钟。含 eval（每 run
val-every50 共 5 次 + final/shuffle eval）、模型/cache 加载的
实际 wall 参考上次 3446s ≈ 57 分钟，预计重跑同量级
55–60 分钟（估算）。GPU quota 上次查剩 15h19m，足够。
