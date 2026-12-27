# Phase 3 修正版：prelude → looped core → coda（2026-12-27）

状态：**smoke 首跑 batch128 step0 CUDA OOM（14.24/14.56GiB），已修复：逐层梯度检查点 + linear chunk16 + micro/accum + 显存阶梯探针，见 PHASE3_OOM_FIX.md。门禁标准不变，待重跑 smoke。**
废除原 layers 20–23 + LoRA r=8 方案（PREP.md 作废）。

## 1. 架构（evan 修正指令逐项落实）

- **prelude → looped core → coda**：core 取中间层 **layers 12–15**
  （3×linear_attention + 1×full_attention，与任一对齐 4 层组同型；
  10–13 会把 full_attention 放第二位，12–15 保其在组尾）。
  prelude = layers 0–11，coda = layers 16–23 + final RMSNorm。
  所有 token 先过 prelude，严禁原始特征跳进尾层。
- **全解冻 core**：83.0M 全参数训练，去 LoRA。prelude/coda/
  embed_tokens 冻结（coda 低 lr 可选 `--lr-coda`，默认 0 冻结）。
  视觉塔冻结（Phase 2 cache latent）。
- **语言真实 token 序列**：`[lang tokens..., vis+state, register×4,
  action]`，embed_tokens 254.3M 冻结，禁 mean-pool。因果掩码下
  vis/register/action 都能看完整指令，register 看不到 action 噪声。
- **register ×4**（改名，不叫 thinking，无辅助监督）：小尺度初始化
  std=0.02 + LayerNorm×可学习 scale，scale 初值 = embed 行范数/√dim
  ≈0.627/32≈0.0196，token 范数 ≈0.63 与语言 token 同量级（实测
  vis 0.627 / register 0.619 / action 0.627）。vis/action token 同法
  对齐，不再 std=1.0（范数 32）裸砸。action 读出前加 readout_norm
  （final_norm 输出范数实测 ~128，裸读出会爆）。
- **零 padding**：linear-attention 参考实现即使给 mask，pad 位置仍
  经 conv/dt bias 污染 recurrent state（实测 pad 不变性 maxdiff
  0.375）。改按指令 token 长度分组 batch，同批等长、无 pad，
  问题构造性消除。代价：每长度组尾部 <batch 的窗口丢弃
  （batch128 估算丢弃 ≤2.4% 窗口，val 同理，轻微子集偏差已记录）。
  shuffle-lang 对照用同长度异集指令替换，保零 padding。
- 更新 `h += (g_role/R)·F(h)`，F(h)=Core(h)−h（delta 形），R=8。
  两臂唯一变量：unified 单 g vs split g_context（lang/vis/register）
  / g_action，同 init g=0.5。g_think 仅作旧名 alias 输出。

## 2. 动力学实测（本机 CPU，bf16 冻结 + fp32 core）

- embed rms 0.0197，行范数均值 0.627。core 入口 h 范数 ~2.5，
  Core delta 范数 ~2.65（完整 core pass 相对量 ~106%）。
- **step0 相对更新率 ‖(g/R)F‖/‖h‖：g=0.5 时 9.5%→7.0% 逐轮**
  （随机 token）；真实 probe cache 2 步实测 7.2%→5.7%。
  几个百分点量级 ✓，不是旧方案 0.44% 恒等映射。**不调初始 g、
  不加 F 缩放**。注：若 g 学到 Phase 2 的 ~0.12，相对更新率降到
  ~1.7%，仍有效量级。
- 两臂等门控时输出逐位相同（maxdiff 0，实测）；core 梯度有限，
  prelude/embed/coda 无梯度（冻结断言实测）。
- 本机 trainer 2 步（probe cache batch4）：train 2.45→2.38，
  val 2.54→2.19，eval_shuffle 2.23 > final 2.18（小样本只验管线）。
  grad_norm preclip 27–46，**远超 clip=1.0**：smoke 必看 clip 触发
  率，若全程 clip 等于隐式 lr 缩放，需在报告里明说。
- 本机 batch16 CPU OOM（6GB 上限），与 T4 无关；本机只验逻辑。

## 3. 训练配置（吃 T4 16GB）

- 有效 batch **128**（micro×accum，smoke 阶梯探针自动选 micro
  128/64/32），steps 2000 optimizer steps（512k 样本 ≈4.9 epoch）。
- lr：core 2e-4，slot/scale/gate 1e-3，AdamW wd=0，warmup 100 步
  线性 + cosine 衰减到 0.1×。smoke 200 步 warmup 20。
- **grad_clip=1.0 强制**（代码 assert >0），记录 preclip grad 峰值
  与 clip 步数。fp16 autocast + fp32 master（core），冻结部分 fp16。
- 显存：原估 5–7GB 被实测 OOM 证伪（参考 linear-attn chunk64
  pad+fp32 保存激活 >10GB）。修复后估 4–5GB @micro128，阶梯探针
  实测校准，见 PHASE3_OOM_FIX.md。
- 步时未实测（估算）：52 layer pass、linear-attn 参考实现拖慢，
  估 0.2–1.0s/step。smoke 3 runs×200 步估 2–10 分钟；
  矩阵 6 runs×2000 步估 0.7–3.3 小时。smoke 实测后重估。

## 4. 语言文本恢复路径（核实）

- Phase 2 merged cache 只有 mean-pool + manifest 10 条样本；
  **parts/*.npz 每 shard 存完整 `languages` 文本**（本机 probe
  parts 实测 35 集全文在）。Kaggle cache 若含 parts/：
  `pipeline/extract_languages.py` 秒级拼出 bridge_languages.json
  （sorted part 序、cap 到 manifest 集数，与 preencode merge 同序）。
- parts 若丢：`--restream` 重下载同 218 strided shards 只解析文本
  不编码，下载量 ~25.8GB 流式，估 ≤23 分钟（Phase 2 全预编码
  1383s 含编码，文本-only 更快，带宽依赖，估算）。
- preencode_bridge.py 已补丁：今后 merge 时直接写
  bridge_languages.json。
- 指令 token 长度：probe 集 mean 8.8 / max 17；上限 32 截断并计数。

## 5. Smoke 门禁（先过再矩阵）

`kaggle/phase3_smoke.py`：先显存阶梯探针选 micro，再 unified /
split / unified+shuffle-lang 各 200 optimizer 步有效 batch128
seed0，done.json 续跑。预注册门禁：
finite 全过；step0 相对更新率均值 ∈[1%,30%]；语言真被用
（eval_shuffle−final >0.02 或 shuffle 训练 final 差 >0.02）；
best < 地板。每 run 固定汇报：std_v/地板、best/final velocity MSE、
grad 峰/非有限、逐轮 rel_updates、g_context/g_action 曲线。
矩阵脚本拒绝在 smoke 未 PASS 时运行。

## 6. 扩量 Bridge 预估（估算，按实测外推）

实测锚：218 shards / 8192 有语言集 / 预编码 1383s（6.34s/shard，
含下载+视觉编码），37.6 集/shard，120037 窗口，cache ~268MB。
- **20k 有语言集**：~532 shards，预编码估 ~56 分钟，窗口 ~293k，
  cache ~654MB。working 20GB 无压力。
- **60k 有语言集不存在**：train 全集 53191 集、70% 有语言，
  上限约 37k 有语言集（1024 shards 全下，预编码估 ~108 分钟，
  窗口 ~545k，cache ~1.2GB）。60k 若指总集数含无语言，需改管线
  （无语言集如何进语言条件模型是新变量），不在本期。
- 训练侧：20k 集 epoch 窗口 2.44×，同 steps 下 epoch 数降到
  ~2.0；保持 epoch 需 steps 同比放大，步时不变。

## 7. 文件

- `model/phase3_core.py` PreludeLoopCoda（prelude/core/coda/gates）
- `train_phase3.py` 单 cell runner（长度分组 batch、register、
  grad_clip、shuffle-lang、固定汇报项）
- `pipeline/extract_languages.py` 文本恢复（parts / restream）
- `kaggle/phase3_smoke.py` 门禁；`kaggle/phase3_matrix.py` 矩阵
- `tests/test_phase3.py`（--qwen 含中间层实测）
- 包 `loop-latent-phase3.zip`（代码，无权重/cache/runs）

## 8. Kaggle 步骤（主 agent，交互式禁后台 commit）

1. 恢复 cache（Version 2 输出，须含 parts/ 或先 extract_languages；
   parts 丢则 --restream 或重预编码）。权重 weights/Qwen3.5-0.8B。
2. 更新私有 dataset 为 phase3 zip，复制代码保留 runs/cache/weights。
3. `python kaggle/phase3_smoke.py`（阶梯探针自动先行），回传
   阶梯峰值/所选 micro + 门禁四项 + 固定汇报块。
4. PASS 后 `python kaggle/phase3_matrix.py`（6 runs）。
