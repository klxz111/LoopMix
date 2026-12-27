# Phase 2 准备：BridgeData V2 子集 + 冻结 Qwen 预编码（2026-12-26）

PushT 已饱和停。Phase 1 定案：val=velocity MSE，地板 2.0691，
add/gated R 增益小，mix 不稳（修复记账暂不重跑），replace 信息洗掉。
Phase 2 目的：在更难的真实机器人数据上拉开 R2/R4/R16 差距。

## 1. 数据源（实测，非引用）

OXE RLDS 公开 GCS（无鉴权 HTTPS）：
`gs://gresearch/robotics/bridge_data_v2/0.0.1/`
- GCS API 实测：train 53,191 集 / 1024 shards / 117.1GB；
  val 6,872 集 / 128 shards / 15.4GB；每 shard ~52 集 ~114MB。
- 本机下载 shard0（103MB，44.6s，~2.4MB/s 本机带宽）纯 Python
  TFRecord+Example 解析实测：50 集，35 集有语言（70%），
  步长均值 38.1（18–57），image_0 JPEG 256×256 真实帧，
  image_1..3 多为 ~1KB dummy（只用 image_0），state/action 均 7 维
  （delta EE xyz+rpy+gripper），language_embedding 512 维单位范数、
  无语言时为零。action std 示例：xyz ~0.01–0.016，rpy
  0.029/0.031/0.127，gripper 0.486（标准化必须 per-dim）。
- 许可证：数据 CC BY 4.0（2026-12-26 记录；对外引用署名
  Walke et al. 2023）。HF 镜像存在（IPEC-COMMUNITY/
  bridge_orig_lerobot 53,192 集 LeRobot 格式等），但逐集
  parquet+mp4 小文件多，仅作 GCS 不通时的回退。
- 解析零 TensorFlow 依赖（pipeline/bridge_rlds.py 手写 protobuf
  wire 解析，tests/test_phase2.py 在 shard0 上验证）。

子集方案：目标 **8,192 个有语言集**。跨 1024 shards 等距抽
226 shards（防 shard 顺序按场景/任务聚类），逐 shard
下载→解析→只留 has_language→编码→删 shard。
下载总量 ~25.8GB 流式（峰值磁盘 1 shard ~114MB）。
70% 有语言率来自 shard0 单样本，流式中实时打印累计，
达标即停（代码已实现）。

Kaggle 可行性：working 20GB 足够（权重 1.7GB + cache ~0.3GB +
单 shard 0.1GB + parts ~0.3GB）；权重走私有 dataset（200GB 上限）。
前提：交互式 session 开 internet（GCS 下载）。带宽未实测，
本机 2.4MB/s 若照搬需 ~3h——**先跑 2-shard smoke 测 Kaggle
带宽再决定全量**（kaggle/phase2_preencode.py --smoke）。

## 2. 预编码管线（本机端到端验证）

- 视觉：冻结 Qwen3.5-0.8B 视觉塔（选择性加载 153 tensors），
  image_0 resize 128×128（16 merged tokens mean-pool → 1024）。
  本机 CPU 实测 2.95 fps（batch16）；shard0 全流程
  35 集/497 窗口帧 125s（含加载）。
- 窗口：obs 在 t，action chunk t..t+7（8×7=56 维，5Hz 下 1.6s），
  stride 2，只编码窗口起点帧。8,192 集估 ~131k 帧（估算，
  按均长 38），latent cache fp16 ~268MB。
- 语言方案对比：
  a) **冻结 Qwen 文本塔 mean-pool（推荐，已实现）**：选择性加载
     language_model 320 tensors（embed 254M+layers 498M），
     指令→1024，与视觉同空间；每集只编码一次，成本可忽略。
     本机验证：cos(close oven, close the oven door)=0.934 >
     cos(close oven, put banana...)=0.743。注意原始范数 ~104，
     训练侧 per-dim 标准化已处理。显存：fp16 ~1.5GB，视觉编码
     完释放后再加载文本塔，永不同时持有。
  b) 数据自带 512 维 language_embedding：零成本但异空间，
     已存入 cache 作消融/回退（bridge_lang512_fp16.npy）。
  c) embed_tokens-only mean-pool：语义弱；学 token embedding：
     248k 词表无预训练信号。均不推荐。
- action chunk vs 单步：选 chunk 8。单步 7 维在 5Hz 下信号太
  碎、与 PushT 同构拉不开差距；chunk 56 维让 velocity 目标更难，
  slot 仍单 token，metric 口径不变。标准化 per-dim train-only
  （gripper 与 xyz 尺度差 30 倍，不标准化必被 gripper 主导）。
- split：episode 级 seed 0，val 12%（~983 集），manifest 落盘；
  窗口不跨集（构造保证+测试）。
- 断点续跑：per-shard parts/*.npz，重启跳过已编码 shard。

本机验证结果：preencode shard0 → 35 集/497 窗口，latent_std
0.131，lang_std 3.25；train_phase2.py 在该 cache 训 30 步
val 2.90→1.78，地板实测 1.934，探针非空，hash 落盘。全部实测。

## 3. Phase 2 矩阵

add+pre、gated+pre × R∈{2,4,16} × 3 seeds = **18 runs**，
λ=0 锁定（代码 assert），4000 步/run，batch 64
（train 窗口估 ~103k，约 2.5 epoch）。
mix 排除：Phase 1 不稳+slot 归一化修复未做；replace 排除：
探针证实信息洗掉。两者等修复/新假设再入。
metric 写死：best/final=velocity MSE（地板 ~2.0，实测值落盘），
anytime=单步外推；analyze 预注册判定 |diff|>pooled std 且 >0.02。
每 run 落 config_hash+code_hash+git_hash（本机无 git 仓库为
null，code_hash 兜底）；analyze 遇混合 code_hash 拒绝判定。
done.json 断点续跑（矩阵层+run 层）。

时长估算（标注估算，首 run 实测校准）：PushT R4/batch32 实测
16.8ms；Phase 2 token 2→3、batch 64、action 56 维，
估 R2 ~30ms / R4 ~45ms / R16 ~130ms 每步，
18 runs 纯训练约 45–90 分钟。预编码：下载带宽未知（smoke 测），
视觉编码 T4 估 50–200 fps → 131k 帧约 11–44 分钟（估算）。
闸门：smoke 测带宽+编码 fps，R16 首 run 步时 >150ms 则降
steps 到 3000 再续（done.json 保证不重跑已完成）。

## 4. Kaggle 执行顺序（主 agent，交互式，禁后台 commit）

1. 上传 zip 更新私有 dataset；权重 Qwen3.5-0.8B 另传私有
   dataset（1.7GB）或确认 working 已有。transformers 需含
   Qwen3_5 类（本机 5.27.1 验证），Kaggle 版旧则 pip -U。
2. `python kaggle/phase2_preencode.py --smoke`（2 shards）
   测带宽/编码 fps/显存，报告后再全量。
3. `python kaggle/phase2_preencode.py` 全量预编码（可断续）。
4. `python kaggle/phase2_matrix.py` 18 runs。
5. `python analyze_phase2.py` 出报告；回传 best/final
   mean±std、R 差距判定、动力学、探针、hash 一致性。

## 5. 风险清单

- Kaggle 带宽/网络：GCS 不通或慢 → 回退 HF LeRobot 镜像
  （逐集文件，改下载器）或本机预编码后传 cache（268MB，
  本机编码 131k 帧 CPU 约 12h 不现实，仅小子集）。
  smoke 先行就是为此。
- transformers 版本：Qwen3_5 类缺失 → pip install -U
  transformers（交互式 session 内），或固定版本写入 dataset。
- 语言塔显存：与视觉塔顺序加载已规避；T4 16GB 下 fp16
  文本塔 ~1.5GB + 训练 ~0.3GB，无压力（估算）。
- cache 体积：268MB 量级，working 无压力；parts 压缩后同量级。
- 有语言率漂移：shard0 的 70% 可能不代表全集；达标即停+
  实时累计打印，226 shards 不够则自动需追加（改 target 重跑，
  parts 复用）。
- 语言捷径：模型可能忽略语言只看图（DemoShift 式）；探针
  state/action + 后续语言消融（lang512/置零）可查，本期先
  拉 R 差距，不混变量。
- 单帧 obs 无历史：与 Phase 1 同构保可比；若 R 差距仍拉不开，
  下一变量是 obs 历史帧而非继续加 R。

## 6. 账本补记（2026-12-26 晚，矩阵跑完后）

### Bridge 地板口径（防混淆）
- metric = velocity MSE，v* = a - eps，a 为 56 维 chunk per-dim
  train 标准化。train 上 var(a)=1/维（构造），地板
  E mean(v*^2) = mean(a^2) + 1 = 2.0，std(v*) = sqrt(2) = 1.414。
- val 上地板 = mean_val(a^2) + 1。val 动作方差小于 train 时 < 2。
  Kaggle 矩阵实测 floor = 1.895（末 run）=> mean_val(a^2) ~= 0.895，
  std(v*) ~= sqrt(0.895 + var 修正) ~= 1.37。注意代码里 floor/std
  只取 val 前 512 窗口（eps seed 999），非全 val，采样噪声 ~±0.01。
- 本机 bridge_probe（35 集）实测：train floor 2.000/std 1.414；
  val（41 窗口）mean(a^2)=0.871，floor 1.871，std(v*) 1.366；
  与 Kaggle 1.895 同方向（val 方差偏小），量级一致。
- 结论：add/gated R2 best 1.122 比地板 1.895 低 41%，确实大幅
  低于零速度地板，模型学到了东西；R4/R16 collapse 是稳定性问题，
  不是 metric 口径问题。

### 矩阵结果（Kaggle 实测，8192 集/120037 窗口）
add R2 1.122 flow / R4 1.313 collapse / R16 final 166；
gated R2 1.123 / R4 1.165 / R16 final 4.73。R 增大不拉增益反崩。

### 步长消融（evan 指令，只改步长一变量）
none h+=F(h) vs euler h+=(1/R)F(h)（gated: h+=g*(1/R)F(h)），
add/gated x R{4,16} x seed0 两臂同代码重跑 8 runs，4000 步
batch 64，lambda=0，不叠 slot norm/grad clip。记 grad_norm 峰值
（unscale 后真单位；矩阵期日志为 scaler 缩放值，不可直接比）、
inf/NaN 步数、fp16 overflow 步数（GradScaler scale 减半计数）、
trace max|h| 峰值。脚本 kaggle/phase2_step_ablation.py，
复用 working cache 不重预编码，done.json 续跑。
预注册判定：euler add R16 final 有限且 < 地板且 dynamics=flow
且 best <= 1.20 => 步长是主因，再考虑叠 slot norm/grad clip
并补 3 seeds；还塌 => 查 slot norm/lr；中间态报 partial rescue。
