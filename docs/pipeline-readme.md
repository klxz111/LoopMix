# Loop 残差 Latent — Data Pipeline（第一步）

底座 Qwen3.5-0.8B；T4 16GB fp16；action 进 latent 做 flow matching；
残差更新 4 种 × norm 3 种 = 12 配置。整体方案见
`~/workspace/notes/loop-residual-latent-plan-2026-12-26.md`。
本目录只做 data pipeline，不跑正式训练。

## 管线设计

```
原始数据（各源官方渠道）
  -> episode 清单（Episode: id/source/domain/length/has_action）
  -> episode 级划分 train/val/test（哈希确定性，防泄漏断言）
  -> 窗口构造（obs+act 必须落在单 episode 内，跨集直接抛错）
  -> 图像预编码 latent 缓存（float16 [T,D] .npy 分片 + JSON 索引，mmap 读）
  -> 4:6 混合采样（每 10 个样本恰 4 机器人 + 6 人类，batch 级精确）
  -> 训练（人类样本只算动力学/表征损失；机器人样本加 action flow 损失）
归一化统计：只在 train split 计算，随 checkpoint meta JSON 存取，eval 不重算。
```

代码（纯 python+numpy，无 torch 依赖，VM/Kaggle 通用）：

- `pipeline/split.py` — Episode、episode 级划分、窗口构造与跨集拦截
- `pipeline/mixer.py` — RatioMixer，4:6 精确配比（batch 须为 10 的倍数）
- `pipeline/cache.py` — LatentCache + EncoderInterface + PlaceholderEncoder（占位）
- `pipeline/stats.py` — NormStats + checkpoint meta 存取
- `tests/smoke_test.py` — 合成数据冒烟，13 项检查全过（见下）

## 数据来源核实（2026-12-26 查官方/一手页面；二手汇总已标注）

| 数据集 | 规模（官方口径） | 许可 | 下载方式 | 存储占用 | 状态 |
|---|---|---|---|---|---|
| BridgeData V2 | 60,096 轨迹（50,365 遥操作 + 9,731 脚本），24 环境，5Hz，均长 38 步 | 数据 CC BY 4.0；代码 MIT | RAIL 服务器 zip；或 OXE 的 RLDS/TFDS 256×256 版 | 原始 demos zip 411GB + scripted 30GB | 公开直下 |
| DROID | 76k 成功轨迹（另约 16k 失败），约 350 小时，564 场景 | CC BY 4.0（论文/HF 官方镜像口径；项目站未明写许可串） | `gs://gresearch/robotics/droid` gsutil；TFDS RLDS；HF LeRobot 转换版 | RLDS 1.7TB；raw 8.7TB；droid_100 调试子集约 2GB | 公开直下 |
| Ego4D | 3,670 小时第一人称视频，931 佩戴者 | 专有许可协议（Lab22 签署，非公开许可；草案允许商用模型开发、禁止转分发，执行文本未核实） | 签许可→约 48h 后邮件发 AWS 凭据（14 天有效）→`pip install ego4d` CLI 下载 | 全量主集约 7.1TB；全部 30+TB；有 540p 小版 | **需 evan 本人签许可**，子 agent 未注册 |
| Something-Something V2 | 220,847 视频，174 模板动作 | Qualcomm Data License Agreement – Research Use：仅非营利研究，禁商用、禁再分发 | Qualcomm 开发者站下载（19 个分片 + labels） | 官方页未给总大小（**未核实**；社区称约 19GB 量级，不采信为官方数字） | 公开下载即接受条款 |
| EPIC-KITCHENS-100 | 100 小时，700 视频，89,977 动作段，45 环境 | CC BY-NC 4.0（非商用）；视频另有 Non-Commercial Government Licence 说法 | Data.Bris 服务器 / Academic Torrents；官方下载脚本可按参与者/模态子集下 | 原始 1.1TB zipped + 扩展 740GB zipped；社区 clips 版约 24GB | 公开直下 |
| PushT (lerobot/pusht) | 206 episodes，25,650 frames，10fps，96×96（meta/info.json 实测） | MIT（HF cardData 实测） | HF `lerobot/pusht` | 全量约 7.7MB（HF API 实测） | 已下载 meta 验证 |

重要修正（相对方案讨论量级）：

1. **存储是真约束**：Bridge 原始 441GB、DROID RLDS 1.7TB、Ego4D 7.1TB 起。
   VM/Kaggle 都装不下全量。必须走"流式抽子集 → 立即编码 latent → 丢原视频"，
   或只下 RLDS/子集。latent 缓存才是落盘主体（估算：每帧 D=256 float16 = 512B；
   8 万机器人轨迹×~50 帧 + 30 万人类片段×~30 帧 ≈ 6.5GB，可控）。
2. **Ego4D 要签许可**，且凭据 14 天过期。人类 60% 里 Ego4D 占比需 evan 签完才成立；
   签之前人类侧实际只有 SSv2 + EPIC（两者均非商用/仅研究，论文用途可，商用不可）。
3. SSv2 官方总大小未核实，下载前先查 Qualcomm 页面分片大小再定子集策略。

## 4:6 配比实现

`RatioMixer` 配额采样：每块 10 个样本恰 4 robot + 6 human，块内种子打乱；
batch_size 为 10 的倍数时每 batch 精确 4:6。12 个架构配置共用同一种子数据序，
保证对照公平。人类样本 `has_action=False`，训练侧据此只算动力学损失。

## Latent 缓存格式

- 每 episode 一个 `.npy`：float16 `[T, D]`（D 由编码器定，占位 256；Qwen3.5 视觉塔接入后以其输出维为准）。
- `index.json`：episode_id → {path, length, dim, source, domain}。
- 读取 mmap + 窗口断言（读越界直接报错，与窗口跨集拦截同级）。
- `EncoderInterface.encode_frames(uint8[T,H,W,3]) -> float16[T,D]`；
  `PlaceholderEncoder` 是确定性投影占位，**不是真编码器**，仅供管线冒烟。

## PushT 冒烟入口

- 来源 HF `lerobot/pusht`（MIT），全量约 7.7MB：data parquet 0.67MB +
  视频 mp4 6.9MB + meta。已下载 `meta/info.json`、`meta/stats.json`、
  `meta/episodes/...parquet` 到 `data/pusht/` 并核实：206 集 / 25,650 帧 /
  10fps / 96×96 / action 2 维 / state 2 维 / next.reward 等字段齐全。
- 未下载视频与 data parquet 本体（冒烟管线暂不需要；需要时一条 curl 即得，
  路径见 info.json 的 data_path/video_path 模板）。本机无 pyarrow，
  parquet 解析留到训练环境（Kaggle 自带）或 pip 装 pyarrow 后做。

## 冒烟测试（实际运行输出）

`python3 tests/smoke_test.py` → 13/13 PASS：
划分 184/8/8 且确定性；合法窗口 8 个；跨集窗口 [35,47) 被拦截；
负起点被拦截；1000 样本恰 400/600；每 batch 20 恰 8/12；
占位 latent [40,256] float16；缓存窗口往返精确；缓存越界读被拦截；
checkpoint meta 往返；归一化可逆；val 上算统计被拒绝。

## 下一步（训练管线需要）

1. evan 签 Ego4D 许可（或决定人类侧改配比）；确认 SSv2/EPIC 非商用条款可接受。
2. 定子集抽取策略与落盘预算（建议：Bridge RLDS 流式抽、DROID 先 droid_100
   验证再扩到 2 万、人类侧先 SSv2 全量编码）。
3. Qwen3.5-0.8B 视觉塔接入 EncoderInterface，定 latent 维 D 与帧采样率。
4. 训练脚本：loop 块（4 更新 × 3 norm 可切换）、action 槽位 flow matching、
   测量协议五项（范数/余弦/探针/anytime）——本步未做。
5. Kaggle 环境验证：pyarrow、fp16、batch=10 倍数、checkpoint meta 读写。
