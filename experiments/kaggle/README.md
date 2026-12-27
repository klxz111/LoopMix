# Kaggle 冒烟运行说明（未运行，等 evan 确认）

## 前置
- Kaggle 账号 GPU 配额 30h/周（2026-12-26 实测全满），会话上限 12h，
  /kaggle/working 持久 20GB，私有 dataset 200GB。
- 把 `loop-latent/` 整个目录上传为私有 dataset，或在 notebook 里 git clone
  （仓库公开性由 evan 定；默认私有 dataset）。
- 加速器选 GPU T4 x2。

## 运行
notebook 里执行：`python kaggle/smoke_scan.py`
- 拉 PushT meta（全量约 7.7MB，MIT）；本冒烟不下 Qwen3.5-0.8B 权重，
  用随机初始化 loop 块验证测量管线。
- 12 配置（4 更新 × 3 norm）各 50 步，dim=128，rounds=8。
- 结果落 /kaggle/working/scan_summary.json + 每配置 train.jsonl/checkpoint。

## 时长与配额估算（估算，非实测）
- 12 配置 × 50 步小模型：T4 上估算 <10 分钟含环境启动。
- 配额占用估算 <0.2h（30h 周配额的 <1%）。
- 正式矩阵（12 配置 × 轮数扫描 × 真实数据）另行估算，不在此冒烟内。

## 权重下载决策点
Qwen3.5-0.8B 权重约 0.87B 参数，fp16 约 1.7GB 量级（估算，下载前需核实
HF 仓库实际文件大小）。下载与接入 EncoderInterface 等 evan 确认后再做。

## 正式矩阵（2026-12-26 准备好，待主 agent 运行）
- 脚本 `kaggle/formal_matrix.py`：60 cells（12 配置 × 轮数 1/2/4/8/16），
  每 cell 默认 2000 步 PushT 真实数据，断点续跑（done.json 跳过），
  配额保护默认 9.5h 停新 cell。
- 前置：更新私有 dataset loop-latent-smoke 为最新代码包（含 train_real.py、
  pipeline/pusht.py、data/pusht 全量 7.7MB）；notebook 挂 dataset、GPU T4 x2；
  pip install pyarrow（Kaggle 镜像通常自带，缺则装）。
- 运行：`python kaggle/formal_matrix.py --steps 2000 --dim 128`
  结果 /kaggle/working/matrix_summary.json + runs/matrix-*/train.jsonl。
- 时间预期见 ../TIME_ESTIMATE.md：dim128 约 0.7–4h（估算）。
