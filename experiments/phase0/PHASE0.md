# Phase 0 — 硬伤修复 + 单 cell 计时（2026-12-26）

红线：v1 60 cells 排名与 attractor 10/12 结论作废，不引用。Phase 0
全绿前禁止多配置扫描。Kaggle 只走交互式 T4，禁用后台 commit。
保留 done.json 断点续跑。

## 角色拆分（防混称）
- thinking 位：LoopBlock 4 更新（add/replace/gated/mix-α）× 3 norm
  （pre/post/reset），实验变量。
- action 槽位：标准 Rectified Flow。x_t=(1-t)ε+t·a，v*=a-ε，
  a 为标准化 action（train 切分统计），target 全 detach、绝不经
  可学习投影；t 经 sinusoidal+MLP 注入槽位 token。
- loop 轮数 = 速度网络的计算迭代，**不是** RF 积分步；replace
  更新不是 ODE 积分器。RF 积分只在采样时 Euler over t（eval-only）。

## 文件
- `model/rectified_flow.py` — RF 槽位（x_embed/time_mlp/velocity
  readout 全在预测侧；清零任一可学习映射 loss 回到 E||v*||²/d=O(1)）
- `model/qwen_encoder.py` — 只选择性加载视觉塔 153 张量/101M 参数，
  冻结；96×96 原生尺寸（processor 默认会放大到 256，已钉死）
- `pipeline/preencode_pusht.py` — 窗口起点帧（horizon16/stride4，
  5674 帧）预编码 fp16 .npy + index + meta，mmap 读取
- `train_phase0.py` — 单 cell 训练（Phase 1 每 run 复用此入口）；
  dyn-weight 默认 0；episode 切分 train/val；指标：train/val loss、
  各轮残差范数、梯度范数（d loss/d h_r）、相邻轮 cosine/范数比、
  anytime 速度/action MSE、线性探针 ridge fit/eval 分半 R2
  （position/action × 各轮）；CUDA fp16 autocast+GradScaler；
  done.json/result.json/train.jsonl/checkpoint.pt 落盘
- `tests/test_phase0.py` — 防塌缩单测
- `kaggle/phase0_smoke.py` — Kaggle 交互式单 cell（mix+pre R=4
  300 步），GPU 利用率采样 + done.json 跳过已完成

## 已知限制（Phase 0 范围内接受）
- action 为单步 2D（horizon 末帧），非 action chunk。
- obs 单帧 mean-pool 9 个 merged token 为 1 个 thinking token，
  状态向量加性注入同一 token。
- PushT 只做冒烟/证伪，不作性能结论。
