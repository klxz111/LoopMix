# Phase 3 smoke OOM 修复（2026-12-27）

事实：batch128 unified step0 CUDA OOM，`chunk_gated_delta_rule` 前向，
单卡 14.56GiB 打满 allocated 14.24GiB。原估算 5–7GB 严重低估。
门禁标准不变，架构语义不变（prelude/core/coda、语言序列、
register、grad_clip=1.0、g/1/R 全部不动），只修显存。

## 1. 大头定位（分析 + 本机实测）

- Kaggle 无 flash-linear-attention，走参考实现
  `torch_chunk_gated_delta_rule`，**chunk_size=64 默认**：T≈15
  （lang~9+6）pad 到 64，且 q/k/v/beta/decay 全部转 fp32 计算保存。
- B128/H16 下单个 q/k/v fp32 张量 67MB，pairwise 张量 34MB；
  每 linear 层为 backward 保存约 10–15 个此类张量 ≈ 0.7–1.2GB。
- linear pass 共 39 次（prelude 9 + core 3×8 + coda 6）。
  **冻结不等于不存激活**：prelude/coda 参数无梯度，但 autograd
  为把梯度传到 core/special 仍保存其全部激活。39 × 数百 MB
  = >10GB 保存激活，这是 OOM 大头。
- 静态部分不大：权重 embed 509MB + prelude 498MB + core fp32
  332MB + coda 332MB ≈1.67GB；core 梯度 332MB + Adam 664MB；
  合计 ~2.7GB。optimizer 只含 core+special+gates（核对代码确认），
  冻结参数 requires_grad=False 不存梯度（单测断言）。
- **无全词表 logits**：模块只有 embed 查表，无 lm_head，从不物化
  248k×T×batch。embed 梯度不存在（冻结）。
- 附带浪费已修：训练 forward 不再 return_trace（原每步保留 9 份
  [B,T,1024] fp32 trace 引用）。

## 2. 修复（三件并行，语义等价）

1. **逐层梯度检查点**（prelude/core/coda 全部，use_reentrant=False）：
   只存层输入，backward 时重算。无 dropout，重算精确。
   eval/no_grad 时自动跳过。
2. **linear chunk 64→16**（`--linear-chunk 16`，monkeypatch
   transformers 模块全局，带签名断言防版本漂移）：T≈15 pad 到 16
   而非 64，qkv 张量 67→17MB，pairwise 34→2MB。
   本机实测：参考规则 chunk16 vs 64 输出 **maxdiff=0.0**（fp32
   随机 qkv）；整模型 ckpt+chunk16 vs 无 ckpt+chunk64 输出一致，
   梯度差 ~0.9%（bf16 冻结段放大重结合差异，非语义变化）。
3. **micro-batch + 梯度累积**：`--batch` 改为 micro batch（默认
   64），`--accum` 默认 2，有效 batch 128 不变。loss/accum 求均值，
   clip/scaler/scheduler 按 optimizer step，**lr/warmup 不变**
   （有效 batch 与原 batch128 相同，无需缩放）。steps 语义 =
   optimizer steps，smoke 200 / 矩阵 2000 不变，样本量不变。
   eval 独立 `--eval-batch 128`（no_grad）。

## 3. 显存阶梯探针（smoke 前置，自动选 micro）

`kaggle/phase3_smoke.py` 先跑阶梯：micro 128/64/32（accum 1/2/4）
各 2 optimizer steps `--probe-only`（含 optimizer 状态分配，
写 probe.json 峰值后退出，不跑 eval）。首个峰值 <13.5GB 的
配置被选作门禁三 run 的 micro/accum；探针 OOM 被捕获后自动
降档，全档失败则停并报告，不硬跑门禁。子进程带
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
矩阵脚本从 smoke summary 读所选 micro/accum（断言乘积=128），
run 目录名带 b{micro}a{accum} 防跨配置混批。

修正后估算（估算，阶梯实测校准）：静态 2.7GB + 检查点层输入
~0.3GB + 单层重算瞬态 ~0.3–0.5GB + CUDA context ~0.5GB
≈ **4–5GB @ micro128**，预计阶梯首档即过；若不过，64×2 必过。

## 4. 本机验证（实测）

- chunk16 vs 64 参考规则：maxdiff 0.0；chunk8 差 4.2e-9（证明
  kwarg 真生效，不是被 dispatcher 吞掉）。
- 整模型（batch2/T14/R2）ckpt+chunk16 vs nockpt+chunk64：
  loss 同为 14.893374，gate 梯度差 <0.9%，冻结参数 grad 全 None。
- trainer probe-only 本机跑通（bridge_probe，micro8×accum2，
  1 optimizer step）：loss 2.423，grad_peak 10.58，step0
  rel_updates 7.2%→5.7%，probe.json 落盘。
- py_compile 全部改动文件通过。GPU 峰值本机无卡未测，阶梯探针
  在 Kaggle 实测，门禁判定标准与之前完全一致。

## 5. Kaggle 重跑步骤

1. 更新私有 dataset 为 `loop-latent-phase3-oomfix.zip`，复制代码
   保留 runs/cache/weights（旧 smoke run 目录无 done.json 不会
   被误跳；新 run 名带 b/a 后缀）。
2. `python kaggle/phase3_smoke.py`（阶梯探针自动先行）。
3. 回传：阶梯每档峰值/所选 micro、门禁四项 + 固定汇报块。
4. PASS 后 `python kaggle/phase3_matrix.py`。
