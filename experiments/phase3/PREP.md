# Phase 3 预备：Qwen 本体进 loop + 角色分离门控对照（2026-12-27）

状态：**预备完成，未开跑大矩阵，等 evan 指令。** 本机验证全部标注实测/估算。

## 1. 架构设计

### Token 布局（T=7，dim=1024）
`[vis+state_proj, lang, think_1..think_4, action_slot]`
- vis：Bridge cache 冻结视觉 latent，per-dim 标准化（同 Phase 2）+ state_proj(7→1024)。
- lang：冻结文本塔 mean-pool 单 token（cache 现成）。不用 token 序列：①cache 只存 mean-pool（全文只在 parts 里，恢复不确定），token 序列需重流式；②核心对照是门控，语言形式不变才隔离变量。token 序列留作下一变量（需 embed_tokens 254M，fp16 508MB，显存仍够）。
- thinking 槽：K=4 可学习 embedding，init std=1.0（范数 ~32，与标准化 vis/lang token 同量级）。无监督信号，靠 action loss 梯度塑造；探针测其信息含量。
- action slot：Rectified Flow x_t embedding + time MLP（同 Phase 2，防塌缩口径不变，target 全 detach）。

### Qwen 本体如何进 loop
- 取文本塔最后层组 **layers 20–23**（3×linear_attention + 1×full_attention，83.0M 参数，实测 safetensors 计数）作权重共享 F，R=8 轮迭代 = 32 次 layer pass。embed/vision/MTP 不实例化（选择性加载，实测 53 tensors）。
- **F 必须是 delta**：decoder layer 内部已做残差加，定义 F(h)=LayerGroup(h)−h，更新 h += (g_role/R)·F(h)。不减 h 会静默变成 h·(1+g/R)+…（mix 式），污染门控语义。代码已实现并测试。
- 因果掩码继承 decoder layer：action 在最后，thinking 看不到噪声 action slot（无 x_t 泄漏）。与 Phase1/2 双向 LoopBlock 不同，两臂共享，不影响对照。
- 备选层组：19+23（2×full-attn，36.7M）避开 linear_attention 的 T4 fp16 kernel 风险（causal_conv1d / flash-linear-attention 在 Kaggle 多半缺失，走 PyTorch 参考实现，慢但正确——本机 CPU 已见 fallback 警告，实测可跑）。默认 20–23 保 hybrid 本体身份；smoke 若步时过高切 19+23（改 --qwen-layers 一参数）。

### 冻结 / LoRA
- 层组全冻结。LoRA r=8, alpha=16，手写实现无 peft 依赖，目标：q/k/v/o_proj、gate/up/down_proj、linear_attn 的 in_proj_qkv/in_proj_z/out_proj（实测 25 个模块，0.85M 参数）。B 零初始化 = 起点恒等（实测）。
- 可训练总计 ~3.06M：LoRA 0.85M + slot（x_embed/readout/time_mlp）~2.21M + think/state_proj/gates ~0.01M。
- lr：LoRA 2e-4，slots/readout/gates 1e-3（两臂同）。权重 fp32 master + autocast fp16 计算（fp16 参数 + AdamW 小 lr 有更新下溢风险；83M fp32 = 332MB 无压力）。

### 门控两臂（唯一变量）
- unified：单标量 g 全 token（Phase 2 胜出形式）。
- split：g_think（vis/lang/think）vs g_action（action slot），独立 logit，同 init 0（g=0.5）。
- 更新同为 h += (g_role/R)·F(h)。等门控值时两臂输出逐位相同（实测 maxdiff=0）；split 两门梯度不同（实测）；unified 臂 action logit 无梯度（实测）。

## 2. 显存估算（T4 16GB，batch64 T=7 R=8，估算）
| 项 | 估算 |
|---|---|
| 层组权重 fp32 | 332 MB |
| 可训练参数+梯度+Adam 状态（3.06M） | ~50 MB |
| 激活（32 layer pass 全存反向，~12MB/pass） | ~0.4 GB |
| cache mmap + batch | <0.3 GB |
| 合计 | **~1.1 GB**，远低于 16GB |
全文本塔备选（24 层+embed，fp16）也仅 1.54GB——显存不是约束，步时才是。

步时估算：Phase2 R8 单 block 步时未单独测；18 runs/42min 反推 ~35ms/step（4000 步）。新 F 每轮 4 层 ×8 轮，参数量 ~10× toy block，linear_attn 参考实现拖慢。估 150–400ms/step → 6 runs ×4000 步 ≈ 1–2.7h。**估算，smoke 首 run 实测校准；超 400ms 切 19+23 或降 steps。**

## 3. 本机验证（实测）
- tests/test_role_gated.py 全过：两臂等门控等价、split 门梯度分离、LoRA 恒等初始化+冻结、防塌缩地板。
- --qwen：layer23 单层（18.6M，可训练 0.20M）与 20–23 组（83.9M，可训练 0.85M）CPU 前向/反向有限，LoRA 与双门均有梯度。**delta 范数仅 ~2.3（h 范数 32）**：每轮移动 (g/R)·2.3≈0.14（g=0.5 初值），8 轮累计 ~1.1，相对流形尺度小。风险：g 可能学到饱和 1 仍移动不足，或 LoRA 需放大 F。smoke 必看 g 轨迹与 role 范数；若 g→1 饱和，下一步是输入尺度校准（非本轮变量）。
- toy 两臂 30 步（bridge_probe 35 集）：unified best 1.5978 / split 1.5979，split 门已分化（g_think 0.4951 vs g_action 0.4937）。只验逻辑，不作结论。
- qwen layer23 split 5 步：val 1.984→1.988，地板 1.934（probe 小样本），管线通。

## 4. 矩阵预注册（未开跑）
unified vs split × R8 × 3 seeds = 6 runs，4000 步 batch64，λ=0，done.json 续跑，config/code hash，混合版本拒绝判定。脚本 kaggle/phase3_role_gate_matrix.py。
判定（best velocity MSE，split−unified）：
- split 胜（diff < −max(pooled_std, 0.02) 且无 collapse）：thinking/action 抢刚度，需不同 g；看 g_think/g_action 分离量作机制证据。
- 平（|diff| ≤ 阈值）：R8 下一个全局阻尼够，刚度不按角色 contested，或门控拆分不是杠杆。
- split 负（diff > 阈值或 collapse）：额外自由度伤共适应，统一 g 是对的约束。
参考锚（不同 backbone，不排名）：Phase2 gated+euler R8 best 1.093±0.005，地板 1.895，std_v 1.3765。

记录项：每角色 g 与有效步长、grad 峰值、非有限/overflow、per-role 残差范数、探针（obs/think_mean/action_slot × state/action，逐轮含 round0）、anytime、dynamics。

## 5. Kaggle 执行步骤（等指令后）
1. cache 二选一：①从 notebook Version 2 输出恢复 data/cache/bridge（268MB）到新 session working；②重跑 phase2_preencode 全量（实测 23 分钟，权重需 HF 下载或 dataset）。推荐①，失败走②。
2. 更新私有 dataset 为 loop-latent-phase3prep.zip（代码，无权重/cache/runs）；权重 Qwen3.5-0.8B 在 working weights/（HF 公开 ungated，1.7GB）或私有 dataset。
3. smoke：单 run unified seed0 跑 50 步测步时/显存/g 轨迹（--steps 50），校准总时长，linear_attn 过慢切 --qwen-layers 19,23（两臂同切，记录）。
4. 正式：python kaggle/phase3_role_gate_matrix.py（6 runs，交互式，禁后台 commit）。
5. 回传：两臂 best/final mean±std、g_think/g_action、判定、grad 峰、探针。

## 6. 文件
- model/role_gated_loop.py（RoleGatedLoop / QwenLayerGroupF / LoRALinear / ToyF）
- train_phase3_prep.py（单 cell runner，两臂同代码）
- kaggle/phase3_role_gate_matrix.py（6 runs + 预注册判定）
- tests/test_role_gated.py（--qwen 含本体加载测试）
- 包：loop-latent-phase3prep.zip
