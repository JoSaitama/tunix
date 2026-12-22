# dtv-flip（GSM8K / GRPO）

`dtv-flip` 沿用普通 DTV / DTV-LOO 的完整 sample loss 梯度评分，
将原先置零的负分梯度改为取反。policy 与 KL 均参与评分并一起翻转。
不改 advantage、reward 或答案，也不采用 policy-only 评分。

对于对应 batch/group 内的完整梯度 `g_i`：

- DTV：`s_i = dot(g_i, mean_j(g_j))`。
- DTV-LOO：`s_i = dot(g_i, sum_{j != i}(g_j) / (N - 1))`。
- 仅 `s_i < 0` 的样本有资格翻转；在本批配额内选 score 最低的样本，使用 `w_i=-1`。其他样本（包括未入选负分）使用 `w_i=+1`。同分按原 completion 索引稳定选择。
- 更新梯度为 `sum_i(w_i * g_i) / N`，不除以权重和。
- DTV 和 DTV-LOO 支持下述两种配额，LOO 最低保留比例不适用于 flip。

batch 指现有 trainer 一次 `_train_step` 的 micro-batch；group 指其中同一
prompt 的 `num_generations` 个 sample。与原方法一样，在当前可训练参数上
计算梯度（启用 LoRA 时为 LoRA 参数）。不跨梯度累积步骤重新计算全局分数。
非法 group 布局或 LOO population 小于 2 会报错；非有限 score 会中止该次执行。

## 完整算法与实验口径（2026-12-12 核对）

本节对应 `run_dtv_flip.sh dtv batch`、`dtv-loo batch` 和其 group 变体。
当前 flip 路由要求 full-gradient 配置，启用 policy-only 评分变量会报错。

| 阶段 | 实际计算范围 |
| --- | --- |
| GRPO advantage | 同一 prompt 的 4 条 completion，以 reward 的组内均值和样本标准差归一化，标准差使用 `ddof=1`，分母加 `1e-4` |
| 单 completion loss | 有效 completion token 上平均的 clipped policy loss 加 `beta * KL`，当前 GSM8K 默认 `beta=0.08` |
| 单 completion 梯度 | 对上述完整 loss 求导，LoRA 训练只对 `nnx.LoRAParam` 求导 |
| DTV / DTV-LOO reference | 由同一完整 loss 的原始梯度组成，参考集合由 batch/group 指定 |
| 选择 flip | 负分中选分数最低的若干条，数量受配额限制 |
| flip | 选中 completion 的完整 policy 与 KL 梯度一起乘 `-1` |
| 聚合 | 按原 completion 数平均，再交给原有梯度裁剪和 AdamW |

单 completion `i` 的数学定义如下。`m_it` 是已有 completion mask，
`a_i` 是已计算并固定的 advantage，`p_it` 是 actor 对已有 token 的概率。
`p_old,it` 来自 rollout 保存的 log-prob；未提供时使用当前 log-prob 的
`stop_gradient` 副本。`p_ref,it` 来自固定 reference model。

```text
A_i = (reward_i - mean(rewards_of_same_prompt))
      / (sample_std(rewards_of_same_prompt, ddof=1) + 1e-4)

rho_it = exp(log p_it - log p_old,it)
policy_it = -min(rho_it * A_i,
                 clip(rho_it, 1-epsilon, 1+epsilon_high) * A_i)
d_it = log p_ref,it - log p_it
KL_it = exp(d_it) - d_it - 1
L_i = sum_t m_it * (policy_it + beta * KL_it) / max(sum_t m_it, 1)
g_i = gradient(L_i, trainable_parameters)
```

这是 GSM8K 标准 GRPO、`sequence-mean-token-mean` 聚合下的表达。
rollout token、reward、advantage 和 reference/old log-prob 在该次求导中固定。
batch 模式的 `C_i` 包含一次 trainer 调用的全部 completion，当前 4 个
prompt × 4 条共 16 条。group 模式的 `C_i` 包含同一 prompt 的 4 条。
advantage 的 prompt 分组与评分参考的 batch/group 是两个独立的范围。

```text
DTV:     s_i = dot(g_i, sum_{j in C_i} g_j / |C_i|)
DTV-LOO: s_i = dot(g_i, sum_{j in C_i, j != i} g_j / (|C_i|-1))
```

内积涵盖全部可训练参数的所有坐标。DTV 包含自身贡献，LOO 去掉自身贡献。
分数使用求导后、flip 前、梯度裁剪和 AdamW 前的梯度。
DTV 保留梯度叶子的计算 dtype；LOO 先转为 float32，用
`(dot(g_i, sum_j g_j) - dot(g_i, g_i)) / (|C_i|-1)` 求分数。
负分判断和排序由实际有限精度分数决定。

下面伪代码包括两种配额。`t` 是从 1 开始的 actor optimizer update 编号，
`r` 是旧累计模式的小数余量，初始为 0。比例 `k=a/b` 按精确有理数表示。
在当前 GSM8K 无梯度累积配置中，一次更新对应一次 16-completion trainer 调用。

```text
state = {fractional_remainder: 0, seen_active: 0, seen_all: 0, flipped: 0}
theta = initial LoRA parameters
optimizer_state = original AdamW state

for actor_update t = 1, 2, ...:
    B = original GRPO rollout and prepared training inputs
    # 每题生成 4 条，按组计算 advantage，保存 mask/reference/old log-prob
    N = number of completions in B
    enabled = ((t - 1) mod frequency == 0)

    if enabled:
        for completion i in B:
            L_i, aux_i = FULL_GRPO_LOSS(theta, B[i])
            g_i = gradient(L_i, theta)

        scores = DTV_OR_LOO(g_1, ..., g_N, score_scope)
        fail if any score is NaN or infinite

        if quota_mode == batch_nearest_even:
            q = 2 * min(floor((N*a + b)/(2*b)), floor(N/2))
        else:  # cumulative_floor_no_catchup
            q, r_new = divmod(N*a + state.fractional_remainder, b)
            state.fractional_remainder = r_new

        candidates = indices with scores[i] < 0
        candidates = stable_sort(candidates, key=(scores[i], i))
        selected = first min(q, len(candidates)) entries
        w_i = -1 if i in selected else +1
        w = stop_gradient(w)
        G = sum_i w_i * g_i / N
        signed_loss = sum_i w_i * L_i / N
        raw_loss = sum_i L_i / N
        aux = ordinary mean_i(aux_i)  # KL 等指标使用原符号
        state.seen_active += N
        state.flipped += len(selected)
    else:
        G = gradient(original full batch GRPO loss, theta)
        q = 0
        selected = empty
        scores = w = null
        signed_loss = raw_loss = original full batch GRPO loss
        aux = ordinary batch metrics
        # 当前步跳过评分，小数余量和 active 计数暂停

    state.seen_all += N
    G = original clip_by_global_norm(G)  # 当前配置启用时
    theta, optimizer_state = original AdamW(G, theta, optimizer_state)
    record scores, weights, enabled, q, len(selected), signed_loss, raw_loss
    record aux and measured flip fractions:
        active_fraction = state.flipped / max(state.seen_active, 1)
        overall_fraction = state.flipped / state.seen_all
```

启用步的负分不足时，未用整数名额到期作废。`frequency=1` 每步启用，
`frequency=2` 第 1、3、5…步启用。逐 batch `k=0.1` 在 16 条时配额为 2，
单次最多 12.5%；若只有 1 条负分就翻 1 条，没有负分就翻 0 条。
两种配额共用 frequency。旧累计模式在连续启用的 16 条批次上给出
`1,2,1,2,2,...`，跳过步不产生新配额。

聚合可写为 `G = G_original - (2/N) * sum_{i in selected} g_i`。
每条被选中的梯度均保留其翻转前范数，整批梯度的方向与范数可能改变。
符号选择由 stop-gradient 固定；实现直接聚合已算出的梯度。
AdamW 使用同一份动量状态，weight decay 在聚合之后由优化器执行。
最终参数增量还受裁剪、动量、预条件与 weight decay 影响。

若启用梯度累积，同一次 actor update 的 micro-batch 共用 frequency 相位；
评分、配额及 signed mean 分别在各次 `_train_step` 上计算，再由既有优化器
累计逻辑处理。伪代码中的原优化器调用应保留该累计包装。

Random Flip 在启用步从全 batch 均匀无放回抽取 `q` 条，并对完整 loss 应用
同一组正负号。它通过 signed batch loss 一次反传取得 `G`，省去逐样本梯度
和 DTV 评分；此分支会抽满配额。DTV/LOO 则受负分候选数约束。
定额 Filter 的 selected 梯度权重为 0，按保留数量归一化。

决策 JSONL 使用 `score_objective="total"`、`flip_application="full"`
记录 DTV/LOO 的评分与翻转范围；同时保存 `scope`、`quota_scope="batch"`、
`quota_policy`、`configured_fraction`、`frequency`、`scores`、`weights`、
实际翻转数以及 active/overall 实测比例。跳过步的 scores/weights 为 null。
KL 辅助日志保持普通均值，日志中的正 KL 数值与完整 KL 梯度被翻转可以同时发生。

代码对应 `tunix/rl/dtv_flip_trainer.py` 的 `alignment_scores`、
`_lowest_negative_weights`、`select_flips`、`_train_step`，
`tunix/rl/grpo/grpo_learner.py` 的 `grpo_loss_fn`、`compute_advantages`，
`tunix/rl/common.py` 的 `compute_kl_divergence`、`aggregate_loss`，以及
`my_example/train.py` 的 `build_optimizer`。

## 累计翻转配额（默认模式）

`TUNIX_DTV_FLIP_MAX_FRACTION` 默认 `0.1`，表示累计参与 flip 评分的
completion 的翻转上限。默认每次更新都启用 flip。
评分仍按所选 batch/group 范围；翻转配额统一在当前 `_train_step` 的全部样本中分配。

令 `S_t` 为截至当前批次累计参与 flip 评分的 completion 数，`r` 为配置比例：

```text
本批配额 q_t = floor(r*S_t) - floor(r*S_(t-1))
实际翻转数 = min(q_t, 当前批次负分数)
```

只保留取整产生的小数余量；负分不足导致的未用整数名额作废，不会在后续追补。
因此实际累计翻转数始终不超过 `floor(r*S_t)`，负分充足时长期接近 r，
负分不足时实际比例更低，不为了凑数翻转零分或正分。
每批16个 completion 时，10%配额前五批为 `1、2、1、2、2`，
共80个 completion 最多翻8个。个别批次2/16=12.5%符合累计上限定义。

比例使用精确有理数取整，支持 0 到 1，分母最多 1000000。累计模式中，0
使配额为零，1 给启用批次的每条负分 completion 一个名额。配额按实际
处理的 completion 数推进。
每次训练实际再次处理的completion都计数，不按去重后的唯一文本数计数。

例如显式指定10%（原CLI不变）：

```bash
TUNIX_DTV_FLIP_MAX_FRACTION=0.1 ./my_example/run_dtv_flip.sh dtv batch
TUNIX_DTV_FLIP_MAX_FRACTION=0.1 ./my_example/run_dtv_flip.sh dtv-loo batch
```

## 逐 batch 配额和更新频率

设置 `TUNIX_DTV_FLIP_BATCH_FRACTION=k` 时，当前启用 batch 的配额为 `k × N`
取最近的偶数，等距时向上，最大为当前 batch 中可容纳的偶数。`N` 是这次
trainer 调用的实际 completion 数。比如 `k=0.1` 时，16、32、64、512 条
分别给 2、4、6、52 个名额。配额只用于当前批次，实际翻转数仍受负分候选数
限制，可以是奇数。16 条对应的配额比例为 12.5%。

`TUNIX_DTV_FLIP_FREQUENCY=f` 适用于两种配额模式。`f` 是正整数，默认 1，
启用第 `1, 1+f, 1+2f, …` 次 actor optimizer update。若使用梯度累积，属于
同一次 update 的 micro-batch 共用启用状态。跳过步走普通 batch loss 梯度与
原 optimizer，并暂停累计模式的配额计数和小数余量。

```bash
# 旧累计配额，仅在第 1、3、5… 步启用
TUNIX_DTV_FLIP_MAX_FRACTION=0.1 TUNIX_DTV_FLIP_FREQUENCY=2 \
  ./my_example/run_dtv_flip.sh dtv batch

# 逐 batch 偶数配额，仅在第 1、3、5… 步启用
TUNIX_DTV_FLIP_BATCH_FRACTION=0.1 TUNIX_DTV_FLIP_FREQUENCY=2 \
  ./my_example/run_dtv_flip.sh dtv batch
```

## Random Flip

`random batch` 从当前启用 batch 的所有 completion 均匀无放回抽满固定配额。
默认逐 batch 比例为 `0.1`，同样取最近偶数。当前 16 条 completion 时，每个
启用步翻 2 条。采样由 `TUNIX_EXPERIMENT_SEED` 与训练 micro-step 决定。
选中条目的完整 policy + KL loss 乘 `-1`，再按原 batch 大小平均并反传一次。
跳过步使用普通 GRPO 更新。Random Flip 使用标准的 `sequence-mean-token-mean`
GRPO loss。

```bash
TUNIX_EXPERIMENT_SEED=5 TUNIX_DTV_FLIP_BATCH_FRACTION=0.1 \
TUNIX_DTV_FLIP_FREQUENCY=2 ./my_example/run_dtv_flip.sh random batch
```

决策 JSONL 中 `method` 为 `random-flip`，记录 `random_flip_seed` 与
`flipped_indices`。DTV 评分和负分计数为 `null`。配额、实际翻转数及两种累计
比例沿用 flip 日志字段。Random Flip checkpoint 同时校验采样 seed。

## 定额 Self-Inf Filter

`filter batch` 在启用步用完整 policy + KL 梯度做 batch DTV 打分，只过滤分数
最低的负分 completion，最多使用当前 batch 的最近偶数配额。保留的梯度按保留数
求均值。未启用步执行普通 GRPO 更新。

```bash
TUNIX_DTV_FLIP_BATCH_FRACTION=0.1 TUNIX_DTV_FLIP_FREQUENCY=2 \
  ./my_example/run_dtv_flip.sh filter batch
```

这里复用 flip launcher 的环境变量。频率 2 启用第 1、3、5…步，16 条
completion 的启用步最多过滤 2 条。JSONL 记录 `method=dtv-filter`、
`filter_enabled`、`dtv_filter_quota` 和 `dtv_filter_count`，权重为 0 或 1。

## Checkpoint恢复

周期保存和最终保存都包含 `dtv_flip_budget` metadata，记录配额模式、比例、
频率、梯度累积步数、评分配置、累计计数和取整余量。恢复时根据已完成的
actor step 继续原来的频率相位。原有 v1 metadata 可按累计模式、频率 1 恢复。
变更配额模式、比例、频率或评分配置时使用新的 checkpoint 目录。
现有框架只恢复模型参数，不恢复Optax动量；本次保证配额计数恢复，不宣称
Adam训练轨迹完整等价。测试使用无动量SGD验证保存恢复后的模型和配额一致。

## 启动

在已配置好 GSM8K、模型和依赖的服务器仓库根目录执行，使用对应训练环境的 Python。
以下每条是一个独立实验，请选所需组合，不要同时启动四个任务：

```bash
# 普通 DTV score，batch 范围
./my_example/run_dtv_flip.sh dtv batch --num-test-batches 1

# 普通 DTV score，group 范围
./my_example/run_dtv_flip.sh dtv group --num-test-batches 1

# DTV-LOO score，batch 范围
./my_example/run_dtv_flip.sh dtv-loo batch --num-test-batches 1

# DTV-LOO score，group 范围
./my_example/run_dtv_flip.sh dtv-loo group --num-test-batches 1
```

`--num-test-batches 1` 限制评测数量，不限制训练步数。
其余已有 GRPO 参数可追加。脚本默认使用 `--no-wandb`、train micro-batch size 4，
与原 self-inf launcher 一致。每次生成包含 score、scope、配额、时间和 PID 的独立 checkpoint
与 metrics 路径，也支持 `--checkpoint-root`、`--metrics-log-dir` 两种参数写法。
逐 batch 模式的路径带 `batchcap` 和 `freq`，累计模式在频率大于 1 时也附加 `freq`。
传入旧 checkpoint 路径仍可能恢复已有步数；正式比较应使用独立新路径。

脚本沿用现有 `run_grpo_gemma.sh`，不修改 CLI / RLTrainingConfig。
内部通过 `TUNIX_DBC_SELF_INF_FLIP=1` 选择新 trainer，
`TUNIX_DBC_SELF_INF_LOO` 区分评分，现有 self-inf batch/group flag 确定 scope。
这些变量仅对脚本启动的子进程设置，不要求在 shell 中全局 export。
不要在 `.env` 中设置冲突的方法变量；原 launcher 会加载 `.env`。
开启任何 policy-score/policy-only 环境变量时，新 trainer 明确拒绝运行。
原过滤方法和 baseline 不开启 flip 时仍走原路径。

## 核验结果

stdout、结果导出和 `__decisions.jsonl` 默认保存到 `my_example/my result/`，
可通过 `TUNIX_MY_RESULT_DIR` 更改。文件名前缀为
`dtv-flip_<dtv 或 dtv-loo>_<batch 或 group>_cap0p1_...`。
JSONL 记录 `quota_policy`、`configured_fraction`、`frequency`、`flip_enabled`，
以及每批配额和实际翻转数。启用步包含原始 `scores`、实际 `weights` 和负分数。
跳过步的这些评分字段为 `null`，实际翻转数与配额均为零。

训练指标包括 `dtv_flip_count`、`dtv_flip_fraction`、`dtv_flip_raw_loss`、
`dtv_flip_negative_count/fraction`、`dtv_flip_quota`、`dtv_flip_seen`、
`dtv_flip_total_seen`、`dtv_flip_total`、`dtv_flip_enabled` 和两个实测比例。
`dtv_flip_active_fraction` 的分母是启用步处理的 completion 数（`dtv_flip_seen`）。
`dtv_flip_cumulative_fraction` 的分母是全部训练步的 completion 数（`dtv_flip_total_seen`）。
`skipped_samples=0`，`self_inf_kept_fraction=1`。
训练 loss 显示 signed loss；原 KL/reward 等 aux 指标仍是未加符号的普通均值，
不能将日志里的 KL 均值误认为 KL 梯度未翻转。

## 验证状态

完整训练环境中运行：

```bash
JAX_PLATFORMS=cpu python -m unittest discover -s tests/rl -p dtv_flip_trainer_test.py
```

本机缺少 `metrax`，采用显式隔离模式替换 Trainer 基类 import，
使用真实 CPU JAX、Flax autodiff、JIT、LoRA 和 Optax 验证：

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=4 \
TUNIX_FLIP_TEST_ISOLATED=1 JAX_PLATFORMS=cpu \
python -m unittest discover -s tests/rl -p dtv_flip_trainer_test.py
```

本地 JAX 0.8.1 四 CPU 设备隔离模式 30 项测试通过，覆盖两种配额、
频率调度、跳过步与普通 AdamW 的一致性、梯度累积、Orbax 保存恢复，
以及 Random Flip 单次反传与逐 completion 完整梯度取反的一致性。
隔离测试不代表完整依赖导入、TPU 显存、checkpoint restore 或完整 GSM8K 训练已验证。
服务器仍需运行正常模式测试与实际训练；本次未在服务器执行或推送代码。
