# AlphaZero 自博弈路线技术方案

> **目标：** 从"经典 AI 自博弈 + 硬标签 cross-entropy" 升级到 "**NN+MCTS 自博弈 + 软标签 KL 散度**" 的完整 AlphaZero 风格迭代闭环。
>
> **适用读者：** 项目维护者 / 想了解棋类 RL 完整链路的 ML 学习者
>
> **状态：** 📋 待实施。当前阶段（V7）已完成"经典 AI 自博弈 + 神经网络学习"的预处理版 AlphaZero；本路线是真正意义上的 AlphaZero。

---

## 1. 当前架构回顾（Baseline）

```
┌────────────────────────────────────────────────────────┐
│                  现有 V7 训练链路                       │
├────────────────────────────────────────────────────────┤
│                                                        │
│  XiangqiAiService（Alpha-Beta 8-ply + QSearch）        │
│           ↓                                            │
│  ChineseChess.SelfPlay ── JSONL ──→                    │
│     每步记录：BoardEncoding, LegalMoves,               │
│               SelectedMove（bestMove 单一索引）          │
│               Result, SearchScore, DepthReached        │
│                                                        │
│  train_cnn_policy_value.py / train_v7_combined.py     │
│     Loss = CE(policy_logits, SelectedMove)             │
│          + MSE(value_pred, Result × sideToMove)        │
│                                                        │
│  export_cnn_onnx.py → .onnx                           │
│                                                        │
│  XiangqiNeuralAiService + MctsAiService               │
│     (Alpha-Beta 之外的可选 AI 模式)                      │
│                                                        │
└────────────────────────────────────────────────────────┘
```

**当前链路的核心特征：**
- ✅ 规则引擎稳定、棋盘编码稳定、训练-推理张量对齐
- ✅ 已经有完整的 PUCT MCTS（Dirichlet noise、temperature、cached value）
- ❌ **自博弈数据来源是"经典 AI bestMove"，不是 MCTS 访问分布**
- ❌ **训练目标是硬标签（单一 bestMove），不是软标签（MCTS 访问分布）**
- ❌ **没有"新旧模型对战评估 → 自动替换"环节**

**V7 当前棋力：**
- 自博弈数据：262K 样本（500 + 2000 局合并）
- Val Top-10：24-34%（样本/参数比 ~0.04，仍然稀疏）
- 实测 vs Level 4 Alpha-Beta：未严格评估，估计 **中等偏弱**

---

## 2. AlphaZero 路线总体设计

```
┌────────────────────────────────────────────────────────────────┐
│                  目标 AlphaZero 训练链路                         │
├────────────────────────────────────────────────────────────────┤
│                                                                │
│   ┌───────────────────────────────────────────────────────┐    │
│   │              AlphaZero 自我对弈循环                     │    │
│   │                                                       │    │
│   │   ┌──────────┐    MCTS(NN)    ┌──────────────────┐    │    │
│   │   │当前最佳NN├────── 选招 ─────┤ 对弈产生 π(a|s)   │    │    │
│   │   │   模型   │    temperature>0 │ visit 分布作 label│    │    │
│   │   └──────────┘                  └────────┬─────────┘    │    │
│   │       ↑                                 │              │    │
│   │       │ 新模型胜率 > 55%                ▼              │    │
│   │       │                          ┌─────────────┐       │    │
│   │       └─────────── 替换 ─────────┤ 训练 NN 模型 │       │    │
│   │                                  │  Loss=KL(π,P)│       │    │
│   │                                  │       +MSE(v)│       │    │
│   │                                  └─────────────┘       │    │
│   └───────────────────────────────────────────────────────┘    │
│                                                                │
│   外部评估：每隔 N 轮让当前模型 vs Level 4 Alpha-Beta 打 50 局    │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

**AlphaZero 三要素改造：**

| # | AlphaZero 必备 | 当前状态 | 改造项 |
|---|---|---|---|
| 1 | **MCTS 访问分布 π(a\|s) 作为 policy target** | ❌ 只有 SelectedMove | SelfPlay 输出 8100 维 soft target；训练 loss 改 KL |
| 2 | **自博弈对手是当前最佳模型（不是固定对手）** | ⚠️ 半：经典 AI 是固定对手 | SelfPlay 用 `MctsAiService` 选招；iteration loop 替换模型 |
| 3 | **新旧模型对战评估 → 胜率 > 55% 才替换** | ❌ 无 | `AiMatchRunner` 已就绪 → 写一个 `evaluate.sh` 包装 + 阈值判断 |

---

## 3. 改造清单（按优先级）

### Phase 1：数据 Schema 升级（1-2 周）

#### 3.1.1 SelfPlay 输出新字段

修改 `ChineseChess/ChineseChess.SelfPlay/Program.cs` 和 `SelfPlayRow` record：

```csharp
// 新增字段
internal sealed record SelfPlayRow(
    int GameId,
    int MoveIndex,
    string Side,
    int SideToMove,
    float[] BoardEncoding,
    int[] LegalMoves,
    int SelectedMove,             // 保留兼容（= argmax π）
    int Result,
    double SearchScoreSidePerspective,
    double SearchScoreRedPerspective,
    int DepthReached,
    int Nodes,
    double TimeMs,
    double ValueWeight = 1,
    double PolicyWeight = 1,
    bool UseForValueTraining = true,
    bool UseForPolicyTraining = true,
    bool Unfinished = false,
    string EndReason = "unfinished",
    
    // ─── 新增 AlphaZero 字段 ───
    float[]? VisitPolicy = null   // 8100 维，访问次数归一化分布 π(a|s)
);
```

**理由：** hard label（SelectedMove）和 soft label（VisitPolicy）都保留，可以对比 KL 训练 vs CE 训练效果。

#### 3.1.2 SelfPlay 主循环：替换选招逻辑

```csharp
// 当前 (Line 58):
var result = ai.ChooseMove(state.Board, state.Turn, options.Level, state.History, options.TimeMs, selectionOptions);

// 改为：
//   - NN 模型存在 → MCTS 选招（temperature > 0 增加多样性）
//   - NN 不存在 → 退回经典 AI（保持兼容）
var mctsAi = mctsService; // 预创建，NN 模型变更时重建
var mctsResult = mctsAi.Search(
    state.Board, state.Turn, state.History,
    simulations: options.MctsSimulations,    // 新参数，默认 200
    temperature: moveIndex < 30 ? 1.0f : 0.1f,  // 开局温度高，残局低
    timeLimitMs: options.TimeMs
);
var selectedMove = MoveEncoder.Encode(mctsResult.BestMove!);

// 提取访问分布 π(a|s)
var visitPolicy = ExtractVisitPolicy(mctsResult, legalMoves, actionSpaceSize: 8100);
// → float[8100]，legal moves 的访问次数按 N^(1/temp) 归一化，
//   illegal moves = 0
```

**新增命令参数：**
- `--useMcts true|false` (默认 true 当模型存在时)
- `--mctsSimulations 200`
- `--mctsModelPath ../artifacts/cnn_policy_value.onnx`

#### 3.1.3 新增 `SelfPlayRunner` 子项目（可选，但更清晰）

将 self-play 拆成独立的项目结构，方便循环调用：

```
ChineseChess.SelfPlay/
├── Program.cs              # CLI 入口
├── SelfPlayRunner.cs       # 核心循环
├── MoveSelector.cs         # 抽象：classic | mcts(nn)
└── SelfPlayOptions.cs      # 参数解析
```

**好处：** 后续可以直接通过 .NET API 调用 `SelfPlayRunner.RunAsync(...)`，实现自动化 iteration loop。

---

### Phase 2：训练脚本支持软标签（1 周）

#### 3.2.1 数据集支持 VisitPolicy

修改 `train_cnn_policy_value.py` / `train_v7_combined.py`：

```python
class SelfPlayDataset(Dataset):
    def __getitem__(self, idx):
        row = self.data[idx]
        
        # 解析 VisitPolicy（新增）
        if 'VisitPolicy' in row and row['VisitPolicy'] is not None:
            # 软标签：KL 散度
            visit_policy = np.array(row['VisitPolicy'], dtype=np.float32)
            assert visit_policy.shape == (8100,)
        else:
            # 软标签：硬 one-hot（兼容旧数据）
            visit_policy = np.zeros(8100, dtype=np.float32)
            visit_policy[row['SelectedMove']] = 1.0
        
        return features, visit_policy, value_target, policy_weight, value_weight


# Loss 计算
def compute_loss(model_output, batch):
    policy_logits, value_pred = model_output
    visit_policy_target, value_target, policy_weight, value_weight = batch
    
    # Policy Loss: KL(π_visit || softmax(policy_logits))
    log_probs = F.log_softmax(policy_logits, dim=-1)
    policy_loss = -(visit_policy_target * log_probs).sum(dim=-1)  # soft cross_entropy
    policy_loss = (policy_loss * policy_weight).mean()
    
    # Value Loss: MSE
    value_loss = ((value_pred - value_target) ** 2 * value_weight).mean()
    
    return policy_loss + value_loss, policy_loss, value_loss
```

**关键：** loss 从 CE(hard) → KL(soft)。公式上等价于 `-(π · log_softmax(z))`，因为 VisitPolicy 已经归一化。

#### 3.2.2 训练对比实验

跑两组对照：
- **Group A**：用 V7 硬标签数据（bestMove）继续 fine-tune 50 epoch
- **Group B**：用 VisitPolicy 软标签数据（NN+MCTS 自博弈产出的新数据）从头训练

观察 val_loss 下降速度、Top-1 命中率、MCTS 实测棋力。

---

### Phase 3：Iteration Loop（2-3 周）

#### 3.3.1 自动化脚本

新建 `run_alphazero_loop.sh`（参考 `run_parallel_selfplay.sh` 风格）：

```bash
#!/bin/bash
# AlphaZero 迭代循环
# 每轮：
#   1. 用当前模型跑 N 局 self-play，产出 VisitPolicy 数据
#   2. 合并新旧数据，训练新模型
#   3. 导出新 ONNX
#   4. 新模型 vs 旧模型打 50 局，胜率 > 55% 才替换

set -e

MODEL_DIR="artifacts"
DATA_DIR="data/selfplay"
CURRENT_MODEL="$MODEL_DIR/cnn_policy_value.onnx"
CANDIDATE_MODEL="$MODEL_DIR/candidate.onnx"
HISTORY_FILE="$MODEL_DIR/iteration_history.jsonl"

NUM_GAMES_PER_ITER=200    # 每轮对弈局数
NUM_ITERATIONS=20         # 总迭代轮数
EVAL_GAMES=50             # 评估对局
WIN_RATE_THRESHOLD=0.55   # 替换阈值

for iter in $(seq 1 $NUM_ITERATIONS); do
    echo "═══ Iteration $iter / $NUM_ITERATIONS ═══"
    
    # 1. Self-play
    GAME_FILE="$DATA_DIR/iter_${iter}.jsonl"
    ./run_parallel_selfplay.sh --games $NUM_GAMES_PER_ITER --model $CURRENT_MODEL --out $GAME_FILE
    
    # 2. Train (combine all historical data)
    COMBINED="$DATA_DIR/train_combined.jsonl"
    cat $DATA_DIR/iter_*.jsonl > $COMBINED
    python train_v7_combined.py \
        --input $COMBINED \
        --output "$MODEL_DIR/cnn_policy_value_iter${iter}.pt" \
        --epochs 20 --batch-size 256 \
        --resume-from $CURRENT_MODEL  # 从当前模型 fine-tune
    
    # 3. Export ONNX
    python export_cnn_onnx.py \
        --input "$MODEL_DIR/cnn_policy_value_iter${iter}.best.pt" \
        --output $CANDIDATE_MODEL
    
    # 4. Evaluate: candidate vs current
    WIN_RATE=$(./eval_match.sh \
        --model-a $CANDIDATE_MODEL --name-a "Candidate" \
        --model-b $CURRENT_MODEL --name-b "Current" \
        --games $EVAL_GAMES)
    
    # 5. Replace or rollback
    if (( $(echo "$WIN_RATE > $WIN_RATE_THRESHOLD" | bc -l) )); then
        echo "✅ Win rate $WIN_RATE > $WIN_RATE_THRESHOLD, replacing"
        cp $CANDIDATE_MODEL $CURRENT_MODEL
    else
        echo "❌ Win rate $WIN_RATE ≤ $WIN_RATE_THRESHOLD, keeping current"
    fi
    
    echo "{\"iter\": $iter, \"win_rate\": $WIN_RATE, \"timestamp\": \"$(date)\"}" >> $HISTORY_FILE
done
```

**注意：** 完整 20 轮 iteration 可能需要几天到一周（取决于 self-play + 训练速度）。

#### 3.3.2 评估器

新建 `eval_match.sh`：

```bash
#!/bin/bash
# ONNX vs ONNX 自动对战，输出胜率
dotnet run --project ChineseChess/AiMatchRunner -- \
    --games ${EVAL_GAMES} \
    --model-a $MODEL_A --name-a "A" \
    --model-b $MODEL_B --name-b "B" \
    --use-mcts true --mcts-sims 200
```

**AiMatchRunner 改造：** 当前只支持 ONNX vs 经典 AI，需扩展支持任意两个 ONNX 模型对战。

---

### Phase 4：评估 Pipeline 完善（持续）

#### 3.4.1 棋力评估矩阵

每次训练完成后，跑完整评估：

| 对手 | 评估指标 |
|------|---------|
| Level 1 (随机) | 预期胜率 > 95% |
| Level 2 (单步) | 预期胜率 > 80% |
| Level 3 (4-ply) | 预期胜率 > 60% |
| Level 4 (8-ply) | 预期胜率 > 40% ← 当前瓶颈 |
| 旧版自己 | 跟踪 Elo 提升 |

#### 3.4.2 Ablation Study

跑几组消融实验，回答关键问题：

| 问题 | 对照组 |
|------|--------|
| 软标签 vs 硬标签 | 数据相同，loss 不同（KL vs CE） |
| Visit policy temperature | temp=1.0 vs temp=0.5 vs temp=0.1 |
| MCTS sims 影响 | 50/100/200/400 sims 对比 |
| Iteration 是否必要 | 一次性训练 vs 5/10/20 轮迭代 |

---

## 4. 关键技术决策点

### 4.1 软标签的归一化方式

**问题：** MCTS 输出 `VisitCount[action]`，怎么变成可训练的目标分布？

**方案对比：**

| 方案 | 公式 | 优点 | 缺点 |
|------|------|------|------|
| A. 原始访问次数归一化 | π(a) = N(a)^(1/τ) / Σ N(b)^(1/τ) | AlphaZero 原版 | 高 visit count 的走法权重过大 |
| B. log 平滑 | π(a) = log(1+N(a)) / Σ log(1+N(b)) | 平滑度高，训练稳定 | 偏离 AlphaZero |
| C. 混合 | π = α·原始 + (1-α)·uniform | 鲁棒 | 多一个超参 |

**建议：** 先用 A（原始），等训练稳定后试 B/C。

### 4.2 训练时的迭代 vs 全部数据

**问题：** 每轮 iteration 用历史全部数据，还是只用最新一轮？

| 方案 | 优点 | 缺点 |
|------|------|------|
| 全部历史 | 数据量增长，训练更稳定 | 老数据质量越来越差，可能拖累 |
| 仅最新 | 永远用最强对手产生的数据 | 数据量小，可能过拟合 |

**AlphaZero 原版：** 用全部历史，但加上"防止分布漂移"约束。本项目**先用全部历史**，观察训练 loss 是否正常下降；如果不收敛再加约束。

### 4.3 Dirichlet Noise 强度

**当前值：** alpha=0.3, epsilon=0.25（标准 AlphaZero）

**保留原因：** 这是 AlphaZero 在围棋上验证过的参数，象棋与之相似（同一量级分支因子）。不建议动。

### 4.4 自博弈的"棋力天花板"

**问题：** Self-Play 永远不能超越当前最佳模型。怎么办？

**解决方案（参考 AlphaZero 论文）：**
1. MCTS 提供超越单次前向的"软棋力"（聚合多个走法）
2. 随着 iteration 增加，模型的 value head 越来越准 → MCTS 选招越来越准
3. 实验上从 0 棋力开始，iteration 40+ 局可达到世界冠军水平

**对于本项目：** 预期 5-10 轮 iteration 就能显著超过当前 V7 棋力；20+ 轮可能接近 Level 4 Alpha-Beta。

---

## 5. 里程碑 & 时间预估

| 里程碑 | 关键产出 | 预计耗时 | 阻塞依赖 |
|--------|---------|---------|---------|
| M1 | SelfPlay 产出 VisitPolicy JSONL（与 bestMove 兼容） | 1 周 | - |
| M2 | 训练脚本支持软标签 KL loss | 3 天 | M1 |
| M3 | 1000 局 NN+MCTS self-play 数据（temperature=1.0） | 3-5 天（5 进程并行） | M1 |
| M4 | 用软标签从头训练 V8，对比 V7 val 指标 | 1 周 | M2 + M3 |
| M5 | 跑通第 1 轮 iteration loop（M4 → self-play → 训练 → 评估） | 1 周 | M4 |
| M6 | 完成 10 轮 iteration，实测 vs Level 4 胜率 | 2-3 周 | M5 |
| M7 | Ablation study 报告 + 文档更新 | 1 周 | M6 |

**关键路径：** M1 → M3（数据生成）→ M4（首次训练）→ M5（loop 验证）

**总预估：** 8-10 周（业余时间）。其中纯 GPU/CPU 算力时间约 30-50 小时。

---

## 6. 风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| **R1：自博弈数据生成太慢** | M3 卡住整个 pipeline | 5 进程并行 + 减少 sims 数量 + 异步 IO |
| **R2：软标签训练 loss 震荡** | 模型不收敛 | 学习率降低（5e-5 → 1e-5），加 label smoothing |
| **R3：iteration 不收敛 / 棋力下降** | 整套方案失败 | 保留最佳历史模型作为 fallback；增加 win rate 阈值 0.55 → 0.6 |
| **R4：内存不够（262K → 2M 样本）** | 训练崩溃 | `train_v7_combined.py` 分块加载已实现，670MB → 8GB 可承受 |
| **R5：CPU 推理太慢，MCTS 自博弈 1 局要 30 分钟** | 数据生成瓶颈 | MCTS sims 100-200 起步；可考虑 ONNX GPU 推理 |
| **R6：iteration 评估方差大** | 50 局评估不可靠 | 用更多对局（100-200 局）；统计 95% 置信区间 |

---

## 7. 不在本次范围内的改进

这些是有价值但**不在 AlphaZero 核心路线上**，留作后续：

| 改进 | 说明 |
|------|------|
| 策略头架构改造 | 当前 Linear(180→8100) 占 95% 参数；改 factored from/to |
| 数据增强扩展 | 当前仅水平翻转；可加对称性 + 旋转（仅适用于红黑对称棋类）|
| GPU 推理加速 | 当前 CPU ONNX Runtime；MCTS sims 受限 |
| 模型蒸馏 | 小模型学大模型的软分布 |
| 多进程 MCTS | 当前单线程 MCTS；可用 virtual loss 跑并行 sims |

---

## 8. 关键代码入口

实施时按这个顺序读：

1. `ChineseChess/ChineseChess.SelfPlay/Program.cs` — 看现有 self-play 流程（line 43-156 主循环）
2. `ChineseChess/ChineseChess.Core/Services/MctsAiService.cs` — MCTS 已完整实现，**直接复用**（Search 方法 line 58）
3. `ChineseChess/ChineseChess.AiMatchRunner/Program.cs` — 评估器模板（参考对战逻辑）
4. `train_v7_combined.py` — 训练脚本，支持分块加载，扩展 dataset 即可
5. `run_parallel_selfplay.sh` — 并行自博弈参考

---

## 9. 一句话总结

> **本项目的"自我进化" = 把 SelfPlay 选招从"经典 AI bestMove"换成"MCTS 访问分布"，训练 loss 从 CE 换成 KL，再加上一个"新模型 vs 旧模型评估替换"的循环。**

技术栈完全不变（依然 C# + Python + ONNX），核心组件（MCTS、训练脚本、ONNX 导出、C# 推理）都已就位，**改造的是数据格式和替换循环**。