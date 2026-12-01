# ML 速成教程：给 .NET 后端工程师的中国象棋 AI 实战指南

> **目标读者：** 熟悉 C# / .NET 后端、刚接触 PyTorch 和棋类 ML 训练的同学。
>
> **不是：** 通用的"机器学习入门"。那些内容去看 Andrew Ng / fast.ai。
>
> **是：** 让你**读完就能读懂本项目 `train_v7_combined.py` 和 `MctsAiService.cs`** 的针对性 mental model。
>
> **配套文档：** [`docs/ALPHAZERO_ROADMAP.md`](../../docs/ALPHAZERO_ROADMAP.md) — 项目下一步要做什么。

---

## 0. 学习路径建议

**3 层类比帮你建立直觉：**

| ML 概念 | .NET/数据库 类比 | 你的熟悉度 |
|---------|----------------|-----------|
| Tensor / NDArray | `Array` + `Span<T>`，但多维 + GPU 加速 | 🟢 应该秒懂 |
| Softmax | 加权概率归一化，类比 SQL 的 `SUM/CASE WHEN` 软分组 | 🟢 应该秒懂 |
| 温度 (temperature) | 数据库采样时的"权重指数"，控制多样性 | 🟡 新概念，但简单 |
| CE / KL 散度 | 信息论里的"分布距离"，对应 .NET 里 metric 的不同实现 | 🔴 全新 |
| Dirichlet 分布 | "先验噪声" —— 多元版本的 Bernoulli | 🔴 全新 |
| MCTS 访问分布 | 类似 ElasticSearch 的"加权 BM25 排序后归一化" | 🟡 类比能建立 |
| Iteration loop | 持续集成 / A/B 测试灰度发布 | 🟢 类比秒懂 |

---

## 1. Tensor 与内存布局 — 你已经会了 80%

### 1.1 核心心智模型

```csharp
// .NET 里你已经会这些：
var arr = new float[1260];           // flat 1D
var arr2d = new float[10, 9];        // 2D
var arr3d = new float[14, 10, 9];    // 3D ← 这是 CNN 的"棋盘"
```

**PyTorch 里"等价"的写法：**

```python
import torch
arr1d = torch.zeros(1260)            # 1D
arr3d = torch.zeros(14, 10, 9)       # 3D
arr4d = torch.zeros(32, 14, 10, 9)   # 4D = (batch, channel, H, W)
```

### 1.2 关键差异：内存连续性

```python
a = torch.zeros(14, 10, 9)
print(a.is_contiguous())  # True — 内存连续，row-major（C# 也是 row-major）
```

**类比：** 跟 `new float[14*10*9]` 一样，连续内存。**两者都按 row-major 存储。**

### 1.3 ⚠️ 关键陷阱：`.view()` 不重排数据

```python
flat = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8])  # 9 个数
print(flat.view(3, 3))  # → [[0,1,2],[3,4,5],[6,7,8]]
```

**你以为 `.view(3,3)` 会"重新组织数据"？不，它只是换了一种解读方式。**
等价于 C# 里：

```csharp
var flat = new[] { 0, 1, 2, 3, 4, 5, 6, 7, 8 };
// Span<float> 解读为 [3, 3]：
var span2d = MemoryMarshal.Cast<float, float>(flat.AsSpan());  // 还是同一段内存！
```

**对本项目的影响：** C# 输出的 `BoardEncoding` 是 square-major：

```
flat[(row * 9 + col) * 14 + plane]
```

如果直接 `.view(14, 10, 9)`，PyTorch 会按 plane-major 解读，导致：

```
tensor[plane, row, col] = flat[plane * 90 + row * 9 + col]
                                ↑↑↑ 这里就乱了！
```

**正确做法（见 `train_cnn_policy_value.py`）：**

```python
flat = torch.tensor(board_encoding, dtype=torch.float32)
features = (flat.view(90, 14)         # [90 squares, 14 planes]
            .permute(1, 0)            # [14 planes, 90 squares]
            .view(14, 10, 9))         # [14, 10, 9] ← 此时才正确解读
```

**心智口诀：`.view()` 改维度顺序不行就用 `.permute()` + `.contiguous()` + `.view()`。**

---

## 2. Softmax — 把"分数"变成"概率"

### 2.1 数学定义

```
softmax(z_i) = exp(z_i) / Σ_j exp(z_j)
```

输出：每个值 ∈ [0, 1]，且总和 = 1。

### 2.2 .NET 类比

```csharp
// SQL 风格的"软分组"
var weights = new[] { 2.0, 5.0, 1.0 };
var sum = weights.Sum(Math.Exp);
var probs = weights.Select(w => Math.Exp(w) / sum).ToArray();
// → [0.042, 0.841, 0.114]
```

### 2.3 数值稳定性：减 max

```python
# ❌ 不稳定
exp_sum = sum(math.exp(z) for z in logits)

# ✅ 稳定（数学上等价）
exp_sum = sum(math.exp(z - max(logits)) for z in logits)
```

**为什么：** `exp(1000) = inf`，除完得 NaN。减 max 后 `max(z-max)=0`，最大值 = 1，没溢出风险。

**项目代码位置：** `MctsAiService.cs` line 156-165 已经有这段：

```csharp
var maxLogit = legalLogits.Max();
for (var i = 0; i < legalLogits.Length; i++)
{
    legalLogits[i] = MathF.Exp(legalLogits[i] - maxLogit);
    expSum += legalLogits[i];
}
```

---

## 3. 温度参数 (temperature) — 控制"分布尖锐度"

### 3.1 公式

```
softmax(z / T)
```

- `T → 0`：分布变尖锐（接近 argmax）
- `T = 1`：标准 softmax
- `T → ∞`：分布变均匀

### 3.2 .NET 类比：数据库加权随机抽样

```csharp
// 数据库 ORDER BY RAND() * weight^exponent
var weights = new[] { 100.0, 50.0, 10.0, 1.0 };
// exponent=1: 按权重比例
// exponent=2: 让高权重更显著（类似低温度）
// exponent=0.5: 加大差异（类似高温度）
```

### 3.3 项目里的应用

**MCTS 选招（`MctsAiService.cs` line 249-264）：**

```csharp
if (temperature > 0.01f && stats.Count > 1)
{
    // Sample proportional to N^(1/temperature)
    var powered = stats.Select(s => MathF.Pow(s.Visits, 1f / temperature)).ToList();
    ...
}
```

| Temperature | 行为 | 用在哪 |
|-------------|------|--------|
| `T = 0` | 选访问次数最多的走法（贪心） | **实战对弈**（要赢）|
| `T = 1` | 按访问次数比例采样 | **自博弈开局**（要多样）|
| `T → ∞` | 等概率随机 | **完全探索**（很少用）|

**AlphaZero 的实际配方：**
- 训练数据生成：前 30 步 `T=1`，之后 `T→0`
- 实战对弈：`T=0`

---

## 4. 硬标签 vs 软标签 — 训练的"目标格式"

### 4.1 直觉

```python
# 硬标签 (hard label)
target = [0, 0, 0, 1, 0, 0, 0]  # "正确答案就是 index 3"
loss = CrossEntropy(logits, target)  # -log(P[3])

# 软标签 (soft label)
target = [0.05, 0.1, 0.05, 0.6, 0.1, 0.05, 0.05]  # "index 3 最可能，但也可能 1 或 4"
loss = -Σ target[i] * log_softmax(logits)[i]
```

**类比：** 考试评分
- 硬标签 = "满分或零分"
- 软标签 = "接近满分也算高分"（教师打分曲线）

### 4.2 为什么软标签更好（AlphaZero 的精髓）

**硬标签训练的问题：** 模型只学到"最佳走法是 X"，没学到"X 比 Y 好多少"。

**软标签训练的优势：** 模型学到完整偏好
- "X 是 60% 可能最佳，Y 是 20% 可能，Z 是 5%"
- 训出来的策略更鲁棒，对抗分布漂移时表现更好

**关键等式（这个最常用到）：**

```python
# 当 target 是合法概率分布（和为 1）时：
KL(target || softmax(logits)) = -(target * log_softmax(logits)).sum()
                                  ↑↑↑
                              这就是 soft cross-entropy
```

### 4.3 项目里的应用

**本项目当前的"半 AlphaZero"：**
- 数据：硬标签 `SelectedMove`（argmax of classical AI）
- Loss：`F.cross_entropy(logits, selected_move)`

**真 AlphaZero 应该是：**
- 数据：软标签 `VisitPolicy[8100]`（MCTS 访问分布）
- Loss：`-(visit_policy * log_softmax(logits)).sum()`

---

## 5. MCTS 访问分布 → 软标签 — 这是 AlphaZero 的核心

### 5.1 怎么算 π(a|s)？

```
对每个合法走法 a：
    π(a|s) = N(s,a)^(1/τ) / Σ_b N(s,b)^(1/τ)
```

其中 N(s,a) 是 MCTS 中走法 a 的访问次数。

**直觉：** "哪些走法被 MCTS 探索得多" = "模型+MCTS 综合认为好的走法"。

### 5.2 为什么用 `N^(1/τ)` 而不是直接 `N`？

```
假设两个走法：
A: 访问 1000 次
B: 访问 100 次
```

| τ 值 | π(A) | π(B) | 含义 |
|------|------|------|------|
| 1.0 (原版) | 0.91 | 0.09 | A 压倒性优势 |
| 0.5 | 0.95 | 0.05 | 差距更夸张 |
| 2.0 | 0.84 | 0.16 | 差距缩小 |

**τ=1 时**：给所有"被 MCTS 认可的走法"以相对公平的权重，避免 0 概率导致梯度消失。

### 5.3 .NET 类比：ElasticSearch BM25 排序后归一化

```csharp
// ES 文档排序后，把分数转成概率
var scores = hits.Select(h => h.Score).ToArray();
var maxScore = scores.Max();
var expScores = scores.Select(s => Math.Exp(s - maxScore)).ToArray();
var sumExp = expScores.Sum();
var probs = expScores.Select(e => e / sumExp).ToArray();
// 这就是 softmax 形式
// MCTS 访问分布的 N^(1/τ) 等价于"对原始 N 套了个幂函数"
```

### 5.4 项目代码位置

`MctsAiService.cs` 已经有访问次数统计（`root.ChildN[actionId]`），但**当前 SelfPlay 只用了 bestMove，没保存完整分布**。这是路线方案 Phase 1 的改造点。

---

## 6. Dirichlet 噪声 — 让 MCTS 探索更充分

### 6.1 为什么需要噪声？

**问题：** 训练时如果总是贪心选访问最多的走法（MCTS 会"自我加强"）：
- 总是 A 赢 → A 访问多 → A 越被选 → A 越被认为好
- **雪球效应，新走法永远没机会被探索**

**解法：** 在根节点注入少量噪声，让所有走法都有概率被访问。

### 6.2 Dirichlet 是什么

**一句话：** Dirichlet(α, α, ..., α) 是在 K 维单纯形（和为 1 的 K 维向量空间）上的均匀先验分布。

**类比：** 多维版的"加权骰子"
- α 大 → 倾向于均匀（各面概率差不多）
- α 小 → 倾向于稀疏（一两个面占大头）

### 6.3 在 MCTS 里怎么用

```csharp
// MctsAiService.cs line 218-228
private static void AddDirichletNoise(MctsNode root)
{
    var noise = SampleDirichlet(0.3f, root.LegalActionIds.Length);  // α=0.3
    for (var i = 0; i < root.LegalActionIds.Length; i++)
    {
        var actionId = root.LegalActionIds[i];
        root.ChildP![actionId] = (1 - 0.25f) * root.ChildP[actionId] + 0.25f * noise[i];
        //                                  ↑↑↑                   ↑↑↑
        //                              保留 NN 的先验 (75%)    混入 Dirichlet (25%)
    }
}
```

| 参数 | 值 | 含义 |
|------|-----|------|
| α | 0.3 | 噪声浓度（围棋用 0.03，象棋用 0.3，因为分支因子更小）|
| ε | 0.25 | 噪声占先验的比例（其余 75% 保留 NN 输出）|

---

## 7. Value Head 的"视角" — 永远是当前行棋方

### 7.1 两种视角

```
Red perspective:
    红胜 = +1, 黑胜 = -1, 和棋 = 0

Current player perspective:
    当前行棋方赢 = +1, 当前行棋方输 = -1
```

**第二种更适合神经网络**，因为模型每次预测时不需要"先想一下我是不是红方"。

### 7.2 转换公式

```python
# 训练数据构造时
value_target = game_result * side_to_move
# 红方行棋 + 红方赢 → +1 * 1 = +1 ✅
# 黑方行棋 + 红方赢 → +1 * -1 = -1 ✅（当前玩家黑方会输）
```

### 7.3 项目代码位置

`XiangqiNeuralAiService.cs` 已经处理了 14 平面（legacy）和 16 平面（V5+）的视角切换：

```csharp
// MctsAiService.cs line 111-113
value = _neural.IsV5Model
    ? node.CachedValue                              // V5 已经是当前玩家视角
    : (node.Side == Side.Red ? node.CachedValue : -node.CachedValue);  // Legacy 需要翻转
```

---

## 8. 训练 vs 推理的"分布漂移" — 最容易踩的坑

### 8.1 问题

**训练时：** 模型看到的是训练数据里的局面分布
**推理时：** 模型看到的局面是由**模型自己的选择**产生的

**结果：** 训练数据分布 ≠ 推理时实际碰到的分布，模型可能在某些局面"没见过"。

### 8.2 .NET 类比

测试代码用 mock 数据，但生产环境是真实数据。Mock 越简单，prod 越偏离。

### 8.3 怎么缓解

| 方法 | 说明 |
|------|------|
| 数据增强 | 本项目已有水平翻转，样本量翻倍 |
| 自我对弈 | AlphaZero 核心：用**模型自己产生的分布**作为训练数据（闭环）|
| Dropout | 训练时随机屏蔽特征，强制模型不依赖特定输入 |
| Weight Decay | 限制模型参数大小，避免对训练集过拟合 |

**关键：** Self-Play 是 AlphaZero 解决分布漂移的根本方法——**训练数据和推理数据从同一个分布采样**。

---

## 9. 样本/参数比 — 为什么 V7 还不够

### 9.1 经验法则

| 任务 | 最低样本/参数比 |
|------|---------------|
| 简单分类（MNIST）| 10:1 |
| 复杂分类（ImageNet）| 1:1 ~ 10:1 |
| **棋类（动作空间大）** | **0.1:1 ~ 1:1** |

### 9.2 V7 的现状

```
262K 样本 / 6.32M 参数 = 0.04:1
```

**远低于经验阈值**，所以 val_top10 卡在 24-34%。

### 9.3 .NET 类比

```
你见过 1000 个 bug → 写 1000 行 if/else 能 cover 住
但 1000 个 bug → 写 1 万行 if/else → 多余代码增加维护成本，反而盖不住新 bug
```

**解决方案不是堆更多代码，是把已有代码做得更通用** —— 这就是为什么 NN 模型需要正则化（Dropout）和数据增强。

---

## 10. Iteration Loop — 自举的"持续集成"

### 10.1 AlphaZero 的核心循环

```
┌──────────────────────────────────────────────────┐
│  ┌────────────┐                                  │
│  │ 当前最佳NN │ → self-play 产生 π 软标签数据       │
│  └──────┬─────┘                                  │
│         ↓                                        │
│  ┌────────────┐                                  │
│  │ 训练新NN   │ ← 上面的 π 数据                    │
│  └──────┬─────┘                                  │
│         ↓                                        │
│  ┌────────────┐                                  │
│  │ 新NN vs 旧NN │ ← 打 50 局                      │
│  └──────┬─────┘                                  │
│         ↓                                        │
│  胜率 > 55%? ──Yes──→ 替换为新NN，回到循环顶部      │
│         │                                        │
│         No                                       │
│         ↓                                        │
│  保留旧NN，再生成数据/再训练                        │
└──────────────────────────────────────────────────┘
```

### 10.2 .NET 类比：A/B 测试 + 灰度发布

```csharp
if (newModel.ConversionRate > oldModel * 1.05)  // 5% 提升
{
    LoadBalancer.SetPrimary(newModel);  // 全量上线
}
else
{
    LoadBalancer.SetPrimary(oldModel);  // 保留旧版
    // 收集更多日志，下次再试
}
```

### 10.3 为什么这样能突破"棋力天花板"？

**Self-Play 的本质：用模型自己生成训练数据。**

| 轮次 | 模型棋力 | 训练数据质量 |
|------|---------|------------|
| 0 (随机) | 0 | 一塌糊涂 |
| 1 | 弱 | 一般（基于随机数据训练）|
| 5 | 中 | 较好（基于有结构数据训练）|
| 20 | 强 | 高质量（模型 + MCTS 接近完美）|

**关键：** MCTS 在弱模型基础上也能产生"不差"的访问分布（因为 MCTS 用搜索弥补了模型弱点），所以每一轮的"数据质量"始终比"模型本身的预测"略好。

---

## 11. Dropout / Weight Decay — 防止过拟合的"安全阀"

### 11.1 Dropout

```python
# 训练时随机把 30% 的输出置零
x = F.dropout(x, p=0.3, training=True)

# 推理时不 dropout
x = F.dropout(x, p=0.3, training=False)
```

**直觉：** 每次只用 70% 的神经元工作，迫使网络不依赖少数特征。

**类比：** .NET 里"在测试中故意 disable 一些 service"——逼系统走 fallback 路径。

### 11.2 Weight Decay

```python
# 损失函数加一项：惩罚大的权重
loss = cross_entropy_loss + 0.01 * sum(w**2 for w in model.parameters())
```

**直觉：** 偏好"小而精"的权重组合，避免模型学到尖锐的极端值。

**类比：** 数据库范式化——把"一表存所有字段"拆成"多表关联"，避免冗余。

---

## 12. ONNX 跨语言部署 — .NET 工程师的主场

### 12.1 你已经会的

```csharp
// C# 端 ONNX Runtime 推理（XiangqiNeuralAiService.cs）
using var session = new InferenceSession(modelPath);
var input = new DenseTensor<float>(data, new[] { 1, 16, 10, 9 });
var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor("input", input) };
using var results = session.Run(inputs);
var output = results.First().AsTensor<float>();
```

### 12.2 关键约束

| 维度 | C# ONNX Runtime | PyTorch |
|------|----------------|---------|
| 输入名称 | "input" (字符串) | 任意 tensor |
| 输入形状 | [batch, ...] | 同 |
| 输入布局 | **NCHW** (PyTorch 标准) | NCHW |
| 数据类型 | float32 | float32 |
| 输出名称 | "policy_logits", "value_pred" | 任意 |

### 12.3 ⚠️ 常见坑

**1. 输入布局不对齐（已在项目文档中记录为 Problem #4）**

```
C# BoardEncoder 输出: flat[(row * 9 + col) * 14 + plane]   (square-major)
PyTorch CNN 期望:    tensor[plane, row, col]               (plane-major)
```

**2. 16 平面 vs 14 平面模型版本兼容**

```csharp
// XiangqiNeuralAiService.cs 已经处理
if (_neural.IsV5Model)
{
    // 写两个 side-to-move 平面
    encoding[14] = side == Side.Red ? 1f : 0f;
    encoding[15] = side == Side.Black ? 1f : 0f;
}
```

**3. ONNX 导出时 dynamo vs legacy**

```python
# torch 2.12+ 默认 dynamo，但可能丢权重
torch.onnx.export(model, dummy_input, "model.onnx", dynamo=False)  # ← 必须 False
```

---

## 13. 实战：跑一遍 V7 的训练

### 13.1 命令回顾

```bash
# 1. 数据生成（多机并行）
bash run_parallel_selfplay.sh

# 2. 训练
python train_v7_combined.py \
    --input data/selfplay/train_combined.jsonl \
    --output artifacts/cnn_policy_value.pt \
    --epochs 50 --batch-size 256 \
    --channels 32 --res-blocks 3 \
    --lr 3e-4 --weight-decay 1e-2 \
    --policy-dropout 0.3 --value-dropout 0.3

# 3. 导出 ONNX
python export_cnn_onnx.py \
    --input artifacts/cnn_policy_value.best.pt \
    --output artifacts/cnn_policy_value.onnx

# 4. WPF 自动复制（csproj 里 <Content> 标签已配）
dotnet build ChineseChess/ChineseChess.csproj
```

### 13.2 跑训练时该看什么？

```
每行末尾关注：
  train_loss     ← 训练集损失（要下降）
  val_loss       ← 验证集损失（要下降或平稳）  
  val_top10      ← Top-10 命中率（要提升或平稳）
  lr             ← 学习率（scheduler 调度）

判断异常：
  - train_loss ↓ 但 val_loss ↑ → 过拟合 → 加 dropout / 减少模型大小
  - val_loss 长期不动 → 学习率太低 / 模型卡在局部最优
  - val_top10 = 0% 且 train_loss 也不动 → 数据管线挂了（看 bug log）
```

---

## 14. 动手实验清单

按这个顺序做，能在 4-6 小时内把上面的概念全部"肌肉记忆"：

### 实验 1：理解 softmax 的温度
```python
import torch
import torch.nn.functional as F
logits = torch.tensor([1.0, 2.0, 3.0])
for t in [0.5, 1.0, 2.0, 5.0]:
    probs = F.softmax(logits / t, dim=-1)
    print(f"T={t}: {probs.tolist()}")
```
观察：T 越小分布越尖锐。

### 实验 2：理解 KL 散度
```python
import torch.nn.functional as F
hard_target = torch.tensor([0, 0, 1])          # one-hot
soft_target = torch.tensor([0.1, 0.2, 0.7])    # 软分布
logits = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)

loss_hard = F.cross_entropy(logits, hard_target.argmax())
loss_soft = -(soft_target * F.log_softmax(logits, dim=-1)).sum()
print(f"Hard loss: {loss_hard.item():.3f}")
print(f"Soft loss: {loss_soft.item():.3f}")
```

### 实验 3：看一遍 V7 训练日志
```bash
cat artifacts/training_v7.log | head -30
```
识别 epoch / train_loss / val_loss / val_top10 等字段，对照上面的 schema。

### 实验 4：跑 50 局 self-play 感受速度
```bash
dotnet run --project ChineseChess/ChineseChess.SelfPlay -- --games 50 --out data/test.jsonl
```
看 1 局平均多少秒，估算大规模数据生成时间。

### 实验 5：本地用 ONNX 模型跑一局
```bash
dotnet run --project ChineseChess/AiMatchRunner -- --games 2
```
看 MCTS+NN 选招的实际速度。

---

## 15. 推荐学习资源

按"针对本项目"的程度排序：

| 资源 | 为什么看 |
|------|---------|
| [`Learning/TUTORIAL/README.md`](./TUTORIAL/README.md) | 项目自己的 18 章完整教程 |
| [`docs/DEV_LOG.md`](../../docs/DEV_LOG.md) | 项目开发日志，看真实问题的诊断思路 |
| [AlphaZero 论文（mastering chess and shogi）](https://arxiv.org/abs/1712.01815) | 所有设计选择的源头 |
| PyTorch 官方 60 分钟入门 | 如果对 torch tensor 完全陌生 |
| [fast.ai Practical Deep Learning](https://course.fast.ai/) | 实战导向，理论少 |

---

## 16. 速查表

### 16.1 训练 loss 对照表

| 现象 | 诊断 | 行动 |
|------|------|------|
| `train_loss ↓ val_loss ↓` | 正常 | 继续训练 |
| `train_loss ↓ val_loss ↑` | 过拟合 | 加 dropout / weight_decay / 减少模型 |
| `train_loss → val_loss →` | 收敛 / 学习率太低 | 调整 lr 或停止 |
| `train_loss NaN` | 数值不稳定 | 减 lr / 梯度裁剪 / 检查数据 |

### 16.2 关键超参数

| 参数 | 范围 | 本项目当前 |
|------|------|----------|
| Learning rate | 1e-5 ~ 1e-3 | 3e-4 |
| Batch size | 32 ~ 512 | 256 |
| Weight decay | 1e-4 ~ 1e-2 | 1e-2 |
| Dropout | 0.1 ~ 0.5 | 0.3 |
| Epochs | 10 ~ 100 | 50 |
| MCTS sims | 50 ~ 2000 | 800 (实战), 200 (self-play) |
| PUCT c | 1.0 ~ 3.0 | 1.5 |
| Dirichlet α | 0.03 (围棋) / 0.3 (象棋) | 0.3 |

### 16.3 张量形状速查

```
C# BoardEncoder 输出:    float[1260]      (10 * 9 * 14, square-major)
CNN 输入（PyTorch）:      [1, 16, 10, 9]   (NCHW, plane-major)
CNN 输出（policy）:       [1, 8100]        (action logits)
CNN 输出（value）:        [1]              (scalar, [-1, +1])
```

---

## 17. 一句话总结

> **AlphaZero 的核心不是复杂模型，是"用 MCTS 把模型的认知蒸馏成软标签，再用软标签训练更强的模型"的闭环。**
>
> 你作为 .NET 工程师，最熟悉的不是 ML 数学，而是**系统设计**——关注数据流、关注接口兼容、关注版本管理、关注 iteration 节奏。这是你的优势。

跑一遍上面的实验清单，把概念落地，然后再读 [`docs/ALPHAZERO_ROADMAP.md`](../../docs/ALPHAZERO_ROADMAP.md)，整个项目就在你脑子里了。