# TT实现、正确性与新旧版本比较

本次修改对应[2026-11-24开发日志](devlog/2026-11-24.md)。完整基线、尝试和比赛证据保存在工作区根`tmp/tt-review-20261124/`；尚未完成的对局不能当作棋力提升结论。

## 原实现的已复现问题

| 问题 | 可复现现象 | 处理 |
|---|---|---|
| 满容量即整表Clear | 满表更新已有key，也丢掉不相关记录 | 固定容量四路桶，只替换局部低价值条目 |
| 命中一律复制record | 普通分数5000次命中分配200000字节 | 普通分数直接返回不可变Entry；只有将杀距离换算改变值时复制 |
| 同深度界限覆盖精确值 | Exact被Lower覆盖，较强Lower/Upper被较弱界限覆盖 | 深度优先；同深度Exact优先，同类界限保留更强者 |
| 忽略重复将军历史 | 同棋盘受禁着后应得0，却截断返回旧10000分 | 分数同时匹配位置、被将历史集合与根AI方 |
| 根迭代未使用上一轮TT走法 | 更深迭代仍按初始根顺序搜索 | 存完整根PV，下一轮按TT走法排序 |
| 每步清除所有TT分数 | 上一步算过的可靠变化无法复用 | 上述签名与将杀距离校正后，跨步保留，按age参与替换 |

## 表与签名

`TranspositionTable`默认最多250000项，每桶最多4项。桶索引相同不算命中，必须比较完整64位位置hash。不同历史的同位置条目可提供走法排序提示，但不能用于分值截断；排序仍在当前合法走法列表上完成，不直接执行旧Move对象。

分数命中还要求足够深度及正确界限：Exact直接可用，Lower达到beta才截断，Upper不超过alpha才截断。将杀分数存成相对该局面的距离，取出时恢复为当前根距离。显式`Clear()`让旧generation全部失效；`NewSearch()`保留有效条目，只增加替换年龄。

根采样模式可以选择接近最佳的其他着法，但根TT必须保存真实最大化分值及其PV，不能把采样动作的较低分写成Exact。未完成的深度迭代不写入完整根结果。

### 为什么只记录历史被将位置

当前规则引擎只在候选动作给对手将军时，检查后继位置是否出现在历史集合。因此能触发禁着的历史目标必然是“当时行棋方正被将”的位置；安静历史不可能与同棋盘、同行棋方的被将目标相同。

`SearchHistoryContext`保存这些被将位置的集合指纹。重复访问同一位置不会重复翻转指纹；进入搜索分支时加入，退出时只移除本层新增项。吃子使棋盘总子数永久减少，所以吃子以前的位置不能再现，可以丢弃此前集合。既保护禁着相关分数，又允许不同安静走子顺序的转置正常复用。

指纹是与Zobrist同类的概率签名，不宣称数学上绝无碰撞。当前集合不等价于完整棋规历史：如果将来把三次重复和棋、无进展计数等加入搜索裁判，需要重新扩展签名。

同一Search实例的评价器/权重必须固定；产品切换模型会重建引擎。TT不跨模型版本共享。根AI方也纳入签名，因为传统评价器有与AI方相关的将军奖惩。

## 复测入口

从仓库根执行，`<tmp>`指工作区根临时目录。先分别准备同协议Worker运行目录；双方复制相同AiMatchRunner、Neural、ORT依赖，只把基线目录Core替换为修改前冻结DLL。Worker握手记录实际加载的hash，比较程序拒绝混用不同模型或不同协议程序集。

```powershell
# 同评价器、同模型的新旧TT对弈。输出目录必须不存在。
python tools/tt/compare.py --baseline <baseline-worker> --candidate <candidate-worker> `
  --model <frozen-value.onnx> --openings <frozen-openings.jsonl> `
  --output <tmp/new-comparison> --engine nnue --games 40 --budget-ms 1200

# 亦支持传统评价器；不可把不同评价器的胜负差归因给TT。
# --engine classic

# 全部结束后独立逐手重放
python tools/tt/audit.py <tmp/new-comparison>

# 单独检查固定深度开局，耗时和节点仅作机制证据
python tools/tt/compare.py --baseline <baseline-worker> --candidate <candidate-worker> `
  --model <frozen-value.onnx> --openings <frozen-openings.jsonl> `
  --output <tmp/new-depth-probes> --engine nnue --games 8 --budget-ms 10000 --benchmark-depth 3
```

协议每局重建双方引擎；局内允许各自TT按实现保留。双方时间均包含同步ChooseMove和GC开销，进程通信与棋谱同步在时钟外。双方统一禁用tiered compilation。基线规则验证双方每步合法性和终局；三次重复及300ply上限对称应用。

`TtStores`是Store尝试数，不保证都成功替换；`TtScoreHits`是实际分数截断数。更多命中、更深搜索或更少分配都不能单独替代胜负结果。独立审计另给按开局对分组的bootstrap区间，表达这组开局样本的不确定性，不是人类Elo。
