# KuaiLive 直播推荐离线回放

从历史点击日志重建某一时刻的可推荐直播间，在同一候选资格与时间切分下对照滚动热门、主播历史偏好、主播 ItemCF 和潜因子重排。实验输出召回指标、失败分层、冷启动切片和本机耗时。

**主实验**使用官方全量房间与点击日志构建回放，在 24,000 条留出查询上，Recall@20 从 **8.35%** 提高到 **12.55%**。见 [实验报告](results/REPORT.md) 与 [机器可读指标](results/official-v1.json)。

![留出集 Recall@20 和失败分布](results/heldout.png)

## 可复现运行

需要 Python 3.11 或更新版本。数据使用 [KuaiLive v1 官方发布](https://doi.org/10.5281/zenodo.16565801) 的 `room.csv` 和 `click.csv`。官方数据采用 CC BY 4.0，字段释义见 [数据字典](https://imgkkk574.github.io/KuaiLive/detailed_statistics.html)，背景见 [论文](https://arxiv.org/abs/2508.05633)。仓库保存代码与聚合结果。

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --archive 'E:\data\kuailive\KuaiLive.zip' --out results/reproduced.json
```

已经解出两张完整 CSV 时，可以改用 `--data-dir` 指向文件目录。输入 ZIP 的 MD5 或 CSV 的 SHA-256 会写入输出。默认评估上限为 8,000 个验证查询和 24,000 个测试查询。参数 `--validation-queries 0 --test-queries 0` 使用两个分段的全部查询，计算耗时也随查询量增加。

补充实验可以直接复跑以下配置。

```powershell
python experiment.py --archive 'E:\data\kuailive\KuaiLive.zip' --window-minutes 30 --seed 123 --validation-queries 16000 --test-queries 60000 --out results/sensitivity-reproduced.json
```

## 实验先后顺序

```mermaid
flowchart LR
    A["房间生命周期"] --> C["按时间维护在播房间"]
    B["点击日志"] --> D["按全局时间切分"]
    D --> E["训练段拟合 ItemCF / SVD"]
    D --> F["按早到晚回放历史点击"]
    C --> G["只给在播房间打分"]
    F --> G
    E --> G
    G --> H["验证集选方案"]
    H --> I["测试集指标、分组与失败定位"]
```

1. DuckDB 合并同一场直播重叠或相接的有效区间，隔离同一场关联多个主播的冲突行，并通过 ASOF JOIN 判断点击发生时的生命周期状态。Python 维护开播与下播事件队列，逐批与独立的区间直接过滤核对。
2. 按点击时间约 70/15/15 划分训练、验证、测试。同一毫秒的记录留在同一分段。每条清洗后的点击视作一个近似查询，抽样以固定种子在分段内均匀、无放回完成。一个用户在同一毫秒的多条点击按日志记录分别评估。
3. 房间使用 `start <= t < end`，计数使用 `t - 60min <= click_time < t`。查询时，当前毫秒的点击尚未进入行为历史。ItemCF 和 SVD 只在训练段拟合，滚动热门和用户历史在回放中随已发生的事件更新。
4. 热门按窗口点击数排序，同分按房间 ID 排。主播偏好用最近 20 次有效点击，按近因衰减加分。主播 ItemCF 从训练段 30 分钟内的相邻点击建双向图，按点击频次归一化，再取每个主播的前 24 个邻居。
5. 混合召回叠加热门、历史和 ItemCF。以热门前 50 与有偏好加分的在播房间为候选补集，计算最终前 50。潜因子用稀疏用户×主播隐式交互矩阵训练 32 维截断 SVD，在相同的混合前 50 内融合潜因子名次。未知用户沿用混合顺序，未知主播维持原位。
6. 用验证集的可用目标 NDCG@20 从个性化方案中选一个。测试报告该方案对热门的主比较，同时报告混合与潜因子在同一前 50 下的重排对照。配对差值区间按用户聚类 bootstrap。

## 怎样读结果

- 以日志里的单一点击为目标，Recall@K 等于命中率。NDCG@K 对靠前的命中权重更高。“全查询”把不可用目标计作未命中，“可用目标”以通过生命周期与主播检查的查询为分母。
- 失败计数区别目标不可用、可用但未进前 50、已进前 50 但位于第 21–50 名，以及进入前 20。
- 耗时是当前查询的热门和列出的重排计算。它排除输入读取、训练、事件推进、过滤复算与指标汇总，也依赖本机环境及候选规模。
- 原系统曝光和用点击时刻近似查询都会影响解释。结果反映历史日志回放表现，无法由此估计线上 CTR 提升。

## 文件

- `experiment.py` 读取和校验数据、切分、执行评估并输出 JSON。
- `replay.py` 动态候选池、窗口计数、主播偏好与 ItemCF。
- `latent.py` 稀疏隐式反馈与固定候选重排。
- `test_replay.py` 可独立运行的口径和边界测试。
- `plot_results.py` 用 Matplotlib 从聚合结果复画图表。安装 `matplotlib` 后运行 `python plot_results.py results/official-v1.json results/heldout.png`。
- [复做路线](REBUILD.md) 把工程分成六项独立验收的练习。
