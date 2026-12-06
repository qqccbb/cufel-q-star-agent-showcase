# Agent 框架与研究流程

## 课程 Agent 的三个同步方法

1. prepare_daily：在盘前数据截止时间内读取授权资源，构建股票池、候选排序、风险预算和 Plan。新闻实验只使用前一自然日及更早的标题。
2. initialize_execution：读取开盘账户权益、现金、持仓及整手购买能力，把盘前 Plan 转为可执行目标。
3. on_market_update：每五分钟检查最新行情、当前账户、T+1 可卖数量、方向许可和上一轮反馈；满足规则才提交完整目标权重，否则 HOLD。

agent.py 展示上述课程接口的实际实现。helpers.py、regime.py、news_api.py、模型参数文件是各策略自己的本地依赖。仓库没有复制 arena_sdk 或平台内部包。

## 研究回放

research/replay.py 负责跨日读取课程行情并驱动 SDK 仿真；research/analyze_backtest.py 从 daily.csv 与 trades.csv 计算扣费后收益、年化夏普率、日收盘 MDD、换手和费用。训练模型与 Agent 执行器是不同阶段；历史区间的表现不能推断未来收益。

## 代码阅读顺序

建议先读 agents/fixed30/agent.py 的三方法，再看同目录 helpers.py 的选股与仓位规则；接着看 agents/news_catalyst/news_api.py 的文本审核边界，以及 Qlib/FinRL 两个改编版的模型推断模块。