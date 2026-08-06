# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

使用中文回答用户的问题。

## 项目概述

这是一个量化金融作业项目，需要基于 A 股逐笔成交数据完成因子构建、因子评价和策略回测。

## 数据说明

### 复权因子
- 文件：`assignRequirements/adjfactor.pkl`（pandas DataFrame，5 行 × 300 列）
- 索引为日期（2025-04-01 起），列为股票代码（如 600705.SH），值为后复权因子
- 用途：对价格进行复权修正，消除分红配股等事件对股价连续性的影响

### 逐笔成交数据
- 路径：`assignRequirements/data/TRADE/{YYYYMMDD}/{股票代码}.csv`
- 时间范围：2025-04-01 至 2026-06-30（约 302 个交易日）
- 股票数量：300 只（股票代码已做混淆处理，非真实代码）
- 字段说明：

| 字段名 | 含义 | 数据类型 | 备注 |
|--------|------|----------|------|
| Time | 成交时间 | int | 格式 HHMMSSmmm，如 92500000 表示 9:25:00.000 |
| Price | 成交价格 | int | 原始价格 × 100，使用时需除以 100 |
| Volume | 成交量 | int | 单位：股 |
| BSFlag | 买卖标志 | int | 0=主买成交，1=主卖成交，2=集合竞价成交 |

### 交易时段（北京时间）
- **开盘集合竞价**：9:15:00 – 9:25:00（统一价格成交）
- **连续竞价（上午）**：9:30:00 – 11:30:00
- **连续竞价（下午）**：13:00:00 – 14:57:00
- **尾盘集合竞价**：14:57:00 – 14:59:59（统一价格成交）

### BSFlag 判定规则
- BuyOrderID 和 SellOrderID 在同一股票同一日内严格递增
- ID 更大的一方为主动单：若 BuyOrderID > SellOrderID，则为主动买单（BSFlag=0），反之为主动卖单（BSFlag=1）

## 作业任务

### 任务 1：降采样
将逐笔成交数据降采样为日频和分钟频数据，包含以下指标：
- 开盘价、最高价、最低价、收盘价（OHLC）
- 成交量、成交笔数、成交额
- 主买量、主卖量、主买额、主卖额

**输出格式**：日频每个字段一张表，分钟频每个字段一个文件夹（文件夹内每日一张表）。

**关键规则**：
- 开盘价 = 第一笔成交价格，收盘价 = 最后一笔成交价格
- 日频价格缺失 → 用前一日收盘价填充
- 分钟频价格缺失（连续竞价阶段）→ 用前一分钟收盘价填充
- 成交额 = Price × Volume（注意 Price 需除以 100）

### 任务 2：因子构建
- 示例因子：`[1, 5, 10, 20]` 日成交额均值的标准差的对数
- 需额外构建 1~3 个因子

### 任务 3：因子评价
- 因子分层效果分析
- 计算指标：IC、IR、ICIR、Rank_IC、Rank_IR、Rank_ICIR

### 任务 4：策略回测（拓展）
- 初始资金：1000 万（1kW = 10,000,000）
- 信号生成：每日用各因子值与次日收益率计算的 IC 对因子加权
- 选股：选取最优 10 只，等权或加权构建组合
- 调仓方式 1：收盘价调仓（卖出手续费万 5，买入手续费不计）
- 调仓方式 2：次日开盘价调仓
- 分析指标：净值收益曲线、波动率、最大回撤、夏普比率
- 需讨论：使用当日 IC 加权产生信号的问题及改进方法

### 任务 5：LSTM 预测（拓展）
- 基于降采样后的分钟线数据，设计端到端 LSTM 神经网络
- 预测下一个分钟股价的涨跌方向

## 常用命令

```bash
# 查看复权因子数据
python3 -c "import pandas as pd; df = pd.read_pickle('assignRequirements/adjfactor.pkl'); print(df.head()); print(df.shape)"

# 查看单日逐笔成交数据
python3 -c "import pandas as pd; df = pd.read_csv('assignRequirements/data/TRADE/20250618/600705.csv'); print(df.head()); print(df.info())"

# 统计某日股票数量
ls assignRequirements/data/TRADE/20250618/ | wc -l

# 统计所有交易日数量
ls assignRequirements/data/TRADE/ | wc -l
```

## 技术栈

- **Python 3** + **pandas**（数据处理核心）
- **NumPy**（数值计算）
- 深度学习框架（如 PyTorch/TensorFlow）用于 LSTM 建模
- 数据存储：CSV 格式逐笔数据，Pickle 格式复权因子

## 注意事项

- Price 字段在 CSV 中为整数（原始价格 × 100），计算金额时需除以 100
- 股票代码已做混淆处理，不代表真实股票
- 集合竞价阶段（BSFlag=2）的时间与价格处理需特殊对待
- 分钟频降采样需注意区分连续竞价时段和集合竞价时段