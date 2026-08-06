"""
任务 3：因子评价
计算分层收益、IC、Rank_IC、IR、ICIR、Rank_IR、Rank_ICIR 等指标。
"""
import pandas as pd
import numpy as np
from pathlib import Path

# ==================== 路径配置 ====================
BASE_DIR = Path(__file__).resolve().parent.parent
ADJFACTOR_PATH = BASE_DIR / "assignRequirements" / "adjfactor.pkl"
DAILY_DIR = BASE_DIR / "output" / "daily"
FACTORS_DIR = BASE_DIR / "output" / "factors"
EVAL_DIR = BASE_DIR / "output" / "evaluation"

FACTOR_NAMES = [
    "factor_turnover_std",
    "factor_momentum_5d",
    "factor_volatility_20d",
    "factor_volume_ratio",
]
FACTOR_LABELS = {
    "factor_turnover_std": "因子1: 成交额标准差",
    "factor_momentum_5d": "因子2: 5日动量",
    "factor_volatility_20d": "因子3: 20日波动率",
    "factor_volume_ratio": "因子4: 成交量比率",
}


def compute_next_day_return(close, adjfactor):
    """计算次日收益率（复权后）"""
    adj_close = close * adjfactor
    return adj_close.shift(-1) / adj_close - 1


def compute_ic_series(factor_df, next_ret):
    """
    计算 IC 序列（Pearson 相关系数）
    每日因子值与次日收益率的截面相关系数
    """
    ic_values = {}
    for date in factor_df.index[:-1]:  # 最后一天没有次日收益率
        fv = factor_df.loc[date]
        nr = next_ret.loc[date]
        common = fv.dropna().index.intersection(nr.dropna().index)
        if len(common) < 30:  # 至少 30 只股票
            ic_values[date] = np.nan
        else:
            ic_values[date] = fv[common].corr(nr[common], method="pearson")
    return pd.Series(ic_values, name="IC")


def compute_rank_ic_series(factor_df, next_ret):
    """
    计算 Rank_IC 序列（Spearman 秩相关系数）
    """
    ic_values = {}
    for date in factor_df.index[:-1]:
        fv = factor_df.loc[date]
        nr = next_ret.loc[date]
        common = fv.dropna().index.intersection(nr.dropna().index)
        if len(common) < 30:
            ic_values[date] = np.nan
        else:
            ic_values[date] = fv[common].corr(nr[common], method="spearman")
    return pd.Series(ic_values, name="Rank_IC")


def compute_summary_metrics(ic_series, rank_ic_series):
    """计算汇总指标"""
    ic_mean = ic_series.mean()
    ic_std = ic_series.std()
    rank_ic_mean = rank_ic_series.mean()
    rank_ic_std = rank_ic_series.std()

    return {
        "IC_mean": ic_mean,
        "IC_std": ic_std,
        "IR": ic_mean / ic_std if ic_std != 0 else np.nan,
        "ICIR": ic_mean / ic_std if ic_std != 0 else np.nan,
        "Rank_IC_mean": rank_ic_mean,
        "Rank_IC_std": rank_ic_std,
        "Rank_IR": rank_ic_mean / rank_ic_std if rank_ic_std != 0 else np.nan,
        "Rank_ICIR": rank_ic_mean / rank_ic_std if rank_ic_std != 0 else np.nan,
        "IC_win_rate": (ic_series > 0).mean(),
        "Rank_IC_win_rate": (rank_ic_series > 0).mean(),
    }


def layer_analysis(factor_df, next_ret, n_groups=5):
    """
    分层分析：每日按因子值排序，分为 n_groups 组，
    计算每组等权次日平均收益率。
    返回 DataFrame（日期 × 分组）。
    """
    group_returns = {}

    for date in factor_df.index[:-1]:
        fv = factor_df.loc[date]
        nr = next_ret.loc[date]
        common = fv.dropna().index.intersection(nr.dropna().index)
        if len(common) < n_groups * 5:
            continue

        try:
            groups = pd.qcut(
                fv[common], n_groups, labels=False, duplicates="drop"
            )
            grp_ret = nr[common].groupby(groups).mean()
            group_returns[date] = grp_ret
        except Exception:
            continue

    return pd.DataFrame(group_returns).T


def main():
    print("任务 3：因子评价")
    print("=" * 50)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # 加载数据
    print("加载数据...")
    close = pd.read_parquet(DAILY_DIR / "close.parquet")
    adjfactor = pd.read_pickle(ADJFACTOR_PATH)
    adjfactor = adjfactor.ffill().bfill()

    print(f"  日频收盘价形状: {close.shape}")
    print(f"  复权因子形状: {adjfactor.shape}")

    # 计算次日收益率
    print("计算次日收益率...")
    next_ret = compute_next_day_return(close, adjfactor)
    print(f"  次日收益率形状: {next_ret.shape}")

    # 加载因子数据
    factors = {}
    for name in FACTOR_NAMES:
        path = FACTORS_DIR / f"{name}.parquet"
        if path.exists():
            factors[name] = pd.read_parquet(path)
            print(f"  加载 {name}: {factors[name].shape}")
        else:
            print(f"  警告: {name} 不存在，跳过")

    if not factors:
        print("错误: 没有找到因子数据，请先运行 task2_factors.py")
        return

    # 评价每个因子
    all_ic_series = {}
    all_rank_ic_series = {}
    all_layering = {}
    all_summaries = {}

    for name, factor_df in factors.items():
        label = FACTOR_LABELS.get(name, name)
        print(f"\n--- {label} ---")

        # IC 和 Rank IC
        print("  计算 IC 和 Rank IC...")
        ic_s = compute_ic_series(factor_df, next_ret)
        rank_ic_s = compute_rank_ic_series(factor_df, next_ret)

        all_ic_series[name] = ic_s
        all_rank_ic_series[name] = rank_ic_s

        print(f"    IC 均值: {ic_s.mean():.6f}, IC 标准差: {ic_s.std():.6f}")
        print(f"    Rank IC 均值: {rank_ic_s.mean():.6f}, "
              f"Rank IC 标准差: {rank_ic_s.std():.6f}")

        # 汇总指标
        summary = compute_summary_metrics(ic_s, rank_ic_s)
        all_summaries[name] = summary

        print(f"    IR: {summary['IR']:.4f}, ICIR: {summary['ICIR']:.4f}")
        print(f"    Rank_IR: {summary['Rank_IR']:.4f}, "
              f"Rank_ICIR: {summary['Rank_ICIR']:.4f}")
        print(f"    IC 胜率: {summary['IC_win_rate']:.2%}, "
              f"Rank IC 胜率: {summary['Rank_IC_win_rate']:.2%}")

        # 分层分析
        print("  计算分层收益...")
        layering = layer_analysis(factor_df, next_ret)
        all_layering[name] = layering
        print(f"    分层结果形状: {layering.shape}")

        if layering.shape[0] > 0:
            # 累积收益
            cum_ret = (1 + layering).cumprod()
            print(f"    各组最终累积收益: {cum_ret.iloc[-1].tolist()}")

    # 保存结果
    print("\n保存结果...")

    # 汇总指标表
    summary_df = pd.DataFrame(all_summaries).T
    summary_df.index.name = "factor"
    summary_df.to_csv(EVAL_DIR / "evaluation_summary.csv")
    print(f"  已保存: {EVAL_DIR / 'evaluation_summary.csv'}")

    # IC 序列
    ic_df = pd.DataFrame(all_ic_series)
    ic_df.to_csv(EVAL_DIR / "ic_series.csv")
    print(f"  已保存: {EVAL_DIR / 'ic_series.csv'}")

    # Rank IC 序列
    rank_ic_df = pd.DataFrame(all_rank_ic_series)
    rank_ic_df.to_csv(EVAL_DIR / "rank_ic_series.csv")
    print(f"  已保存: {EVAL_DIR / 'rank_ic_series.csv'}")

    # 分层收益
    for name, layering in all_layering.items():
        layering.to_csv(EVAL_DIR / f"layering_{name}.csv")
    print(f"  已保存分层收益数据")

    # 打印汇总表
    print("\n" + "=" * 60)
    print("因子评价汇总表")
    print("=" * 60)
    print(summary_df.to_string())

    print("\n任务 3 完成！")


if __name__ == "__main__":
    main()