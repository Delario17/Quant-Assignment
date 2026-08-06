"""
任务 2：因子构建
基于日频数据构建 4 个因子。
"""
import pandas as pd
import numpy as np
from pathlib import Path

# ==================== 路径配置 ====================
BASE_DIR = Path(__file__).resolve().parent.parent
ADJFACTOR_PATH = BASE_DIR / "assignRequirements" / "adjfactor.pkl"
DAILY_DIR = BASE_DIR / "output" / "daily"
FACTORS_DIR = BASE_DIR / "output" / "factors"


def load_daily_field(field_name):
    """加载日频数据"""
    path = DAILY_DIR / f"{field_name}.parquet"
    return pd.read_parquet(path)


def compute_factor1_turnover_std(turnover):
    """
    示例因子：log(std(mean(turnover, [1, 5, 10, 20] days)))
    1. 计算 1日、5日、10日、20日成交额的移动均值
    2. 在每个截面上计算这 4 个均值的标准差
    3. 取对数
    """
    windows = [1, 5, 10, 20]
    rolling_means = []

    for w in windows:
        rolling_mean = turnover.rolling(window=w, min_periods=w).mean()
        rolling_means.append(rolling_mean)

    # 堆叠为 3D 数组，沿 axis=-1 计算 std（先均值，再标准差）
    stacked = np.stack([rm.values for rm in rolling_means], axis=-1)
    std_result = np.nanstd(stacked, axis=-1)

    # 最后取对数（std=0 时设为 NaN，避免 log(0) = -inf）
    std_result[std_result <= 0] = np.nan
    result = np.log(std_result)

    return pd.DataFrame(
        result, index=turnover.index, columns=turnover.columns
    )


def compute_factor2_momentum_5d(close, adjfactor):
    """
    动量因子：5日收益率
    复权后 close / close.shift(5) - 1
    """
    adj_close = close * adjfactor
    return adj_close / adj_close.shift(5) - 1


def compute_factor3_volatility_20d(close, adjfactor):
    """
    波动率因子：20日日收益率标准差
    """
    adj_close = close * adjfactor
    returns = adj_close.pct_change()
    return returns.rolling(window=20, min_periods=20).std()


def compute_factor4_volume_ratio(volume):
    """
    成交量比率因子：5日平均成交量 / 20日平均成交量
    """
    vol_5 = volume.rolling(window=5, min_periods=5).mean()
    vol_20 = volume.rolling(window=20, min_periods=20).mean()
    return vol_5 / vol_20


def main():
    print("任务 2：因子构建")
    print("=" * 50)

    FACTORS_DIR.mkdir(parents=True, exist_ok=True)

    # 加载日频数据
    print("加载日频数据...")
    close = load_daily_field("close")
    volume = load_daily_field("volume")
    turnover = load_daily_field("turnover")

    # 加载复权因子
    print("加载复权因子...")
    adjfactor = pd.read_pickle(ADJFACTOR_PATH)
    # 向前向后填充 NaN（仅 001234.SZ 有 NaN）
    adjfactor = adjfactor.ffill().bfill()

    print(f"  日频数据形状: {close.shape}")
    print(f"  复权因子形状: {adjfactor.shape}")

    # 构建因子
    print("\n构建因子...")

    # 因子 1：成交额标准差
    print("  因子 1: 成交额均值标准差对数...")
    factor1 = compute_factor1_turnover_std(turnover)
    factor1.to_parquet(FACTORS_DIR / "factor_turnover_std.parquet")
    print(f"    已保存，形状: {factor1.shape}")

    # 因子 2：5日动量
    print("  因子 2: 5日动量...")
    factor2 = compute_factor2_momentum_5d(close, adjfactor)
    factor2.to_parquet(FACTORS_DIR / "factor_momentum_5d.parquet")
    print(f"    已保存，形状: {factor2.shape}")

    # 因子 3：20日波动率
    print("  因子 3: 20日波动率...")
    factor3 = compute_factor3_volatility_20d(close, adjfactor)
    factor3.to_parquet(FACTORS_DIR / "factor_volatility_20d.parquet")
    print(f"    已保存，形状: {factor3.shape}")

    # 因子 4：成交量比率
    print("  因子 4: 成交量比率...")
    factor4 = compute_factor4_volume_ratio(volume)
    factor4.to_parquet(FACTORS_DIR / "factor_volume_ratio.parquet")
    print(f"    已保存，形状: {factor4.shape}")

    # 汇总统计
    print("\n因子统计：")
    for name, f in [
        ("因子1(成交额std)", factor1),
        ("因子2(动量5d)", factor2),
        ("因子3(波动率20d)", factor3),
        ("因子4(成交量比)", factor4),
    ]:
        all_vals = f.values.flatten()
        all_vals = all_vals[~np.isnan(all_vals)]
        print(f"  {name}: 有效值 {len(all_vals)}, "
              f"均值 {all_vals.mean():.6f}, "
              f"标准差 {all_vals.std():.6f}")

    print("\n任务 2 完成！")


if __name__ == "__main__":
    main()