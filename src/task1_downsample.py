"""
任务 1：降采样
将逐笔成交数据降采样为日频和分钟频数据。
"""
import pandas as pd
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm

# ==================== 路径配置 ====================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "assignRequirements" / "data" / "TRADE"
ADJFACTOR_PATH = BASE_DIR / "assignRequirements" / "adjfactor.pkl"
OUTPUT_DIR = BASE_DIR / "output"

# 11 个输出字段
PRICE_FIELDS = ["open", "high", "low", "close"]
VOLUME_FIELDS = ["volume", "trade_count", "turnover"]
BS_FIELDS = [
    "active_buy_volume", "active_sell_volume",
    "active_buy_turnover", "active_sell_turnover",
]
ALL_FIELDS = PRICE_FIELDS + VOLUME_FIELDS + BS_FIELDS

# 分钟频索引：连续竞价时段的分钟（HHMM 格式）
def _generate_minute_buckets():
    """生成连续竞价时段的分钟列表（HHMM 格式），共 239 分钟"""
    buckets = []
    # 上午 9:30-11:30
    for h in range(9, 12):
        start_m = 30 if h == 9 else 0
        end_m = 31 if h == 11 else 60
        for m in range(start_m, end_m):
            buckets.append(h * 100 + m)
    # 下午 13:00-14:57
    for h in range(13, 15):
        start_m = 0
        end_m = 58 if h == 14 else 60
        for m in range(start_m, end_m):
            buckets.append(h * 100 + m)
    return buckets

ALL_MINUTE_BUCKETS = _generate_minute_buckets()  # 共 239 分钟


def get_date_list():
    """获取所有交易日列表（按日期排序）"""
    dates = sorted([
        d for d in os.listdir(DATA_DIR)
        if d.startswith("202") and not d.startswith(".")
    ])
    return dates


def get_stock_list():
    """从 adjfactor 获取标准股票代码列表（300 只）"""
    df = pd.read_pickle(ADJFACTOR_PATH)
    return list(df.columns)


def add_exchange_suffix(code):
    """给股票代码添加交易所后缀 (.SH 或 .SZ)"""
    prefix = code[:3]
    if prefix in ("000", "001", "002", "003", "300", "301"):
        return code + ".SZ"
    elif prefix in ("600", "601", "603", "605"):
        return code + ".SH"
    else:
        return code + ".SH"  # 默认上海


def aggregate_stock_daily(df):
    """
    对单只股票单日的 tick 数据，计算日频指标。
    返回 dict，键为字段名，值为标量。
    """
    price = df["Price"].values / 100.0
    volume = df["Volume"].values
    bsflag = df["BSFlag"].values

    # 成交额 = Price * Volume / 100（Price 已×100，再除 100 得到元）
    price_x_volume = (df["Price"].values * volume) / 100.0

    # 主买/主卖掩码
    is_buy = bsflag == 0
    is_sell = bsflag == 1

    return {
        "open": price[0],
        "high": price.max(),
        "low": price.min(),
        "close": price[-1],
        "volume": volume.sum(),
        "trade_count": len(df),
        "turnover": price_x_volume.sum(),
        "active_buy_volume": volume[is_buy].sum(),
        "active_sell_volume": volume[is_sell].sum(),
        "active_buy_turnover": price_x_volume[is_buy].sum(),
        "active_sell_turnover": price_x_volume[is_sell].sum(),
    }


def aggregate_stock_minute(df):
    """
    对单只股票单日的 tick 数据，计算分钟频指标。
    仅处理连续竞价时段（BSFlag != 2 且在时段内）。
    返回 dict，键为字段名，值为 pd.Series（索引为分钟 HHMM）。
    """
    # 过滤：仅保留连续竞价时段
    df = df[df["BSFlag"] != 2].copy()

    # 计算分钟桶
    df["minute"] = df["Time"] // 100000

    # 仅保留连续竞价时段内的分钟
    df = df[df["minute"].isin(ALL_MINUTE_BUCKETS)]

    if len(df) == 0:
        return {f: pd.Series(dtype=float) for f in ALL_FIELDS}

    price = df["Price"].values / 100.0
    volume = df["Volume"].values
    bsflag = df["BSFlag"].values
    minutes = df["minute"].values
    price_x_volume = (df["Price"].values * volume) / 100.0

    is_buy = bsflag == 0
    is_sell = bsflag == 1

    # 按分钟分组
    # 使用 pandas groupby 来做
    grp = df.groupby("minute")

    # OHLC
    open_s = grp["Price"].first() / 100.0
    high_s = grp["Price"].max() / 100.0
    low_s = grp["Price"].min() / 100.0
    close_s = grp["Price"].last() / 100.0

    # Volume & Turnover
    volume_s = grp["Volume"].sum()
    trade_count_s = grp.size()
    # 成交额 = sum(Price * Volume) / 100
    df["turnover_raw"] = (df["Price"].values * df["Volume"].values) / 100.0
    turnover_s = df.groupby("minute")["turnover_raw"].sum()

    # 主买/主卖
    buy_mask = df["BSFlag"] == 0
    sell_mask = df["BSFlag"] == 1

    abv = df[buy_mask].groupby("minute")["Volume"].sum()
    asv = df[sell_mask].groupby("minute")["Volume"].sum()

    # 主买额/主卖额
    df["turnover_raw"] = (df["Price"].values * df["Volume"].values) / 100.0
    abt = df[df["BSFlag"] == 0].groupby("minute")["turnover_raw"].sum()
    ast = df[df["BSFlag"] == 1].groupby("minute")["turnover_raw"].sum()

    return {
        "open": open_s,
        "high": high_s,
        "low": low_s,
        "close": close_s,
        "volume": volume_s,
        "trade_count": trade_count_s,
        "turnover": turnover_s,
        "active_buy_volume": abv,
        "active_sell_volume": asv,
        "active_buy_turnover": abt,
        "active_sell_turnover": ast,
    }


def run_daily_downsample(date_list, all_stocks):
    """运行日频降采样，返回 11 个 DataFrame（日期×股票）"""
    print("\n=== 日频降采样 ===")

    # 初始化累加器：每个字段一个列表，每个元素是一个日期的 Series
    accumulators = {field: [] for field in ALL_FIELDS}
    date_index = []

    for date_str in tqdm(date_list, desc="日频处理"):
        date_dir = DATA_DIR / date_str
        if not date_dir.exists():
            continue

        # 当天结果：每个字段一个 dict {stock_code: value}
        day_result = {field: {} for field in ALL_FIELDS}

        csv_files = sorted([f for f in os.listdir(date_dir) if f.endswith(".csv")])
        for csv_file in csv_files:
            stock_code = add_exchange_suffix(csv_file.replace(".csv", ""))
            filepath = date_dir / csv_file
            try:
                df = pd.read_csv(filepath, dtype={
                    "Time": "int64", "Price": "int64",
                    "Volume": "int64", "BSFlag": "int8",
                })
                if len(df) == 0:
                    continue
                stats = aggregate_stock_daily(df)
                for field in ALL_FIELDS:
                    day_result[field][stock_code] = stats[field]
            except Exception as e:
                print(f"  警告: 读取 {date_str}/{csv_file} 失败: {e}")

        for field in ALL_FIELDS:
            accumulators[field].append(pd.Series(day_result[field]))
        date_index.append(date_str)

    # 构建宽表
    print("构建日频宽表...")
    date_index_dt = pd.to_datetime(date_index, format="%Y%m%d")
    daily_dfs = {}

    for field in tqdm(ALL_FIELDS, desc="保存日频"):
        df = pd.DataFrame(accumulators[field], index=date_index_dt)
        # 确保所有股票列都存在
        df = df.reindex(columns=all_stocks)

        # 价格字段：前向填充
        if field in PRICE_FIELDS:
            df = df.ffill()

        daily_dfs[field] = df
        output_path = OUTPUT_DIR / "daily" / f"{field}.parquet"
        df.to_parquet(output_path)
        print(f"  已保存: {output_path} ({df.shape[0]} 行 × {df.shape[1]} 列)")

    return daily_dfs


def run_minute_downsample(date_list, all_stocks):
    """运行分钟频降采样，每个日期每个字段输出一个 parquet 文件"""
    print("\n=== 分钟频降采样 ===")

    for date_str in tqdm(date_list, desc="分钟频处理"):
        date_dir = DATA_DIR / date_str
        if not date_dir.exists():
            continue

        # 当天结果：每个字段一个 dict {stock_code: Series}
        day_result = {field: {} for field in ALL_FIELDS}

        csv_files = sorted([f for f in os.listdir(date_dir) if f.endswith(".csv")])
        for csv_file in csv_files:
            stock_code = add_exchange_suffix(csv_file.replace(".csv", ""))
            filepath = date_dir / csv_file
            try:
                df = pd.read_csv(filepath, dtype={
                    "Time": "int64", "Price": "int64",
                    "Volume": "int64", "BSFlag": "int8",
                })
                if len(df) == 0:
                    continue
                stats = aggregate_stock_minute(df)
                for field in ALL_FIELDS:
                    s = stats[field]
                    if len(s) > 0:
                        day_result[field][stock_code] = s
            except Exception as e:
                print(f"  警告: 读取 {date_str}/{csv_file} 失败: {e}")

        # 保存每个字段
        for field in ALL_FIELDS:
            df = pd.DataFrame(day_result[field])
            # 确保所有分钟桶都存在
            df = df.reindex(ALL_MINUTE_BUCKETS)

            # 价格字段：前向填充
            if field in PRICE_FIELDS:
                df = df.ffill()

            output_path = OUTPUT_DIR / "minute" / field / f"{date_str}.parquet"
            df.to_parquet(output_path)


def main():
    print("任务 1：降采样")
    print("=" * 50)

    date_list = get_date_list()
    all_stocks = get_stock_list()
    print(f"交易日数: {len(date_list)}")
    print(f"股票数量: {len(all_stocks)}")

    # 日频降采样
    run_daily_downsample(date_list, all_stocks)

    # 分钟频降采样
    run_minute_downsample(date_list, all_stocks)

    print("\n任务 1 完成！")


if __name__ == "__main__":
    main()