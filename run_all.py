"""
一键运行脚本：执行任务 1、2、3。
"""
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
PYTHON = "/usr/bin/python3"


def run_script(script_name):
    """运行一个 Python 脚本"""
    script_path = SRC_DIR / script_name
    print(f"\n{'=' * 60}")
    print(f"运行: {script_name}")
    print(f"{'=' * 60}")

    result = subprocess.run(
        [PYTHON, str(script_path)],
        cwd=str(BASE_DIR),
        capture_output=False,
        text=True,
    )

    if result.returncode != 0:
        print(f"\n错误: {script_name} 返回退出码 {result.returncode}")
        sys.exit(result.returncode)

    print(f"\n{script_name} 完成！")


def main():
    print("量化作业 — 一键运行")
    print("任务 1: 降采样（日频 + 分钟频）")
    print("任务 2: 因子构建")
    print("任务 3: 因子评价")
    print("=" * 60)

    # 任务 1
    run_script("task1_downsample.py")

    # 任务 2
    run_script("task2_factors.py")

    # 任务 3
    run_script("task3_evaluation.py")

    print("\n" + "=" * 60)
    print("全部任务完成！结果保存在 output/ 目录中。")
    print("=" * 60)


if __name__ == "__main__":
    main()