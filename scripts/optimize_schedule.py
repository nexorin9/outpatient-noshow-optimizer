"""
CP-SAT 排班优化演示脚本

用法:
    python scripts/optimize_schedule.py --input data/sample/sample_predictions.csv --output optimal_slots.json
    python scripts/optimize_schedule.py --demo
    python scripts/optimize_schedule.py --input data/sample/sample_predictions.csv --output optimal_slots.json --time-limit 60 --department-filter 内科
"""
import argparse
import json
import sys
from pathlib import Path

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "python"))

from engine.scheduler import AppointmentScheduler, ScheduleProblem, TimeSlot, calculate_improvement, result_to_dataframe


def generate_demo_predictions():
    """生成演示用模拟预测数据"""
    import pandas as pd
    import numpy as np

    dates = ["2026-04-15", "2026-04-16", "2026-04-17", "2026-04-18", "2026-04-21"]
    departments = ["内科", "外科", "儿科", "妇产科", "骨科"]
    slots = list(TimeSlot)

    records = []
    np.random.seed(42)

    for dept in departments:
        for date in dates:
            for slot in slots:
                # 爽约概率 15%~55%
                prob = round(np.random.uniform(0.15, 0.55), 3)
                records.append({
                    "department": dept,
                    "date": date,
                    "slot": slot.value,
                    "noshow_probability": prob,
                })

    return pd.DataFrame(records)


def load_predictions(input_path: str) -> dict:
    """从 CSV 加载预测结果，构建 noshow_prob 字典"""
    import pandas as pd

    df = pd.read_csv(input_path)

    noshow_prob = {}
    for _, row in df.iterrows():
        dept = row["department"]
        date = str(row["date"])
        slot_str = row["slot"]
        prob = float(row["noshow_probability"])

        if dept not in noshow_prob:
            noshow_prob[dept] = {}
        if date not in noshow_prob[dept]:
            noshow_prob[dept][date] = {}

        slot = TimeSlot(slot_str)
        noshow_prob[dept][date][slot] = prob

    return noshow_prob, df["department"].unique().tolist(), df["date"].unique().tolist()


def run_optimization(
    departments: list,
    dates: list,
    noshow_prob: dict,
    time_limit: int = 30,
    department_filter: str = None,
) -> dict:
    """
    运行 CP-SAT 优化

    Args:
        departments: 科室列表
        dates: 日期列表
        noshow_prob: 爽约概率字典
        time_limit: 超时秒数
        department_filter: 只优化指定科室

    Returns:
        优化结果字典
    """
    if department_filter:
        departments = [d for d in departments if department_filter in d]

    if not departments or not dates:
        return {"error": "No departments or dates to optimize"}

    # 构建问题
    problem = ScheduleProblem(
        departments=departments,
        dates=dates,
        time_slots=TimeSlot.all(),
        noshow_prob=noshow_prob,
        department_max_slots={d: 10 for d in departments},  # 每科每周最多10个时段
        max_capacity_per_slot=20,
        min_departments_per_slot=1,
        max_daily_per_dept=100,
    )

    # 求解
    scheduler = AppointmentScheduler(problem)
    result = scheduler.solve(time_limit_seconds=time_limit)

    # 计算改善
    improvement = calculate_improvement(result)

    # 转换为 DataFrame
    df = result_to_dataframe(result)

    return {
        "status": result.status,
        "total_expected_visits": result.total_expected_visits,
        "improvement": improvement,
        "schedule": df.to_dict(orient="records"),
    }


def main():
    parser = argparse.ArgumentParser(
        description="CP-SAT 候诊窗口优化器 - 最大化期望实际就诊人数"
    )
    parser.add_argument(
        "--input", "-i",
        help="预测结果 CSV 文件路径（含 department, date, slot, noshow_probability 列）"
    )
    parser.add_argument(
        "--output", "-o",
        default="optimal_slots.json",
        help="输出 JSON 文件路径（默认: optimal_slots.json）"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="使用内置模拟数据进行演示"
    )
    parser.add_argument(
        "--time-limit",
        type=int,
        default=30,
        help="CP-SAT 超时秒数（默认: 30）"
    )
    parser.add_argument(
        "--department-filter",
        "-d",
        help="只优化指定科室（模糊匹配）"
    )

    args = parser.parse_args()

    if args.demo or not args.input:
        print("使用演示数据...")
        df = generate_demo_predictions()
        print(f"演示数据: {len(df)} 条记录")
        print(df.head(10))

        # 构建 noshow_prob
        noshow_prob = {}
        for _, row in df.iterrows():
            dept = row["department"]
            date = row["date"]
            slot = TimeSlot(row["slot"])
            prob = row["noshow_probability"]
            if dept not in noshow_prob:
                noshow_prob[dept] = {}
            if date not in noshow_prob[dept]:
                noshow_prob[dept][date] = {}
            noshow_prob[dept][date][slot] = prob

        departments = df["department"].unique().tolist()
        dates = df["date"].unique().tolist()
    else:
        print(f"从 {args.input} 加载预测数据...")
        noshow_prob, departments, dates = load_predictions(args.input)
        print(f"已加载 {len(departments)} 个科室, {len(dates)} 天数据")

    print(f"开始优化（超时: {args.time_limit}s）...")
    result = run_optimization(
        departments=departments,
        dates=dates,
        noshow_prob=noshow_prob,
        time_limit=args.time_limit,
        department_filter=args.department_filter,
    )

    if "error" in result:
        print(f"错误: {result['error']}")
        return 1

    # 保存结果
    output_path = args.output
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n优化完成！状态: {result['status']}")
    print(f"期望就诊总数: {result['total_expected_visits']:.2f}")
    print(f"改善幅度: {result['improvement']['relative_improvement_pct']:.2f}%")
    print(f"结果已保存到: {output_path}")

    # 打印各科室利用率
    print("\n各科室利用率:")
    for dept, util in result["improvement"]["utilization"].items():
        print(f"  {dept}: {util:.1f}%")

    return 0


if __name__ == "__main__":
    sys.exit(main())
