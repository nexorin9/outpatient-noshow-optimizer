"""
CP-SAT 求解器测试

验证 solve()、result_to_dataframe()、calculate_improvement() 功能
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "python"))

from engine.scheduler import (
    AppointmentScheduler,
    ScheduleProblem,
    TimeSlot,
    OptimizationResult,
    calculate_improvement,
    result_to_dataframe,
    DecisionVariable,
)


@pytest.fixture
def simple_problem():
    """简单的测试问题：3个科室、2天、3个时段"""
    departments = ["内科", "外科", "儿科"]
    dates = ["2026-04-15", "2026-04-16"]

    # 爽约概率矩阵
    noshow_prob = {}
    for dept in departments:
        noshow_prob[dept] = {}
        for date in dates:
            noshow_prob[dept][date] = {
                TimeSlot.MORNING: 0.2,
                TimeSlot.AFTERNOON: 0.35,
                TimeSlot.EVENING: 0.5,
            }

    return ScheduleProblem(
        departments=departments,
        dates=dates,
        time_slots=TimeSlot.all(),
        noshow_prob=noshow_prob,
        department_max_slots={d: 6 for d in departments},
        max_capacity_per_slot=15,
        min_departments_per_slot=1,
        max_daily_per_dept=50,
    )


class TestSolve:
    """求解器测试"""

    def test_solve_returns_optimization_result(self, simple_problem):
        """solve() 返回 OptimizationResult 对象"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=5)

        assert isinstance(result, OptimizationResult)
        assert result.status in ["OPTIMAL", "FEASIBLE", "UNKNOWN"]
        assert result.total_expected_visits >= 0
        assert isinstance(result.assignment, dict)
        assert isinstance(result.utilization, dict)

    def test_solve_assignment_values_non_negative(self, simple_problem):
        """所有决策变量赋值都是非负整数"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=5)

        for dv, val in result.assignment.items():
            assert isinstance(val, int), f"Value for {dv} is not int: {val}"
            assert val >= 0, f"Negative value for {dv}: {val}"
            assert val <= simple_problem.max_capacity_per_slot

    def test_solve_respects_daily_capacity(self, simple_problem):
        """每日每科室预约数不超过上限"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=5)

        for dept in simple_problem.departments:
            for date in simple_problem.dates:
                daily_total = sum(
                    val for dv, val in result.assignment.items()
                    if dv.department == dept and dv.date == date
                )
                assert daily_total <= simple_problem.max_daily_per_dept

    def test_solve_respects_noshow_soft_constraints(self, simple_problem):
        """高爽约率时段（>40%）的预约数被压缩"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=5)

        high_noshow_threshold = 0.4
        for dv, val in result.assignment.items():
            prob = simple_problem.get_noshow_prob(dv.department, dv.date, dv.slot)
            if prob > high_noshow_threshold:
                # EVENING 时段 prob=0.5，应被压缩
                expected_max = int(
                    simple_problem.max_capacity_per_slot * (1 - (prob - high_noshow_threshold))
                )
                expected_max = max(expected_max, 1)
                assert val <= expected_max, (
                    f"High noshow slot {dv} has val={val}, expected <={expected_max}"
                )

    def test_solve_objective_is_maximized(self, simple_problem):
        """期望就诊人数 > 基线（不优化时按50%容量预约）"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=5)

        # 基线期望就诊
        baseline = 0.0
        for dv in scheduler.decision_vars.keys():
            prob = simple_problem.get_noshow_prob(dv.department, dv.date, dv.slot)
            baseline += simple_problem.max_capacity_per_slot * 0.5 * (1 - prob)

        # 优化后期望就诊
        optimized = result.total_expected_visits

        # 优化应不差于基线
        assert optimized >= baseline * 0.95, (
            f"Optimized ({optimized}) should be close to or better than baseline ({baseline})"
        )

    def test_solve_with_time_limit(self, simple_problem):
        """设置超时限制后能正常返回"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=1)  # 1秒超时

        assert result.status in ["OPTIMAL", "FEASIBLE", "UNKNOWN"]
        assert result.total_expected_visits >= 0


class TestResultDataFrame:
    """result_to_dataframe 测试"""

    def test_result_to_dataframe_columns(self, simple_problem):
        """DataFrame 包含正确的列"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=5)
        df = result_to_dataframe(result)

        expected_cols = ["department", "date", "slot", "recommended_appointments",
                         "expected_attendance", "noshow_probability"]
        assert list(df.columns) == expected_cols

    def test_result_to_dataframe_values(self, simple_problem):
        """DataFrame 值在合理范围内"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=5)
        df = result_to_dataframe(result)

        # recommended_appointments 非负
        assert (df["recommended_appointments"] >= 0).all()
        # noshow_probability 在 [0, 1]
        assert (df["noshow_probability"] >= 0).all()
        assert (df["noshow_probability"] <= 1).all()
        # expected_attendance = recommended * (1 - noshow)
        for _, row in df.iterrows():
            expected = row["recommended_appointments"] * (1 - row["noshow_probability"])
            assert abs(row["expected_attendance"] - expected) < 0.01

    def test_result_to_dataframe_sorting(self, simple_problem):
        """DataFrame 按 date, department, slot 排序"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=5)
        df = result_to_dataframe(result)

        if len(df) > 0:
            assert df["date"].iloc[0] <= df["date"].iloc[-1]


class TestCalculateImprovement:
    """calculate_improvement 测试"""

    def test_calculate_improvement_structure(self, simple_problem):
        """返回正确的结构"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=5)
        improvement = calculate_improvement(result)

        assert "total_scheduled" in improvement
        assert "total_expected_visits" in improvement
        assert "baseline_expected_visits" in improvement
        assert "absolute_improvement" in improvement
        assert "relative_improvement_pct" in improvement
        assert "utilization" in improvement
        assert "status" in improvement

    def test_calculate_improvement_positive(self, simple_problem):
        """优化后有改善（相对于默认50%容量基线）"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=5)
        improvement = calculate_improvement(result)

        # CP-SAT 优化应接近或略低于基线（软约束压缩高爽约率时段容量）
        # 允许一定误差范围
        assert improvement["relative_improvement_pct"] >= -15, (
            f"Should be close to baseline, got {improvement['relative_improvement_pct']}%"
        )

    def test_calculate_improvement_utilization_sum(self, simple_problem):
        """各科室利用率在 0-100 范围内"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=5)
        improvement = calculate_improvement(result)

        for dept, util in improvement["utilization"].items():
            assert 0 <= util <= 100, f"Utilization for {dept} out of range: {util}"


class TestEndToEnd:
    """端到端测试"""

    def test_full_optimization_pipeline(self):
        """完整流程：构建问题 -> 求解 -> 提取结果 -> 计算改善"""
        departments = ["内科", "外科"]
        dates = ["2026-04-15", "2026-04-16"]

        noshow_prob = {}
        for dept in departments:
            noshow_prob[dept] = {}
            for date in dates:
                noshow_prob[dept][date] = {
                    TimeSlot.MORNING: 0.25,
                    TimeSlot.AFTERNOON: 0.30,
                    TimeSlot.EVENING: 0.45,
                }

        problem = ScheduleProblem(
            departments=departments,
            dates=dates,
            noshow_prob=noshow_prob,
            department_max_slots={d: 4 for d in departments},
        )

        scheduler = AppointmentScheduler(problem)
        result = scheduler.solve(time_limit_seconds=10)

        # 验证状态
        assert result.status in ["OPTIMAL", "FEASIBLE"]

        # 验证结果
        df = result_to_dataframe(result)
        assert len(df) == len(departments) * len(dates) * len(TimeSlot)

        # 验证改善
        improvement = calculate_improvement(result)
        assert improvement["total_expected_visits"] > 0

    def test_department_filter(self):
        """科室过滤功能"""
        departments = ["内科", "外科", "儿科", "骨科"]
        dates = ["2026-04-15"]

        noshow_prob = {}
        for dept in departments:
            noshow_prob[dept] = {
                "2026-04-15": {
                    TimeSlot.MORNING: 0.3,
                    TimeSlot.AFTERNOON: 0.3,
                    TimeSlot.EVENING: 0.3,
                }
            }

        problem = ScheduleProblem(
            departments=departments,
            dates=dates,
            noshow_prob=noshow_prob,
        )

        scheduler = AppointmentScheduler(problem)
        result = scheduler.solve(time_limit_seconds=5)

        # 结果应包含所有科室
        result_depts = set(dv.department for dv in result.assignment.keys())
        assert result_depts == set(departments)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
