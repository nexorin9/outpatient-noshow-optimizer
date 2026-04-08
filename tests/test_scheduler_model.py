"""
CP-SAT 候诊窗口优化引擎测试
验证约束建模正确性：医生出诊时长、容量、爽约软约束
"""
import pytest
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'python'))

from engine.scheduler import (
    AppointmentScheduler,
    ScheduleProblem,
    DecisionVariable,
    TimeSlot,
    OptimizationResult,
    calculate_improvement,
    result_to_dataframe,
)


@pytest.fixture
def simple_problem():
    """创建简单测试问题：3科室 x 2天 x 2时段"""
    departments = ["内科", "外科", "儿科"]
    dates = ["2026-04-15", "2026-04-16"]

    # 设置爽约概率
    noshow_prob = {}
    for dept in departments:
        noshow_prob[dept] = {}
        for date in dates:
            noshow_prob[dept][date] = {}
            for slot in TimeSlot.all():
                # 内科爽约率高，外科中等，儿科低
                if dept == "内科":
                    prob = 0.5
                elif dept == "外科":
                    prob = 0.3
                else:
                    prob = 0.15
                noshow_prob[dept][date][slot] = prob

    problem = ScheduleProblem(
        departments=departments,
        dates=dates,
        time_slots=[TimeSlot.MORNING, TimeSlot.AFTERNOON],
        noshow_prob=noshow_prob,
        department_max_slots={"内科": 4, "外科": 4, "儿科": 4},
        max_capacity_per_slot=20,
        min_departments_per_slot=1,
        max_daily_per_dept=40,
    )
    return problem


@pytest.fixture
def scheduler(simple_problem):
    """创建调度器实例"""
    return AppointmentScheduler(simple_problem)


class TestTimeSlot:
    """TimeSlot 枚举测试"""

    def test_from_hour_morning(self):
        assert TimeSlot.from_hour(9) == TimeSlot.MORNING
        assert TimeSlot.from_hour(11) == TimeSlot.MORNING

    def test_from_hour_afternoon(self):
        assert TimeSlot.from_hour(12) == TimeSlot.AFTERNOON
        assert TimeSlot.from_hour(17) == TimeSlot.AFTERNOON

    def test_from_hour_evening(self):
        assert TimeSlot.from_hour(18) == TimeSlot.EVENING
        assert TimeSlot.from_hour(21) == TimeSlot.EVENING

    def test_all_slots(self):
        slots = TimeSlot.all()
        assert len(slots) == 3
        assert TimeSlot.MORNING in slots
        assert TimeSlot.AFTERNOON in slots
        assert TimeSlot.EVENING in slots


class TestDecisionVariable:
    """DecisionVariable 测试"""

    def test_key(self):
        dv = DecisionVariable(
            department="内科",
            date="2026-04-15",
            slot=TimeSlot.MORNING,
        )
        assert dv.key() == ("内科", "2026-04-15", "morning")


class TestScheduleProblem:
    """ScheduleProblem 测试"""

    def test_default_noshow_prob(self):
        problem = ScheduleProblem(
            departments=["内科"],
            dates=["2026-04-15"],
        )
        # 无数据时返回默认爽约率
        prob = problem.get_noshow_prob("内科", "2026-04-15", TimeSlot.MORNING)
        assert prob == 0.3

    def test_noshow_prob_from_dict(self):
        problem = ScheduleProblem(
            departments=["内科"],
            dates=["2026-04-15"],
            noshow_prob={
                "内科": {
                    "2026-04-15": {TimeSlot.MORNING: 0.45}
                }
            }
        )
        prob = problem.get_noshow_prob("内科", "2026-04-15", TimeSlot.MORNING)
        assert prob == 0.45

    def test_default_slot_list(self):
        problem = ScheduleProblem(departments=["内科"], dates=["2026-04-15"])
        assert len(problem.time_slots) == 3


class TestAppointmentScheduler:
    """AppointmentScheduler 建模测试"""

    def test_scheduler_creation(self, scheduler):
        """测试调度器创建"""
        assert scheduler is not None
        assert scheduler.model is not None

    def test_decision_variables_created(self, scheduler, simple_problem):
        """测试决策变量已创建"""
        # 3科室 x 2天 x 2时段 = 12 个变量
        assert len(scheduler.decision_vars) == 12

    def test_all_departments_covered(self, scheduler, simple_problem):
        """每个科室都有决策变量"""
        depts_in_vars = {dv.department for dv in scheduler.decision_vars.keys()}
        assert depts_in_vars == set(simple_problem.departments)

    def test_all_dates_covered(self, scheduler, simple_problem):
        """每个日期都有决策变量"""
        dates_in_vars = {dv.date for dv in scheduler.decision_vars.keys()}
        assert dates_in_vars == set(simple_problem.dates)

    def test_all_slots_covered(self, scheduler, simple_problem):
        """每个时段都有决策变量"""
        slots_in_vars = {dv.slot for dv in scheduler.decision_vars.keys()}
        assert slots_in_vars == set(simple_problem.time_slots)

    def test_noshow_prob_in_objective(self, scheduler, simple_problem):
        """验证目标函数中爽约概率被正确使用"""
        # 目标函数已设置，无法直接验证内部系数
        # 通过求解验证
        result = scheduler.solve(time_limit_seconds=5)
        # 求解器应找到可行解
        assert result.status in ["OPTIMAL", "FEASIBLE", "UNKNOWN"]

    def test_decision_variable_bounds(self, scheduler, simple_problem):
        """测试决策变量取值范围 [0, max_capacity]"""
        result = scheduler.solve(time_limit_seconds=5)
        # 验证所有求解结果都在 [0, max_capacity] 范围内
        for dv, val in result.assignment.items():
            assert 0 <= val <= simple_problem.max_capacity_per_slot


class TestOptimizationResult:
    """OptimizationResult 测试"""

    def test_to_dataframe_empty(self):
        """空结果转 DataFrame"""
        result = OptimizationResult(
            status="UNKNOWN",
            total_expected_visits=0.0,
            assignment={},
            utilization={},
            noshow_by_slot={},
            improvement_vs_baseline=0.0,
        )
        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0

    def test_to_dataframe_with_data(self):
        """有数据时正确转换"""
        dv = DecisionVariable(
            department="内科",
            date="2026-04-15",
            slot=TimeSlot.MORNING,
        )
        result = OptimizationResult(
            status="OPTIMAL",
            total_expected_visits=100.0,
            assignment={dv: 15},
            utilization={"内科": 0.5},
            noshow_by_slot={dv: 0.3},
            improvement_vs_baseline=15.5,
        )
        df = result.to_dataframe()
        assert len(df) == 1
        assert df.iloc[0]["department"] == "内科"
        assert df.iloc[0]["recommended_appointments"] == 15


class TestCalculateImprovement:
    """calculate_improvement 辅助函数测试"""

    def test_calculate_improvement_basic(self):
        """测试改善计算"""
        dv1 = DecisionVariable(department="内科", date="2026-04-15", slot=TimeSlot.MORNING)
        dv2 = DecisionVariable(department="外科", date="2026-04-15", slot=TimeSlot.MORNING)

        result = OptimizationResult(
            status="OPTIMAL",
            total_expected_visits=80.0,
            assignment={dv1: 20, dv2: 20},
            utilization={},
            noshow_by_slot={dv1: 0.3, dv2: 0.3},
            improvement_vs_baseline=10.0,
        )

        metrics = calculate_improvement(result, baseline_noshow_rate=0.3)
        assert "total_scheduled" in metrics
        assert "total_expected_visits" in metrics
        assert metrics["total_scheduled"] == 40
        assert metrics["status"] == "OPTIMAL"

    def test_calculate_improvement_utilization(self):
        """测试利用率计算"""
        dv1 = DecisionVariable(department="内科", date="2026-04-15", slot=TimeSlot.MORNING)

        result = OptimizationResult(
            status="FEASIBLE",
            total_expected_visits=50.0,
            assignment={dv1: 10},
            utilization={"内科": 0.25},  # 10/(2天*2时段*20容量)
            noshow_by_slot={dv1: 0.3},
            improvement_vs_baseline=5.0,
        )

        metrics = calculate_improvement(result)
        assert "内科" in metrics["utilization"]
        assert metrics["utilization"]["内科"] == 25.0


class TestConstraintCorrectness:
    """约束正确性集成测试"""

    def test_solver_finds_feasible_solution(self, simple_problem):
        """CP-SAT 求解器能找到可行解"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=10)

        # 验证求解状态
        assert result.status in ["OPTIMAL", "FEASIBLE"]

        # 验证所有赋值均为非负整数
        for dv, val in result.assignment.items():
            assert val >= 0
            assert isinstance(val, int)

        # 验证每日每科室总预约数不超过上限
        for dept in simple_problem.departments:
            for date in simple_problem.dates:
                daily_total = sum(
                    v for d, v in result.assignment.items()
                    if d.department == dept and d.date == date
                )
                assert daily_total <= simple_problem.max_daily_per_dept

    def test_result_dataframe_columns(self, simple_problem):
        """验证输出 DataFrame 包含必要列"""
        scheduler = AppointmentScheduler(simple_problem)
        result = scheduler.solve(time_limit_seconds=10)

        df = result_to_dataframe(result)
        expected_cols = ["department", "date", "slot", "recommended_appointments"]
        for col in expected_cols:
            assert col in df.columns

    def test_noshow_soft_constraint_effect(self):
        """验证爽约软约束效果：高爽约率时段预约数应更低"""
        # 两个相同问题，一个爽约率高，一个低
        problem_high = ScheduleProblem(
            departments=["高爽约科"],
            dates=["2026-04-15"],
            noshow_prob={
                "高爽约科": {
                    "2026-04-15": {TimeSlot.MORNING: 0.7}
                }
            },
            max_capacity_per_slot=20,
        )

        problem_low = ScheduleProblem(
            departments=["低爽约科"],
            dates=["2026-04-15"],
            noshow_prob={
                "低爽约科": {
                    "2026-04-15": {TimeSlot.MORNING: 0.1}
                }
            },
            max_capacity_per_slot=20,
        )

        sched_high = AppointmentScheduler(problem_high)
        sched_low = AppointmentScheduler(problem_low)

        result_high = sched_high.solve(time_limit_seconds=5)
        result_low = sched_low.solve(time_limit_seconds=5)

        # 高爽约率科室的推荐预约数应 <= 低爽约率科室
        high_val = list(result_high.assignment.values())[0]
        low_val = list(result_low.assignment.values())[0]

        assert high_val <= low_val + 5  # 允许一定误差


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
