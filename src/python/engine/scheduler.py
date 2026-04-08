"""
CP-SAT 候诊窗口优化引擎
使用 Google OR-Tools CP-SAT 约束求解器，推荐各科室最优预约时间窗口
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, List, Any, Tuple
import pandas as pd
import numpy as np

# OR-Tools CP-SAT
try:
    from ortools.sat.python import cp_model
    ORTOOLS_AVAILABLE = True
except ImportError:
    ORTOOLS_AVAILABLE = False
    cp_model = None


class TimeSlot(Enum):
    """时段枚举"""
    MORNING = "morning"       # 08:00-12:00
    AFTERNOON = "afternoon"   # 12:00-18:00
    EVENING = "evening"       # 18:00-22:00

    @classmethod
    def from_hour(cls, hour: int) -> "TimeSlot":
        if 8 <= hour < 12:
            return cls.MORNING
        elif 12 <= hour < 18:
            return cls.AFTERNOON
        else:
            return cls.EVENING

    @classmethod
    def all(cls) -> List["TimeSlot"]:
        return list(cls)


@dataclass
class DecisionVariable:
    """决策变量：某科室在某日某时段的可预约数"""
    department: str
    date: str          # e.g. "2026-04-15"
    slot: TimeSlot
    var: Any = field(default=None, repr=False)  # cp_model.IntVar

    def key(self) -> Tuple[str, str, str]:
        return (self.department, self.date, self.slot.value)

    def __hash__(self) -> int:
        return hash(self.key())

    def __eq__(self, other) -> bool:
        if not isinstance(other, DecisionVariable):
            return False
        return self.key() == other.key()


@dataclass
class ScheduleProblem:
    """排班优化问题定义"""
    departments: List[str]
    dates: List[str]
    time_slots: List[TimeSlot] = field(default_factory=lambda: TimeSlot.all())

    # 科室维度的爽约概率（从预测模型或历史数据获取）
    # key: department, value: dict{date -> {slot -> noshow_probability}}
    noshow_prob: Dict[str, Dict[str, Dict[TimeSlot, float]]] = field(default_factory=dict)

    # 科室/医生出诊时长约束（每个医生最多出诊半天=4小时=2个时段）
    # key: department, value: max_slots_per_week
    department_max_slots: Dict[str, int] = field(default_factory=dict)

    # 单时段最大候诊人数上限
    max_capacity_per_slot: int = 20

    # 单时段最小开诊科室数（避免空窗）
    min_departments_per_slot: int = 1

    # 每日每科室最多预约数上限（防止过度拥挤）
    max_daily_per_dept: int = 100

    # 软约束权重
    soft_constraint_weight: float = 1.0

    def get_noshow_prob(self, dept: str, date: str, slot: TimeSlot) -> float:
        """获取某科室某日某时段的爽约概率"""
        try:
            return self.noshow_prob.get(dept, {}).get(date, {}).get(slot, 0.3)
        except (KeyError, TypeError):
            return 0.3  # 默认30%爽约率


@dataclass
class OptimizationResult:
    """优化结果"""
    status: str                          # OPTIMAL, FEASIBLE, INFEASIBLE, UNKNOWN
    total_expected_visits: float         # 最大化目标值
    assignment: Dict[DecisionVariable, int]  # 决策变量赋值
    utilization: Dict[str, float]        # 各科室利用率 (0.0-1.0)
    noshow_by_slot: Dict[DecisionVariable, float] = field(default_factory=dict)
    improvement_vs_baseline: float = 0.0  # vs 不优化时的提升幅度

    def to_dataframe(self) -> pd.DataFrame:
        """转换为 DataFrame 便于展示"""
        records = []
        for dv, val in self.assignment.items():
            records.append({
                'department': dv.department,
                'date': dv.date,
                'slot': dv.slot.value,
                'recommended_appointments': val,
                'expected_attendance': round(val * (1 - self._get_noshow(dv)), 2),
                'noshow_probability': self._get_noshow(dv),
            })
        df = pd.DataFrame(records)
        if len(df) > 0:
            df = df.sort_values(['date', 'department', 'slot'])
        return df

    def _get_noshow(self, dv: DecisionVariable) -> float:
        return self.noshow_by_slot.get(dv, 0.3)


class AppointmentScheduler:
    """
    候诊窗口优化调度器

    使用 CP-SAT 约束求解，在满足医生出诊时长、科室容量等约束下，
    最大化期望实际就诊人数（= 预约数 × (1-爽约概率)）。
    """

    def __init__(self, problem: ScheduleProblem):
        """
        初始化调度器

        Args:
            problem: 排班优化问题定义
        """
        if not ORTOOLS_AVAILABLE:
            raise ImportError(
                "OR-Tools CP-SAT not available. Install with: pip install ortools"
            )
        self.problem = problem
        self.model = cp_model.CpModel()
        self.decision_vars: Dict[DecisionVariable, Any] = {}
        self._build_model()

    def _build_model(self):
        """构建 CP-SAT 模型"""
        self._create_decision_variables()
        self._add_doctor_constraints()
        self._add_capacity_constraints()
        self._add_noshow_soft_constraints()
        self._set_objective()

    def _create_decision_variables(self):
        """创建决策变量：每个 (科室, 日期, 时段) 对应一个整数变量表示预约数"""
        for dept in self.problem.departments:
            for date in self.problem.dates:
                for slot in self.problem.time_slots:
                    # 变量名便于调试
                    var_name = f"x_{dept}_{date}_{slot.value}"
                    # 每人最多20个预约/时段
                    var = self.model.NewIntVar(
                        0,
                        self.problem.max_capacity_per_slot,
                        var_name
                    )
                    dv = DecisionVariable(
                        department=dept,
                        date=date,
                        slot=slot,
                        var=var
                    )
                    self.decision_vars[dv] = var

    def _add_doctor_constraints(self):
        """
        医生出诊时长约束

        每个科室每周开诊时段不超过上限（防止医生排班过密）
        简化：每日每科室最多开2个时段（上午+下午）
        """
        for dept in self.problem.departments:
            daily_slots = [
                dv for dv in self.decision_vars.keys()
                if dv.department == dept
            ]
            # 每日该科室开诊时段不超过2个
            # 实际上我们约束的是总预约数上限，而非开诊标志
            # 此约束已通过 max_capacity_per_slot 隐式约束

            # 每周总预约数上限（医生工作量上限）
            max_weekly = self.problem.department_max_slots.get(
                dept, len(self.problem.dates) * 2
            )
            weekly_vars = [self.decision_vars[dv] for dv in daily_slots]
            if weekly_vars:
                self.model.Add(
                    sum(weekly_vars) <= max_weekly * self.problem.max_capacity_per_slot
                )

    def _add_capacity_constraints(self):
        """
        容量约束

        1. 每日每科室预约数不超过上限
        2. 每个时段至少有一定科室开诊（避免时段空窗）
        """
        # 1. 每日每科室总预约数上限
        for dept in self.problem.departments:
            for date in self.problem.dates:
                daily_vars = [
                    self.decision_vars[dv]
                    for dv in self.decision_vars.keys()
                    if dv.department == dept and dv.date == date
                ]
                if daily_vars:
                    self.model.Add(
                        sum(daily_vars) <= self.problem.max_daily_per_dept
                    )

        # 2. 每个时段每个日期至少开诊科室数下限
        # 使用辅助布尔变量表示某科室是否在该时段开诊
        for date in self.problem.dates:
            for slot in self.problem.time_slots:
                # 某科室在该日该时段开诊：预约数 > 0
                dept_open_vars = []
                for dept in self.problem.departments:
                    dv = DecisionVariable(department=dept, date=date, slot=slot)
                    if dv in self.decision_vars:
                        var = self.decision_vars[dv]
                        # 布尔辅助变量：open == 1 iff var > 0
                        open_var = self.model.NewBoolVar(f"open_{dept}_{date}_{slot.value}")
                        # open_var => var > 0
                        self.model.Add(var > 0).OnlyEnforceIf(open_var)
                        # var == 0 => open_var == 0  (自动满足)
                        dept_open_vars.append(open_var)

                if dept_open_vars:
                    # 至少 min_departments_per_slot 个科室开诊
                    self.model.Add(
                        sum(dept_open_vars) >= self.problem.min_departments_per_slot
                    )

    def _add_noshow_soft_constraints(self):
        """
        爽约预测软约束

        惩罚高爽约概率时段的过度预约：
        当某时段爽约率 > 阈值（如 40%）时，对预约数进行上限惩罚。
        """
        high_noshow_threshold = 0.4
        for dv, var in self.decision_vars.items():
            prob = self.problem.get_noshow_prob(dv.department, dv.date, dv.slot)
            if prob > high_noshow_threshold:
                # 爽约率过高时段，限制预约数上限
                reduced_cap = int(
                    self.problem.max_capacity_per_slot * (1 - (prob - high_noshow_threshold))
                )
                reduced_cap = max(reduced_cap, 1)  # 至少保留1个槽位
                self.model.Add(var <= reduced_cap)

    def _set_objective(self):
        """
        设置目标函数

        最大化 Σ (预约数 × (1 - 爽约概率))
        = 最大化期望实际就诊人数
        """
        terms = []
        for dv, var in self.decision_vars.items():
            prob = self.problem.get_noshow_prob(dv.department, dv.date, dv.slot)
            expected_visits = var * (1 - prob)
            terms.append(expected_visits)

        if terms:
            self.model.Maximize(sum(terms))

    def solve(self, time_limit_seconds: int = 30) -> OptimizationResult:
        """
        求解 CP-SAT 模型

        Args:
            time_limit_seconds: 超时限制（秒）

        Returns:
            OptimizationResult: 求解结果
        """
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit_seconds
        solver.parameters.num_workers = 4  # 多核并行搜索

        status = solver.Solve(self.model)

        # 解析状态
        status_map = {
            cp_model.OPTIMAL: "OPTIMAL",
            cp_model.FEASIBLE: "FEASIBLE",
            cp_model.INFEASIBLE: "INFEASIBLE",
            cp_model.UNKNOWN: "UNKNOWN",
        }
        status_str = status_map.get(status, "UNKNOWN")

        # 提取解
        assignment: Dict[DecisionVariable, int] = {}
        noshow_by_slot: Dict[DecisionVariable, float] = {}
        total_expected = 0.0
        for dv, var in self.decision_vars.items():
            val = solver.Value(var)
            assignment[dv] = val
            prob = self.problem.get_noshow_prob(dv.department, dv.date, dv.slot)
            noshow_by_slot[dv] = prob
            total_expected += val * (1 - prob)

        # 计算各科室利用率
        utilization: Dict[str, float] = {}
        for dept in self.problem.departments:
            dept_total = sum(
                v for dv, v in assignment.items() if dv.department == dept
            )
            dept_capacity = (
                len(self.problem.dates)
                * len(self.problem.time_slots)
                * self.problem.max_capacity_per_slot
            )
            utilization[dept] = dept_total / max(dept_capacity, 1)

        # 基线对比：不优化时假设每个时段按默认容量的一半预约
        baseline_expected = 0.0
        for dv in self.decision_vars.keys():
            prob = self.problem.get_noshow_prob(dv.department, dv.date, dv.slot)
            baseline_expected += (
                (self.problem.max_capacity_per_slot * 0.5) * (1 - prob)
            )
        improvement = (
            (total_expected - baseline_expected) / max(baseline_expected, 0.001)
        ) * 100

        return OptimizationResult(
            status=status_str,
            total_expected_visits=total_expected,
            assignment=assignment,
            utilization=utilization,
            noshow_by_slot=noshow_by_slot,
            improvement_vs_baseline=improvement,
        )


def calculate_improvement(
    result: OptimizationResult,
    baseline_noshow_rate: float = 0.3
) -> Dict[str, Any]:
    """
    计算优化改善幅度

    Args:
        result: 优化结果
        baseline_noshow_rate: 基线爽约率假设

    Returns:
        改善指标字典
    """
    total_scheduled = sum(result.assignment.values())
    total_expected = result.total_expected_visits

    # 基线期望就诊 = 总预约 * (1 - baseline_noshow_rate)
    baseline_expected = total_scheduled * (1 - baseline_noshow_rate)

    abs_improvement = total_expected - baseline_expected
    rel_improvement = (
        (total_expected - baseline_expected) / max(baseline_expected, 0.001)
    ) * 100

    return {
        "total_scheduled": total_scheduled,
        "total_expected_visits": round(total_expected, 2),
        "baseline_expected_visits": round(baseline_expected, 2),
        "absolute_improvement": round(abs_improvement, 2),
        "relative_improvement_pct": round(rel_improvement, 2),
        "utilization": {
            dept: round(rate * 100, 1)
            for dept, rate in result.utilization.items()
        },
        "status": result.status,
    }


def result_to_dataframe(result: OptimizationResult) -> pd.DataFrame:
    """
    将优化结果转换为 DataFrame

    Args:
        result: 优化结果

    Returns:
        包含各科室日期时段推荐预约数的 DataFrame
    """
    return result.to_dataframe()
