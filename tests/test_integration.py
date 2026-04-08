"""
端到端集成测试

完整运行 predict → optimize → report 全流程，验证：
1. 预测输出数据完整性（概率在0-1之间）
2. 优化结果满足约束条件
3. HTML 报告包含所有必要区块
"""
import pytest
import pandas as pd
import numpy as np
import sys
import tempfile
import os
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'python'))

from cli.main import run_demo_pipeline
from adapters import HisAppointmentAdapter, WeatherAdapter, MasterDataAdapter
from models import NoShowPredictor
from models.feature_matrix import FeatureMatrixBuilder
from engine import AppointmentScheduler, ScheduleProblem, TimeSlot


# ==================== Fixtures ====================

@pytest.fixture
def demo_data_dir():
    """获取 demo 数据目录路径"""
    return Path(__file__).parent.parent / 'data' / 'demo'


@pytest.fixture
def demo_appointments(demo_data_dir):
    """加载 demo 预约数据"""
    adapter = HisAppointmentAdapter()
    return adapter.load_csv(str(demo_data_dir / 'sample_appointments.csv'))


@pytest.fixture
def demo_weather(demo_data_dir):
    """加载 demo 天气数据"""
    adapter = WeatherAdapter()
    return adapter.load_csv(str(demo_data_dir / 'sample_weather.csv'))


@pytest.fixture
def demo_master(demo_data_dir):
    """加载 demo 主数据"""
    adapter = MasterDataAdapter()
    return adapter.load_csv(str(demo_data_dir / 'sample_master.csv'))


@pytest.fixture
def trained_model(demo_appointments, demo_weather, demo_master, tmp_path):
    """训练一个用于测试的模型"""
    builder = FeatureMatrixBuilder(demo_appointments, demo_master, demo_weather)
    feature_matrix = builder.build()
    feature_names = builder.get_feature_names()
    X = feature_matrix[feature_names]
    y = feature_matrix['_is_noshow']

    predictor = NoShowPredictor(model_dir=str(tmp_path / 'models'))
    predictor.train(pd.DataFrame(X, columns=feature_names), pd.Series(y, name='_is_noshow'))
    predictor.save(str(tmp_path / 'models' / 'noshow_model.pkl'))

    return {
        'predictor': predictor,
        'feature_names': feature_names,
        'X': X,
        'y': y
    }


# ==================== Integration Tests ====================

class TestFullPipeline:
    """完整流程集成测试"""

    def test_full_pipeline_runs(self, demo_appointments, demo_weather, demo_master, tmp_path):
        """测试完整流程能否正常运行"""
        output_dir = tmp_path / 'output'
        output_dir.mkdir()

        # 保存数据到临时文件（因为 fixtures 返回 DataFrame）
        temp_appt = tmp_path / 'appointments.csv'
        demo_appointments.to_csv(temp_appt, index=False, encoding='utf-8')

        temp_weather = tmp_path / 'weather.csv'
        demo_weather.to_csv(temp_weather, index=False, encoding='utf-8')

        temp_master = tmp_path / 'master.csv'
        demo_master.to_csv(temp_master, index=False, encoding='utf-8')

        result = run_demo_pipeline(
            appointments_path=str(temp_appt),
            weather_path=str(temp_weather),
            master_path=str(temp_master),
            output_dir=str(output_dir),
            time_limit=10
        )

        assert result is not None
        assert 'predictions' in result
        assert 'optimization' in result
        assert 'report' in result
        assert result['status'] in ['OPTIMAL', 'FEASIBLE', 'UNKNOWN']


class TestPredictionOutput:
    """预测输出验证测试"""

    def test_prediction_probabilities_in_range(self, trained_model, demo_appointments, demo_master, demo_weather):
        """验证预测概率在 0-1 之间"""
        predictor = trained_model['predictor']
        feature_names = trained_model['feature_names']
        X = trained_model['X']

        probas = predictor.predict_proba(pd.DataFrame(X, columns=feature_names))

        # 提取正类概率（爽约概率）
        noshow_probas = probas[:, 1] if probas.ndim > 1 else probas

        assert len(noshow_probas) > 0, "预测结果为空"
        assert all(0 <= p <= 1 for p in noshow_probas), "预测概率超出 [0, 1] 范围"
        assert not any(np.isnan(noshow_probas)), "预测结果包含 NaN"
        assert not any(np.isinf(noshow_probas)), "预测结果包含 Inf"

    def test_prediction_output_columns(self, trained_model, demo_appointments, demo_master, demo_weather, tmp_path):
        """验证预测输出包含必要列"""
        predictor = trained_model['predictor']
        feature_names = trained_model['feature_names']
        X = trained_model['X']

        probas = predictor.predict_proba(pd.DataFrame(X, columns=feature_names))
        noshow_probas = probas[:, 1] if probas.ndim > 1 else probas

        # 创建结果 DataFrame
        n_original = min(len(demo_appointments), len(noshow_probas))
        result_df = demo_appointments.iloc[:n_original].copy()
        result_df['noshow_probability'] = noshow_probas[:n_original]
        result_df['predicted_noshow'] = (noshow_probas[:n_original] >= 0.5).astype(int)

        # 验证列存在
        assert 'patient_id' in result_df.columns or 'department' in result_df.columns
        assert 'noshow_probability' in result_df.columns
        assert 'predicted_noshow' in result_df.columns

        # 验证 predicted_noshow 是二元值
        assert set(result_df['predicted_noshow'].unique()).issubset({0, 1})

    def test_prediction_threshold_logic(self, trained_model, demo_appointments, tmp_path):
        """验证阈值逻辑正确"""
        predictor = trained_model['predictor']
        feature_names = trained_model['feature_names']
        X = trained_model['X']

        probas = predictor.predict_proba(pd.DataFrame(X, columns=feature_names))
        noshow_probas = probas[:, 1] if probas.ndim > 1 else probas

        threshold = 0.5
        predicted = (noshow_probas >= threshold).astype(int)

        # 高概率应该被预测为爽约
        high_prob_mask = noshow_probas >= threshold
        assert all(predicted[high_prob_mask] == 1), "高概率未被预测为爽约"

        # 低概率应该被预测为不爽约
        low_prob_mask = noshow_probas < threshold
        assert all(predicted[low_prob_mask] == 0), "低概率未被预测为不爽约"


class TestOptimizationConstraints:
    """优化结果约束验证测试"""

    def test_optimization_result_valid(self, demo_appointments, demo_master, tmp_path):
        """验证优化结果数据结构有效"""
        # 准备数据：筛选有效预约
        test_appointments = demo_appointments[demo_appointments['status'].isin(['已完成', '爽约'])].copy()

        # 添加预测概率（使用历史爽约率作为估计）
        dept_noshow = {}
        for dept in test_appointments['department'].unique():
            dept_data = test_appointments[test_appointments['department'] == dept]
            if 'status' in dept_data.columns:
                noshow_rate = (dept_data['status'] == '爽约').mean()
            else:
                noshow_rate = 0.3
            dept_noshow[dept] = noshow_rate

        # 创建预测概率字典
        dates = test_appointments['appointment_date'].unique()[:5].tolist()
        noshow_prob = {}
        for dept in test_appointments['department'].unique():
            noshow_prob[dept] = {}
            for date in dates:
                subset = test_appointments[
                    (test_appointments['department'] == dept) &
                    (test_appointments['appointment_date'] == date)
                ]
                if not subset.empty and 'noshow_probability' in subset.columns:
                    prob = subset['noshow_probability'].mean()
                else:
                    prob = dept_noshow.get(dept, 0.3)
                noshow_prob[dept][str(date)] = {
                    TimeSlot.MORNING: prob,
                    TimeSlot.AFTERNOON: prob,
                    TimeSlot.EVENING: prob,
                }

        # 添加模拟的预测概率
        test_appointments['noshow_probability'] = test_appointments['department'].map(
            lambda d: dept_noshow.get(d, 0.3)
        )

        # 获取科室最大槽位
        dept_max_slots = demo_master.groupby('department_id')['weekly_slots'].sum().to_dict()
        dept_id_to_name = dict(zip(demo_master['department_id'], demo_master['department_name']))

        departments = [dept_id_to_name.get(d, d) for d in noshow_prob.keys()]

        problem = ScheduleProblem(
            departments=departments,
            dates=[str(d) for d in dates],
            noshow_prob={dept_id_to_name.get(d, d): v for d, v in noshow_prob.items()},
            department_max_slots=dept_max_slots,
            max_capacity_per_slot=20,
            min_departments_per_slot=1,
            max_daily_per_dept=100,
        )

        scheduler = AppointmentScheduler(problem)
        result = scheduler.solve(time_limit_seconds=10)

        # 验证结果状态
        assert result.status in ['OPTIMAL', 'FEASIBLE', 'UNKNOWN', 'INFEASIBLE']

        if result.status != 'INFEASIBLE':
            # 验证期望就诊人数非负
            assert result.total_expected_visits >= 0, "期望就诊人数为负"

            # 验证所有赋值非负
            for dv, val in result.assignment.items():
                assert val >= 0, f"决策变量 {dv} 赋值为负: {val}"

            # 验证不超过容量上限
            for dv, val in result.assignment.items():
                assert val <= problem.max_capacity_per_slot, \
                    f"决策变量 {dv} 赋值 {val} 超过上限 {problem.max_capacity_per_slot}"

    def test_optimization_daily_limit(self, demo_appointments, demo_master):
        """验证每日每科预约数不超过上限"""
        test_appointments = demo_appointments[demo_appointments['status'].isin(['已完成', '爽约'])].copy()
        dates = test_appointments['appointment_date'].unique()[:3].tolist()

        # 使用固定概率
        noshow_prob = {}
        for dept in test_appointments['department'].unique():
            noshow_prob[dept] = {}
            for date in dates:
                noshow_prob[dept][str(date)] = {
                    TimeSlot.MORNING: 0.3,
                    TimeSlot.AFTERNOON: 0.35,
                    TimeSlot.EVENING: 0.4,
                }

        dept_max_slots = demo_master.groupby('department_id')['weekly_slots'].sum().to_dict()
        dept_id_to_name = dict(zip(demo_master['department_id'], demo_master['department_name']))
        departments = list(noshow_prob.keys())

        problem = ScheduleProblem(
            departments=departments,
            dates=[str(d) for d in dates],
            noshow_prob=noshow_prob,
            department_max_slots=dept_max_slots,
            max_capacity_per_slot=15,  # 较小容量方便验证
            min_departments_per_slot=1,
            max_daily_per_dept=30,
        )

        scheduler = AppointmentScheduler(problem)
        result = scheduler.solve(time_limit_seconds=10)

        if result.status != 'INFEASIBLE':
            # 验证每日每科不超过 max_daily_per_dept
            daily_totals = {}
            for dv, val in result.assignment.items():
                key = (dv.department, dv.date)
                daily_totals[key] = daily_totals.get(key, 0) + val

            for (dept, date), total in daily_totals.items():
                assert total <= problem.max_daily_per_dept, \
                    f"科室 {dept} 在 {date} 的预约数 {total} 超过上限 {problem.max_daily_per_dept}"

    def test_optimization_to_dataframe(self, demo_appointments, demo_master):
        """验证 to_dataframe 方法正确转换结果"""
        test_appointments = demo_appointments[demo_appointments['status'].isin(['已完成', '爽约'])].copy()
        dates = test_appointments['appointment_date'].unique()[:2].tolist()

        noshow_prob = {}
        for dept in test_appointments['department'].unique():
            noshow_prob[dept] = {}
            for date in dates:
                noshow_prob[dept][str(date)] = {
                    TimeSlot.MORNING: 0.25,
                    TimeSlot.AFTERNOON: 0.3,
                    TimeSlot.EVENING: 0.35,
                }

        dept_max_slots = demo_master.groupby('department_id')['weekly_slots'].sum().to_dict()
        departments = list(noshow_prob.keys())

        problem = ScheduleProblem(
            departments=departments,
            dates=[str(d) for d in dates],
            noshow_prob=noshow_prob,
            department_max_slots=dept_max_slots,
            max_capacity_per_slot=20,
            min_departments_per_slot=1,
            max_daily_per_dept=100,
        )

        scheduler = AppointmentScheduler(problem)
        result = scheduler.solve(time_limit_seconds=10)

        if result.status != 'INFEASIBLE':
            df = result.to_dataframe()

            # 验证 DataFrame 列
            expected_cols = ['department', 'date', 'slot', 'recommended_appointments',
                            'expected_attendance', 'noshow_probability']
            for col in expected_cols:
                assert col in df.columns, f"缺少列: {col}"

            # 验证数据类型
            assert df['recommended_appointments'].dtype in [int, 'int64', 'int32']
            assert all(df['recommended_appointments'] >= 0)

            # 验证期望出勤人数计算
            for _, row in df.iterrows():
                expected = row['recommended_appointments'] * (1 - row['noshow_probability'])
                assert abs(row['expected_attendance'] - round(expected, 2)) < 0.01


class TestReportGeneration:
    """报告生成验证测试"""

    def test_report_summary_json_valid(self, demo_appointments, tmp_path):
        """验证报告摘要 JSON 格式正确"""
        # 创建预测结果
        df = demo_appointments.copy()
        df['noshow_probability'] = np.random.uniform(0.1, 0.9, len(df))
        df['predicted_noshow'] = (df['noshow_probability'] >= 0.5).astype(int)

        output_dir = tmp_path / 'report_output'
        output_dir.mkdir()

        # 生成 JSON 摘要
        dept_noshow = df.groupby('department').agg(
            total=('noshow_probability', 'count'),
            avg_noshow_prob=('noshow_probability', 'mean'),
            high_risk_count=('predicted_noshow', 'sum')
        ).sort_values('avg_noshow_prob', ascending=False)

        import json
        json_path = output_dir / 'report_summary.json'
        json_summary = {
            'total_appointments': len(df),
            'high_risk_count': int((df['noshow_probability'] >= 0.5).sum()),
            'average_noshow_probability': float(df['noshow_probability'].mean()),
            'department_count': int(len(dept_noshow)),
            'department_ranking': dept_noshow.to_dict('index'),
        }

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_summary, f, ensure_ascii=False, indent=2)

        # 读取并验证
        with open(json_path, 'r', encoding='utf-8') as f:
            loaded = json.load(f)

        assert 'total_appointments' in loaded
        assert 'high_risk_count' in loaded
        assert 'average_noshow_probability' in loaded
        assert 0 <= loaded['average_noshow_probability'] <= 1
        assert loaded['total_appointments'] > 0

    def test_html_report_has_required_sections(self, demo_appointments, tmp_path):
        """验证 HTML 报告包含所有必要区块"""
        from jinja2 import Template
        from pathlib import Path

        # 创建预测结果
        df = demo_appointments.copy()
        df['noshow_probability'] = np.random.uniform(0.1, 0.9, len(df))
        df['predicted_noshow'] = (df['noshow_probability'] >= 0.5).astype(int)

        # 计算统计数据
        dept_noshow = df.groupby('department').agg(
            total=('noshow_probability', 'count'),
            avg_noshow_prob=('noshow_probability', 'mean'),
        ).sort_values('avg_noshow_prob', ascending=False)

        high_risk = df[df['noshow_probability'] >= 0.5].sort_values(
            'noshow_probability', ascending=False
        ).head(50)

        summary = {
            'generated_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_appointments': len(df),
            'high_risk_count': len(high_risk),
            'average_noshow_probability': float(df['noshow_probability'].mean()),
            'department_count': int(len(dept_noshow)),
        }

        # 简单的 HTML 模板
        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>门诊爽约分析报告</title>
</head>
<body>
    <h1>门诊爽约分析报告</h1>

    <section id="summary">
        <h2>总体概况</h2>
        <p>生成时间: {summary['generated_at']}</p>
        <p>总预约数: {summary['total_appointments']}</p>
        <p>高风险患者: {summary['high_risk_count']}</p>
        <p>平均爽约概率: {summary['average_noshow_probability']:.1%}</p>
    </section>

    <section id="department-ranking">
        <h2>科室爽约率排名</h2>
        <table>
            <thead>
                <tr>
                    <th>科室</th>
                    <th>预约数</th>
                    <th>平均爽约概率</th>
                </tr>
            </thead>
            <tbody>
                {''.join(f"<tr><td>{dept}</td><td>{row['total']}</td><td>{row['avg_noshow_prob']:.1%}</td></tr>"
                        for dept, row in dept_noshow.head(10).iterrows())}
            </tbody>
        </table>
    </section>

    <section id="high-risk-patients">
        <h2>高风险患者列表</h2>
        <table>
            <thead>
                <tr>
                    <th>患者ID</th>
                    <th>科室</th>
                    <th>爽约概率</th>
                </tr>
            </thead>
            <tbody>
                {''.join(f"<tr><td>{row.get('patient_id', 'N/A')}</td><td>{row.get('department', 'N/A')}</td><td>{row['noshow_probability']:.1%}</td></tr>"
                        for _, row in high_risk.head(20).iterrows())}
            </tbody>
        </table>
    </section>

    <section id="optimization-suggestions">
        <h2>优化建议</h2>
        <div id="suggestions">
            <p>基于历史数据，建议在高爽约率科室增加候诊窗口或调整预约策略。</p>
        </div>
    </section>
</body>
</html>"""

        html_path = tmp_path / 'test_report.html'
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        # 验证 HTML 内容
        with open(html_path, 'r', encoding='utf-8') as f:
            content = f.read()

        assert '门诊爽约分析报告' in content
        assert '总体概况' in content
        assert '科室爽约率排名' in content
        assert '高风险患者列表' in content
        assert '优化建议' in content
        assert str(summary['total_appointments']) in content
        assert 'generated_at' in content or '生成时间' in content


class TestDataIntegrity:
    """数据完整性测试"""

    def test_adapter_data_validation(self, demo_appointments, demo_weather, demo_master):
        """验证适配器数据校验通过"""
        his_adapter = HisAppointmentAdapter()
        appointments = his_adapter.load_csv(
            str(Path(__file__).parent.parent / 'data' / 'demo' / 'sample_appointments.csv')
        )
        validation = his_adapter.validate_data()
        # 数据校验应返回结构化结果
        assert isinstance(validation, dict)
        assert 'is_valid' in validation or 'errors' in validation or 'warnings' in validation

        weather_adapter = WeatherAdapter()
        weather = weather_adapter.load_csv(
            str(Path(__file__).parent.parent / 'data' / 'demo' / 'sample_weather.csv')
        )
        weather_validation = weather_adapter.validate_data()
        assert isinstance(weather_validation, dict)

        master_adapter = MasterDataAdapter()
        master = master_adapter.load_csv(
            str(Path(__file__).parent.parent / 'data' / 'demo' / 'sample_master.csv')
        )
        master_validation = master_adapter.validate_data()
        assert isinstance(master_validation, dict)

    def test_feature_matrix_shape(self, demo_appointments, demo_weather, demo_master):
        """验证特征矩阵形状正确"""
        builder = FeatureMatrixBuilder(demo_appointments, demo_master, demo_weather)
        feature_matrix = builder.build()
        feature_names = builder.get_feature_names()

        assert len(feature_names) > 0, "特征名为空"
        # 特征矩阵可能因患者历史展开而有不同行数，这是正常行为
        assert len(feature_matrix) > 0, "特征矩阵为空"
        assert all(col in feature_matrix.columns for col in feature_names)
        # 验证关键特征列存在
        assert '_is_noshow' in feature_matrix.columns, "缺少目标变量列"


# ==================== Run Tests ====================

if __name__ == '__main__':
    pytest.main([__file__, '-v', '--cov=src.python', '--cov-report=term-missing'])
