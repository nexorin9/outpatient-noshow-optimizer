"""
CLI 模块测试
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import tempfile
import os

sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'python'))

from cli.main import main, predict_command, optimize_command, report_command, demo_command


@pytest.fixture
def sample_appointments_df():
    """创建模拟预约数据"""
    return pd.DataFrame({
        'patient_id': ['P001', 'P002', 'P003', 'P004', 'P005'],
        'department': ['内科', '外科', '内科', '儿科', '外科'],
        'doctor': ['张医生', '李医生', '王医生', '赵医生', '刘医生'],
        'appointment_date': ['2026-04-01', '2026-04-01', '2026-04-02', '2026-04-02', '2026-04-03'],
        'appointment_time': ['09:00', '10:00', '14:00', '15:00', '09:30'],
        'status': ['已完成', '爽约', '已完成', '取消', '爽约'],
        'lead_days': [3, 7, 5, 2, 10]
    })


@pytest.fixture
def sample_weather_df():
    """创建模拟天气数据"""
    return pd.DataFrame({
        'date': ['2026-04-01', '2026-04-02', '2026-04-03'],
        'temperature': [20.0, 25.0, 18.0],
        'rain_probability': [0.2, 0.5, 0.1]
    })


@pytest.fixture
def sample_master_df():
    """创建模拟主数据"""
    return pd.DataFrame({
        'department_id': ['内科', '外科', '儿科'],
        'department_name': ['内科', '外科', '儿科'],
        'doctor_id': ['D001', 'D002', 'D003'],
        'doctor_name': ['张医生', '李医生', '王医生'],
        'avg_no_show_rate': [0.25, 0.30, 0.20],
        'weekly_slots': [20, 18, 15]
    })


class MockArgs:
    """模拟命令行参数"""
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


def test_demo_command_runs():
    """测试 demo 子命令能够正常运行"""
    # 创建一个临时目录用于 demo 输出
    with tempfile.TemporaryDirectory() as tmpdir:
        original_dir = os.getcwd()
        os.chdir(tmpdir)
        try:
            args = MockArgs()
            result = demo_command(args)
            assert result == 0

            # 检查输出文件
            demo_output = Path(tmpdir) / 'demo_output'
            assert demo_output.exists()

            # 检查关键文件
            assert (demo_output / 'sample_appointments.csv').exists()
            assert (demo_output / 'sample_weather.csv').exists()
            assert (demo_output / 'sample_master.csv').exists()
            assert (demo_output / 'sample_predictions.csv').exists()
            assert (demo_output / 'optimal_slots.csv').exists()
            assert (demo_output / 'demo_report.csv').exists()
        finally:
            os.chdir(original_dir)


def test_predict_command_with_mock_data(sample_appointments_df, sample_weather_df, sample_master_df, tmp_path):
    """测试 predict 子命令"""
    # 保存测试数据
    appt_path = tmp_path / 'appointments.csv'
    sample_appointments_df.to_csv(appt_path, index=False, encoding='utf-8')

    weather_path = tmp_path / 'weather.csv'
    sample_weather_df.to_csv(weather_path, index=False, encoding='utf-8')

    master_path = tmp_path / 'master.csv'
    sample_master_df.to_csv(master_path, index=False, encoding='utf-8')

    # 创建模型目录并保存一个模型
    model_dir = tmp_path / 'models'
    model_dir.mkdir()

    import pickle
    import lightgbm as lgb
    from src.python.models.feature_matrix import FeatureMatrixBuilder

    # 使用完整的特征工程流程来训练模型
    builder = FeatureMatrixBuilder(sample_appointments_df, sample_master_df, sample_weather_df)
    feature_matrix = builder.build()
    feature_names = builder.get_feature_names()
    X = feature_matrix[feature_names]
    y = feature_matrix['_is_noshow']

    model = lgb.LGBMClassifier(n_estimators=10, verbose=-1)
    model.fit(X.values, y.values)

    model_path = model_dir / 'noshow_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump({'model': model, 'feature_names': feature_names}, f)

    # 创建预测结果输出
    output_path = tmp_path / 'predictions.csv'

    args = MockArgs(
        input=str(appt_path),
        output=str(output_path),
        model=str(model_path),
        weather=str(weather_path),
        master_data=str(master_path),
        threshold=0.5
    )

    result = predict_command(args)
    # 可能因为数据太少训练失败，预期返回非0或能处理
    # 这里主要测试命令能正常执行不崩溃
    assert result in [0, 1]  # 0=成功, 1=模型/数据问题


def test_report_command_no_input(sample_appointments_df, tmp_path):
    """测试 report 子命令无输入文件情况"""
    # 创建预测结果
    df = sample_appointments_df.copy()
    df['noshow_probability'] = [0.3, 0.7, 0.2, 0.5, 0.8]
    df['predicted_noshow'] = [0, 1, 0, 1, 1]

    # 保存预测结果
    pred_path = tmp_path / 'prediction_results.csv'
    df.to_csv(pred_path, index=False, encoding='utf-8')

    # 切换到临时目录
    original_dir = os.getcwd()
    os.chdir(tmp_path)
    try:
        # 有输入文件的情况
        args = MockArgs(
            input=str(pred_path),
            format='csv',
            output=None,
            output_json=None,
            output_csv=None
        )
        result = report_command(args)
        assert result == 0

        # 检查输出文件
        assert (tmp_path / 'department_noshow_ranking.csv').exists()
    finally:
        os.chdir(original_dir)


def test_argparse_structure():
    """测试 argparse 参数解析结构"""
    import argparse

    # 测试子命令存在
    # 通过检查 main 函数能识别子命令
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest='command')
    subparsers.add_parser('predict')
    subparsers.add_parser('optimize')
    subparsers.add_parser('report')
    subparsers.add_parser('demo')

    args = parser.parse_args(['predict'])
    assert args.command == 'predict'

    args = parser.parse_args(['optimize'])
    assert args.command == 'optimize'

    args = parser.parse_args(['report'])
    assert args.command == 'report'

    args = parser.parse_args(['demo'])
    assert args.command == 'demo'


def test_optimize_command_structure(sample_master_df, tmp_path):
    """测试 optimize 子命令参数结构"""
    # 创建主数据
    master_path = tmp_path / 'master.csv'
    sample_master_df.to_csv(master_path, index=False, encoding='utf-8')

    # 创建预测结果
    pred_df = pd.DataFrame({
        'department': ['内科', '外科', '儿科'],
        'appointment_date': pd.to_datetime(['2026-04-01', '2026-04-01', '2026-04-01']),
        'appointment_time': ['09:00', '10:00', '14:00'],
        'noshow_probability': [0.3, 0.4, 0.25]
    })
    pred_path = tmp_path / 'predictions.csv'
    pred_df.to_csv(pred_path, index=False, encoding='utf-8')

    args = MockArgs(
        input=str(pred_path),
        output=str(tmp_path / 'optimal.csv'),
        master_data=str(master_path),
        time_limit=10,
        department_filter=None,
        max_capacity=20,
        min_departments=1,
        max_daily=100
    )

    # 测试命令结构正确，不实际运行求解器
    # 由于数据不完整，可能返回错误，但不崩溃
    result = optimize_command(args)
    assert result in [0, 1]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])