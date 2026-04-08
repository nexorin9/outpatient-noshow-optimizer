"""
特征矩阵模块测试
"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.python.models.feature_matrix import (
    FeatureMatrixBuilder,
    build_feature_matrix
)


def create_sample_appointments():
    """创建示例预约数据"""
    base_date = datetime(2024, 1, 1)
    data = []
    for i in range(100):
        date = base_date + timedelta(days=i % 30)
        # 构造不同患者，有些有多次预约
        patient_id = f"P{i % 20:03d}"
        # 第一次预约设为已完成，后面爽约概率逐渐升高
        if i < 20:
            status = '已完成'
            lead_days = 7
        elif i < 40:
            status = '爽约'
            lead_days = 14
        elif i < 60:
            status = '已完成'
            lead_days = 5
        else:
            status = '取消' if i % 5 == 0 else '已完成'
            lead_days = 10

        data.append({
            'patient_id': patient_id,
            'department': f"Dept{(i % 5) + 1}",
            'doctor': f"Dr{(i % 10) + 1}",
            'appointment_date': date.strftime('%Y-%m-%d'),
            'appointment_time': f"{(8 + i % 10):02d}:00",
            'status': status,
            'lead_days': lead_days
        })
    return pd.DataFrame(data)


def create_sample_master_data():
    """创建示例主数据"""
    data = []
    for d in range(1, 6):
        for doc in range(1, 3):
            data.append({
                'department_id': f"D{d}",
                'department_name': f"Dept{d}",
                'doctor_id': f"D{d}Dr{doc}",
                'doctor_name': f"Dr{(d-1)*2 + doc}",
                'avg_no_show_rate': 0.1 + (d * 0.02),
                'weekly_slots': 40 - d * 2
            })
    return pd.DataFrame(data)


def create_sample_weather():
    """创建示例天气数据"""
    base_date = datetime(2024, 1, 1)
    data = []
    for i in range(35):
        date = base_date + timedelta(days=i)
        data.append({
            'date': date.strftime('%Y-%m-%d'),
            'temperature': 15 + np.random.randn() * 10,
            'rain_probability': np.random.rand()
        })
    return pd.DataFrame(data)


class TestFeatureMatrixBuilder:
    """测试 FeatureMatrixBuilder 类"""

    def test_init(self):
        """测试初始化"""
        appointments = create_sample_appointments()
        builder = FeatureMatrixBuilder(appointments)
        assert builder.appointments is not None
        assert len(builder.appointments) == 100

    def test_patient_history_features(self):
        """测试患者历史特征构建"""
        appointments = create_sample_appointments()
        builder = FeatureMatrixBuilder(appointments)
        result = builder.patient_history_features()

        assert 'patient_noshow_count' in result.columns
        assert 'patient_noshow_rate' in result.columns
        assert 'patient_total_appointments' in result.columns
        assert 'patient_last_noshow' in result.columns

        # 验证特征值范围
        assert result['patient_noshow_count'].min() >= 0
        assert result['patient_noshow_rate'].min() >= 0
        assert result['patient_noshow_rate'].max() <= 1
        assert result['patient_total_appointments'].min() >= 1

    def test_temporal_features(self):
        """测试时间特征构建"""
        appointments = create_sample_appointments()
        builder = FeatureMatrixBuilder(appointments)
        result = builder.temporal_features()

        assert 'day_of_week' in result.columns
        assert 'is_weekend' in result.columns
        assert 'time_slot' in result.columns
        assert 'month' in result.columns
        assert 'is_holiday' in result.columns
        assert 'time_slot_morning' in result.columns
        assert 'time_slot_afternoon' in result.columns
        assert 'time_slot_evening' in result.columns

        # 验证 day_of_week 范围
        assert result['day_of_week'].min() >= 0
        assert result['day_of_week'].max() <= 6

        # 验证 is_weekend 值
        assert set(result['is_weekend'].unique()).issubset({0, 1})

    def test_temporal_features_with_time_slots(self):
        """测试时段划分"""
        appointments = pd.DataFrame([
            {'patient_id': 'P1', 'department': 'D1', 'doctor': 'Dr1',
             'appointment_date': '2024-01-01', 'appointment_time': '09:00',
             'status': '已完成', 'lead_days': 7},
            {'patient_id': 'P2', 'department': 'D1', 'doctor': 'Dr1',
             'appointment_date': '2024-01-01', 'appointment_time': '14:30',
             'status': '已完成', 'lead_days': 7},
            {'patient_id': 'P3', 'department': 'D1', 'doctor': 'Dr1',
             'appointment_date': '2024-01-01', 'appointment_time': '19:00',
             'status': '已完成', 'lead_days': 7},
        ])
        builder = FeatureMatrixBuilder(appointments)
        result = builder.temporal_features()

        assert result.loc[result['appointment_time'] == '09:00', 'time_slot_morning'].iloc[0] == 1
        assert result.loc[result['appointment_time'] == '14:30', 'time_slot_afternoon'].iloc[0] == 1
        assert result.loc[result['appointment_time'] == '19:00', 'time_slot_evening'].iloc[0] == 1

    def test_department_features_without_master(self):
        """测试科室特征（无主数据时）"""
        appointments = create_sample_appointments()
        builder = FeatureMatrixBuilder(appointments)
        result = builder.department_features()

        assert 'dept_avg_noshow_rate' in result.columns
        assert 'doctor_noshow_rate' in result.columns

        # 验证值范围
        assert result['dept_avg_noshow_rate'].min() >= 0
        assert result['dept_avg_noshow_rate'].max() <= 1
        assert result['doctor_noshow_rate'].min() >= 0
        assert result['doctor_noshow_rate'].max() <= 1

    def test_department_features_with_master(self):
        """测试科室特征（有主数据时）"""
        appointments = create_sample_appointments()
        master_data = create_sample_master_data()
        builder = FeatureMatrixBuilder(appointments, master_data)
        result = builder.department_features()

        assert 'dept_avg_noshow_rate' in result.columns
        assert 'doctor_noshow_rate' in result.columns
        assert 'dept_total_slots' in result.columns

        # 验证 dept_total_slots > 0
        assert result['dept_total_slots'].min() >= 0

    def test_weather_features_without_weather(self):
        """测试天气特征（无天气数据时）"""
        appointments = create_sample_appointments()
        builder = FeatureMatrixBuilder(appointments)
        result = builder.weather_features()

        assert 'temperature' in result.columns
        assert 'rain_probability' in result.columns
        assert 'is_rainy' in result.columns
        assert 'temperature_bucket' in result.columns

        # 无天气数据时应使用默认值
        assert result['temperature'].iloc[0] == 20.0
        assert result['rain_probability'].iloc[0] == 0.0

    def test_weather_features_with_weather(self):
        """测试天气特征（有天气数据时）"""
        appointments = create_sample_appointments()
        weather = create_sample_weather()
        builder = FeatureMatrixBuilder(appointments, weather=weather)
        result = builder.weather_features()

        assert 'temperature' in result.columns
        assert 'rain_probability' in result.columns
        assert 'is_rainy' in result.columns
        assert 'temp_bucket_cold' in result.columns
        assert 'temp_bucket_mild' in result.columns
        assert 'temp_bucket_hot' in result.columns

        # 验证 rain_probability 范围
        assert result['rain_probability'].min() >= 0
        assert result['rain_probability'].max() <= 1

    def test_build_full_matrix(self):
        """测试完整特征矩阵构建"""
        appointments = create_sample_appointments()
        master_data = create_sample_master_data()
        weather = create_sample_weather()

        builder = FeatureMatrixBuilder(appointments, master_data, weather)
        result = builder.build()

        # 验证目标变量存在
        assert '_is_noshow' in result.columns

        # 验证特征列
        expected_features = [
            'lead_days', 'patient_noshow_count', 'patient_noshow_rate',
            'patient_total_appointments', 'patient_last_noshow',
            'day_of_week', 'is_weekend', 'is_holiday',
            'time_slot_morning', 'time_slot_afternoon', 'time_slot_evening',
            'month', 'dept_avg_noshow_rate', 'doctor_noshow_rate',
            'temperature', 'rain_probability', 'is_rainy'
        ]

        for feat in expected_features:
            assert feat in result.columns, f"Missing feature: {feat}"

    def test_get_feature_names(self):
        """测试获取特征名称"""
        appointments = create_sample_appointments()
        builder = FeatureMatrixBuilder(appointments)
        names = builder.get_feature_names()

        assert isinstance(names, list)
        assert len(names) > 0
        assert 'lead_days' in names
        assert 'patient_noshow_rate' in names

    def test_holiday_detection(self):
        """测试节假日检测"""
        appointments = pd.DataFrame([
            # 国庆期间
            {'patient_id': 'P1', 'department': 'D1', 'doctor': 'Dr1',
             'appointment_date': '2024-10-03', 'appointment_time': '09:00',
             'status': '已完成', 'lead_days': 7},
            # 普通工作日
            {'patient_id': 'P2', 'department': 'D1', 'doctor': 'Dr1',
             'appointment_date': '2024-03-15', 'appointment_time': '09:00',
             'status': '已完成', 'lead_days': 7},
        ])
        builder = FeatureMatrixBuilder(appointments)
        result = builder.temporal_features()

        # 10月3日应为节假日
        assert result.loc[result['patient_id'] == 'P1', 'is_holiday'].iloc[0] == 1
        # 3月15日不是节假日
        assert result.loc[result['patient_id'] == 'P2', 'is_holiday'].iloc[0] == 0

    def test_temperature_bucket(self):
        """测试温度区间划分"""
        appointments = pd.DataFrame([
            {'patient_id': 'P1', 'department': 'D1', 'doctor': 'Dr1',
             'appointment_date': '2024-01-01', 'appointment_time': '09:00',
             'status': '已完成', 'lead_days': 7},
        ])
        weather = pd.DataFrame([
            {'date': '2024-01-01', 'temperature': 5.0, 'rain_probability': 0.2},
        ])

        builder = FeatureMatrixBuilder(appointments, weather=weather)
        result = builder.weather_features()

        # 5度应该是 cold
        assert result.loc[result['patient_id'] == 'P1', 'temperature_bucket'].iloc[0] == 'cold'


class TestBuildFeatureMatrixFunction:
    """测试快捷函数 build_feature_matrix"""

    def test_build_feature_matrix_function(self):
        """测试快捷函数"""
        appointments = create_sample_appointments()
        result = build_feature_matrix(appointments)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(appointments)
        assert '_is_noshow' in result.columns

    def test_build_feature_matrix_with_all_data(self):
        """测试快捷函数（带全部数据）"""
        appointments = create_sample_appointments()
        master_data = create_sample_master_data()
        weather = create_sample_weather()

        result = build_feature_matrix(appointments, master_data, weather)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(appointments)
        assert '_is_noshow' in result.columns


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
