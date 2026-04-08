"""
特征工程模块
构建机器学习特征矩阵：patient_history_features、temporal_features、department_features、weather_features
"""
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, Tuple
from datetime import datetime


class FeatureMatrixBuilder:
    """特征矩阵构建器"""

    def __init__(self,
                 appointments: pd.DataFrame,
                 master_data: Optional[pd.DataFrame] = None,
                 weather: Optional[pd.DataFrame] = None):
        """
        初始化特征矩阵构建器

        Args:
            appointments: 预约记录 DataFrame（须包含 patient_id, department, doctor,
                         appointment_date, appointment_time, status, lead_days）
            master_data: 科室/医生主数据 DataFrame（可选）
            weather: 天气数据 DataFrame（可选）
        """
        self.appointments = appointments.copy()
        self.master_data = master_data
        self.weather = weather

        # 确保 appointment_date 是 datetime 类型
        if 'appointment_date' in self.appointments.columns:
            self.appointments['appointment_date'] = pd.to_datetime(
                self.appointments['appointment_date']
            )

        # 确保 lead_days 是数值型
        if 'lead_days' in self.appointments.columns:
            self.appointments['lead_days'] = pd.to_numeric(
                self.appointments['lead_days'], errors='coerce'
            ).fillna(0).astype(int)

        # 目标变量：爽约=1，未爽约=0
        self.appointments['_is_noshow'] = (
            self.appointments['status'] == '爽约'
        ).astype(int)

    def patient_history_features(self) -> pd.DataFrame:
        """
        构建患者历史特征

        Returns:
            包含以下特征的 DataFrame:
            - patient_noshow_count: 该患者历史爽约次数
            - patient_noshow_rate: 该患者历史爽约率
            - patient_total_appointments: 该患者历史预约总数
            - patient_last_noshow: 上次是否爽约
        """
        df = self.appointments.copy()

        # 按 patient_id 分组计算历史特征
        patient_stats = df.groupby('patient_id').agg(
            patient_noshow_count=('_is_noshow', 'sum'),
            patient_total_appointments=('_is_noshow', 'count'),
        ).reset_index()

        # 计算爽约率
        patient_stats['patient_noshow_rate'] = (
            patient_stats['patient_noshow_count'] /
            patient_stats['patient_total_appointments']
        ).fillna(0)

        # 判断上次是否爽约（按日期排序后取上一个）
        df_sorted = df.sort_values(['patient_id', 'appointment_date', 'appointment_time'])
        df_sorted['_prev_noshow'] = df_sorted.groupby('patient_id')['_is_noshow'].shift(1)
        patient_last_noshow = df_sorted.groupby('patient_id')['_prev_noshow'].last().reset_index()
        patient_last_noshow.columns = ['patient_id', 'patient_last_noshow']
        patient_last_noshow['patient_last_noshow'] = patient_last_noshow['patient_last_noshow'].fillna(0).astype(int)

        # 合并特征
        patient_features = patient_stats.merge(
            patient_last_noshow, on='patient_id', how='left'
        )
        patient_features['patient_last_noshow'] = patient_features['patient_last_noshow'].fillna(0).astype(int)

        # 合并回原数据
        result = df.merge(
            patient_features[['patient_id', 'patient_noshow_count', 'patient_noshow_rate',
                              'patient_total_appointments', 'patient_last_noshow']],
            on='patient_id', how='left'
        )

        # 填充新患者（无历史记录）的默认值
        result['patient_noshow_count'] = result['patient_noshow_count'].fillna(0).astype(int)
        result['patient_noshow_rate'] = result['patient_noshow_rate'].fillna(0.0)
        result['patient_total_appointments'] = result['patient_total_appointments'].fillna(1).astype(int)
        result['patient_last_noshow'] = result['patient_last_noshow'].fillna(0).astype(int)

        return result

    def temporal_features(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        构建时间特征

        Args:
            df: 可选，输入已经过 patient_history_features 处理的数据

        Returns:
            包含以下特征的 DataFrame:
            - lead_days: 预约提前天数（原始特征）
            - day_of_week: 星期几（0=周一，6=周日）
            - is_weekend: 是否周末
            - time_slot: 时段（morning/afternoon/evening）
            - month: 月份
            - is_holiday: 是否节假日（简化判断：国庆/春节前后）
        """
        if df is None:
            df = self.appointments.copy()

        # 确保日期类型
        if not pd.api.types.is_datetime64_any_dtype(df['appointment_date']):
            df['appointment_date'] = pd.to_datetime(df['appointment_date'])

        # 星期几
        df['day_of_week'] = df['appointment_date'].dt.dayofweek

        # 是否周末
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

        # 时段（基于 appointment_time）
        def parse_time_slot(time_str):
            if pd.isna(time_str):
                return 'unknown'
            try:
                hour = int(str(time_str).split(':')[0])
                if 8 <= hour < 12:
                    return 'morning'
                elif 12 <= hour < 18:
                    return 'afternoon'
                else:
                    return 'evening'
            except (ValueError, IndexError):
                return 'unknown'

        df['time_slot'] = df['appointment_time'].apply(parse_time_slot)

        # 月份
        df['month'] = df['appointment_date'].dt.month

        # 简化节假日判断（国庆10月1-7，春节1-2月各7天）
        def is_holiday_simple(date):
            month = date.month
            day = date.day
            # 国庆
            if month == 10 and 1 <= day <= 7:
                return 1
            # 春节（简化：1-2月各取5天）
            if month in [1, 2] and 1 <= day <= 5:
                return 1
            return 0

        df['is_holiday'] = df['appointment_date'].apply(is_holiday_simple)

        # 时间段独热编码
        for slot in ['morning', 'afternoon', 'evening', 'unknown']:
            df[f'time_slot_{slot}'] = (df['time_slot'] == slot).astype(int)

        return df

    def department_features(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        构建科室特征

        Args:
            df: 可选，输入已经过 temporal_features 处理的数据

        Returns:
            包含以下特征的 DataFrame:
            - dept_avg_noshow_rate: 科室平均爽约率（来自主数据或计算）
            - doctor_noshow_rate: 医生历史爽约率
            - dept_total_slots: 科室周总槽位数（来自主数据）
        """
        if df is None:
            df = self.appointments.copy()

        # 从主数据获取科室特征（若提供）
        if self.master_data is not None:
            # 获取每个医生的爽约率（保留 doctor_name 用于匹配）
            doctor_noshow = self.master_data[['doctor_id', 'doctor_name', 'avg_no_show_rate', 'weekly_slots', 'department_id']].copy()
            doctor_noshow.columns = ['doctor_id', 'doctor_name', 'doctor_noshow_rate', 'doctor_weekly_slots', 'department_id']

            # 科室平均爽约率
            dept_stats = doctor_noshow.groupby('department_id').agg(
                dept_avg_noshow_rate=('doctor_noshow_rate', 'mean'),
                dept_total_slots=('doctor_weekly_slots', 'sum')
            ).reset_index()

            # 需要通过 doctor 或 department 名称匹配
            # 先尝试通过 department 名称匹配
            if 'department' in df.columns:
                # 创建 department -> department_id 的映射
                dept_mapping = self.master_data.drop_duplicates('department_id')[
                    ['department_id', 'department_name']
                ]
                df = df.merge(dept_mapping, left_on='department', right_on='department_name', how='left')
                df = df.merge(dept_stats, on='department_id', how='left')

            # 合并医生特征（通过 doctor 名称匹配）
            if 'doctor' in df.columns and 'doctor_name' in doctor_noshow.columns:
                df = df.merge(
                    doctor_noshow[['doctor_name', 'doctor_noshow_rate', 'doctor_weekly_slots']],
                    left_on='doctor', right_on='doctor_name', how='left'
                )
        else:
            # 无主数据时，从预约记录计算科室爽约率
            dept_stats = df.groupby('department').agg(
                dept_noshow_count=('_is_noshow', 'sum'),
                dept_total=('_is_noshow', 'count')
            ).reset_index()
            dept_stats['dept_avg_noshow_rate'] = dept_stats['dept_noshow_count'] / dept_stats['dept_total']
            df = df.merge(dept_stats[['department', 'dept_avg_noshow_rate']], on='department', how='left')

            # 医生爽约率
            doctor_stats = df.groupby('doctor').agg(
                doctor_noshow_count=('_is_noshow', 'sum'),
                doctor_total=('_is_noshow', 'count')
            ).reset_index()
            doctor_stats['doctor_noshow_rate'] = doctor_stats['doctor_noshow_count'] / doctor_stats['doctor_total']
            df = df.merge(doctor_stats[['doctor', 'doctor_noshow_rate']], on='doctor', how='left')

        # 填充缺失值
        if 'dept_avg_noshow_rate' in df.columns:
            df['dept_avg_noshow_rate'] = df['dept_avg_noshow_rate'].fillna(0.0)
        if 'doctor_noshow_rate' in df.columns:
            df['doctor_noshow_rate'] = df['doctor_noshow_rate'].fillna(0.0)
        if 'dept_total_slots' in df.columns:
            df['dept_total_slots'] = df['dept_total_slots'].fillna(0).astype(int)
        if 'doctor_weekly_slots' in df.columns:
            df['doctor_weekly_slots'] = df['doctor_weekly_slots'].fillna(0).astype(int)

        return df

    def weather_features(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        构建天气特征

        Args:
            df: 可选，输入已经过 department_features 处理的数据

        Returns:
            包含以下特征的 DataFrame:
            - temperature: 温度
            - rain_probability: 降雨概率
            - is_rainy: 是否可能降雨（rain_probability > 0.5）
            - temperature_bucket: 温度区间（cold/mild/hot）
        """
        if df is None:
            df = self.appointments.copy()

        if self.weather is None:
            # 无天气数据时，添加默认列
            df['temperature'] = 20.0
            df['rain_probability'] = 0.0
            df['is_rainy'] = 0
            df['temperature_bucket'] = 'unknown'
            for bucket in ['cold', 'mild', 'hot']:
                df[f'temp_bucket_{bucket}'] = 0
            df['temp_bucket_mild'] = 1  # 默认温和
            return df

        # 准备天气数据
        weather_df = self.weather.copy()
        if 'date' in weather_df.columns:
            weather_df['date'] = pd.to_datetime(weather_df['date'])

            if 'appointment_date' not in df.columns or not pd.api.types.is_datetime64_any_dtype(df['appointment_date']):
                df['appointment_date'] = pd.to_datetime(df['appointment_date'])

            # 合并天气数据
            df = df.merge(
                weather_df[['date', 'temperature', 'rain_probability']],
                left_on='appointment_date', right_on='date',
                how='left', suffixes=('', '_weather')
            )

            # 删除重复的 date 列
            if 'date_weather' in df.columns:
                df = df.drop(columns=['date_weather'])

        # 填充缺失的天气数据
        df['temperature'] = df['temperature'].fillna(20.0)  # 默认温度20度
        df['rain_probability'] = df['rain_probability'].fillna(0.0)

        # 是否降雨
        df['is_rainy'] = (df['rain_probability'] > 0.5).astype(int)

        # 温度区间
        def temperature_bucket(temp):
            if temp < 10:
                return 'cold'
            elif temp < 25:
                return 'mild'
            else:
                return 'hot'

        df['temperature_bucket'] = df['temperature'].apply(temperature_bucket)

        # 温度区间独热编码
        for bucket in ['cold', 'mild', 'hot', 'unknown']:
            df[f'temp_bucket_{bucket}'] = (df['temperature_bucket'] == bucket).astype(int)

        return df

    def build(self) -> pd.DataFrame:
        """
        构建完整的特征矩阵

        Returns:
            包含所有特征的 DataFrame，最后一列为目标变量 _is_noshow
        """
        # Step 1: 患者历史特征
        df = self.patient_history_features()

        # Step 2: 时间特征
        df = self.temporal_features(df)

        # Step 3: 科室特征
        df = self.department_features(df)

        # Step 4: 天气特征
        df = self.weather_features(df)

        # 选择最终特征列（排除非特征列）
        feature_columns = [
            # 患者历史
            'lead_days',
            'patient_noshow_count',
            'patient_noshow_rate',
            'patient_total_appointments',
            'patient_last_noshow',
            # 时间
            'day_of_week',
            'is_weekend',
            'is_holiday',
            'time_slot_morning',
            'time_slot_afternoon',
            'time_slot_evening',
            'time_slot_unknown',
            'month',
            # 科室/医生
            'dept_avg_noshow_rate',
            'doctor_noshow_rate',
            # 天气
            'temperature',
            'rain_probability',
            'is_rainy',
            'temp_bucket_cold',
            'temp_bucket_mild',
            'temp_bucket_hot',
        ]

        # 只保留存在的列
        available_features = [col for col in feature_columns if col in df.columns]

        return df[available_features + ['_is_noshow']]

    def get_feature_names(self) -> list:
        """获取特征名称列表"""
        return [
            'lead_days',
            'patient_noshow_count',
            'patient_noshow_rate',
            'patient_total_appointments',
            'patient_last_noshow',
            'day_of_week',
            'is_weekend',
            'is_holiday',
            'time_slot_morning',
            'time_slot_afternoon',
            'time_slot_evening',
            'time_slot_unknown',
            'month',
            'dept_avg_noshow_rate',
            'doctor_noshow_rate',
            'temperature',
            'rain_probability',
            'is_rainy',
            'temp_bucket_cold',
            'temp_bucket_mild',
            'temp_bucket_hot',
        ]


def build_feature_matrix(
    appointments: pd.DataFrame,
    master_data: Optional[pd.DataFrame] = None,
    weather: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    快捷函数：构建特征矩阵

    Args:
        appointments: 预约记录 DataFrame
        master_data: 科室/医生主数据 DataFrame（可选）
        weather: 天气数据 DataFrame（可选）

    Returns:
        特征矩阵 DataFrame
    """
    builder = FeatureMatrixBuilder(appointments, master_data, weather)
    return builder.build()
