"""
科室/医生主数据适配器
读取科室和医生主数据（字段：department_id、department_name、doctor_id、doctor_name、avg_no_show_rate、weekly_slots）
"""
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any


class MasterDataAdapter:
    """科室/医生主数据适配器"""

    REQUIRED_COLUMNS = [
        'department_id',
        'department_name',
        'doctor_id',
        'doctor_name',
        'avg_no_show_rate',
        'weekly_slots'
    ]

    def __init__(self, file_path: Optional[str] = None):
        self.file_path = file_path
        self._data: Optional[pd.DataFrame] = None

    def load_csv(self, file_path: str, encoding: str = 'utf-8') -> pd.DataFrame:
        """从 CSV 文件加载主数据"""
        self.file_path = file_path
        df = pd.read_csv(file_path, encoding=encoding)
        self._data = df
        return df

    def load_excel(self, file_path: str, sheet_name: str = 0) -> pd.DataFrame:
        """从 Excel 文件加载主数据"""
        self.file_path = file_path
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        self._data = df
        return df

    def validate_data(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        验证主数据
        返回验证结果，包含：is_valid, errors, warnings
        """
        if df is None:
            if self._data is None:
                return {
                    'is_valid': False,
                    'errors': ['No data loaded'],
                    'warnings': []
                }
            df = self._data

        errors = []
        warnings = []

        # 检查必需列
        missing_cols = set(self.REQUIRED_COLUMNS) - set(df.columns)
        if missing_cols:
            errors.append(f"Missing required columns: {missing_cols}")

        # 检查 avg_no_show_rate 是否在 [0, 1] 范围内
        if 'avg_no_show_rate' in df.columns:
            invalid_rate = df[(df['avg_no_show_rate'] < 0) | (df['avg_no_show_rate'] > 1)]
            if not invalid_rate.empty:
                errors.append(
                    f"Found {len(invalid_rate)} records with avg_no_show_rate outside [0, 1]"
                )

        # 检查 weekly_slots 是否为正数
        if 'weekly_slots' in df.columns:
            invalid_slots = df[df['weekly_slots'] <= 0]
            if not invalid_slots.empty:
                errors.append(
                    f"Found {len(invalid_slots)} records with non-positive weekly_slots"
                )

        # 检查是否有空值
        for col in self.REQUIRED_COLUMNS:
            if col in df.columns:
                null_count = df[col].isnull().sum()
                if null_count > 0:
                    warnings.append(f"Column '{col}' has {null_count} null values")

        # 检查是否有重复的 doctor_id
        if 'doctor_id' in df.columns:
            duplicates = df[df['doctor_id'].duplicated()]
            if not duplicates.empty:
                warnings.append(
                    f"Found {len(duplicates)} records with duplicate doctor_id"
                )

        return {
            'is_valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings
        }

    def get_data(self) -> pd.DataFrame:
        """获取加载的数据"""
        if self._data is None:
            raise ValueError("No data loaded. Call load_csv() or load_excel() first.")
        return self._data

    def get_departments(self) -> pd.DataFrame:
        """获取去重的科室列表"""
        if self._data is None:
            raise ValueError("No data loaded")
        return self._data.drop_duplicates(subset=['department_id'])[
            ['department_id', 'department_name']
        ]

    def get_doctors(self) -> pd.DataFrame:
        """获取医生列表"""
        if self._data is None:
            raise ValueError("No data loaded")
        return self._data.copy()

    def get_doctors_by_department(self, department_id: str) -> pd.DataFrame:
        """按科室ID获取医生列表"""
        if self._data is None:
            raise ValueError("No data loaded")
        return self._data[self._data['department_id'] == department_id]

    def get_department_stats(self, department_id: str) -> Dict[str, Any]:
        """获取科室统计数据"""
        if self._data is None:
            raise ValueError("No data loaded")

        dept_data = self.get_doctors_by_department(department_id)
        if dept_data.empty:
            return {}

        return {
            'department_id': department_id,
            'department_name': dept_data['department_name'].iloc[0],
            'doctor_count': len(dept_data),
            'avg_noshow_rate': dept_data['avg_no_show_rate'].mean(),
            'total_weekly_slots': dept_data['weekly_slots'].sum()
        }

    def get_statistics(self) -> Dict[str, Any]:
        """获取数据统计信息"""
        if self._data is None:
            raise ValueError("No data loaded")

        return {
            'total_doctors': len(self._data),
            'total_departments': self._data['department_id'].nunique(),
            'avg_noshow_rate_overall': self._data['avg_no_show_rate'].mean(),
            'total_weekly_slots': self._data['weekly_slots'].sum(),
            'date_range': {
                'departments': sorted(self._data['department_id'].unique().tolist())
            }
        }