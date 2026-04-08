"""
HIS 预约记录适配器
读取 CSV/Excel 格式的 HIS 预约记录
"""
import pandas as pd
from pathlib import Path
from typing import Optional, List, Dict, Any


class HisAppointmentAdapter:
    """HIS 预约记录适配器"""

    REQUIRED_COLUMNS = [
        'patient_id',
        'department',
        'doctor',
        'appointment_date',
        'appointment_time',
        'status',
        'lead_days'
    ]

    VALID_STATUSES = ['已完成', '取消', '爽约']

    def __init__(self, file_path: Optional[str] = None):
        self.file_path = file_path
        self._data: Optional[pd.DataFrame] = None

    def load_csv(self, file_path: str, encoding: str = 'utf-8') -> pd.DataFrame:
        """从 CSV 文件加载预约记录"""
        self.file_path = file_path
        df = pd.read_csv(file_path, encoding=encoding)
        self._data = df
        return df

    def load_excel(self, file_path: str, sheet_name: str = 0) -> pd.DataFrame:
        """从 Excel 文件加载预约记录"""
        self.file_path = file_path
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        self._data = df
        return df

    def validate_data(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        验证预约数据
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

        # 检查 status 字段的有效值
        if 'status' in df.columns:
            invalid_statuses = set(df['status'].unique()) - set(self.VALID_STATUSES)
            if invalid_statuses:
                warnings.append(f"Invalid status values found: {invalid_statuses}")

        # 检查 lead_days 是否为正数
        if 'lead_days' in df.columns:
            negative_lead = df[df['lead_days'] < 0]
            if not negative_lead.empty:
                warnings.append(f"Found {len(negative_lead)} records with negative lead_days")

        # 检查是否有空值
        for col in self.REQUIRED_COLUMNS:
            if col in df.columns:
                null_count = df[col].isnull().sum()
                if null_count > 0:
                    warnings.append(f"Column '{col}' has {null_count} null values")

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

    def filter_by_status(self, status: str) -> pd.DataFrame:
        """按状态筛选记录"""
        if self._data is None:
            raise ValueError("No data loaded")
        return self._data[self._data['status'] == status]

    def filter_by_department(self, department: str) -> pd.DataFrame:
        """按科室筛选记录"""
        if self._data is None:
            raise ValueError("No data loaded")
        return self._data[self._data['department'] == department]

    def filter_by_date_range(self, start_date: str, end_date: str) -> pd.DataFrame:
        """按日期范围筛选记录"""
        if self._data is None:
            raise ValueError("No data loaded")
        df = self._data.copy()
        df['appointment_date'] = pd.to_datetime(df['appointment_date'])
        return df[
            (df['appointment_date'] >= start_date) &
            (df['appointment_date'] <= end_date)
        ]

    def get_noshow_records(self) -> pd.DataFrame:
        """获取所有爽约记录"""
        return self.filter_by_status('爽约')

    def get_completed_records(self) -> pd.DataFrame:
        """获取所有已完成记录"""
        return self.filter_by_status('已完成')

    def get_statistics(self) -> Dict[str, Any]:
        """获取数据统计信息"""
        if self._data is None:
            raise ValueError("No data loaded")

        total = len(self._data)
        status_counts = self._data['status'].value_counts().to_dict()

        return {
            'total_records': total,
            'status_counts': status_counts,
            'departments': self._data['department'].nunique(),
            'doctors': self._data['doctor'].nunique(),
            'date_range': {
                'min': str(self._data['appointment_date'].min()),
                'max': str(self._data['appointment_date'].max())
            }
        }
