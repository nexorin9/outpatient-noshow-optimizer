"""
天气数据适配器
读取外部天气数据 CSV
"""
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any


class WeatherAdapter:
    """天气数据适配器"""

    REQUIRED_COLUMNS = ['date', 'temperature', 'rain_probability']

    def __init__(self, file_path: Optional[str] = None):
        self.file_path = file_path
        self._data: Optional[pd.DataFrame] = None

    def load_csv(self, file_path: str, encoding: str = 'utf-8') -> pd.DataFrame:
        """从 CSV 文件加载天气数据"""
        self.file_path = file_path
        df = pd.read_csv(file_path, encoding=encoding)
        self._data = df
        return df

    def validate_data(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        验证天气数据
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

        # 检查 temperature 是否为数值型
        if 'temperature' in df.columns:
            try:
                pd.to_numeric(df['temperature'], errors='raise')
            except Exception:
                errors.append("Column 'temperature' must be numeric")

        # 检查 rain_probability 是否在 0-1 之间
        if 'rain_probability' in df.columns:
            try:
                rain_vals = pd.to_numeric(df['rain_probability'], errors='raise')
                invalid_range = df[(rain_vals < 0) | (rain_vals > 1)]
                if not invalid_range.empty:
                    warnings.append(
                        f"Found {len(invalid_range)} records with rain_probability outside [0,1]"
                    )
            except Exception:
                errors.append("Column 'rain_probability' must be numeric")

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
            raise ValueError("No data loaded. Call load_csv() first.")
        return self._data

    def filter_by_date_range(self, start_date: str, end_date: str) -> pd.DataFrame:
        """按日期范围筛选记录"""
        if self._data is None:
            raise ValueError("No data loaded")
        df = self._data.copy()
        df['date'] = pd.to_datetime(df['date'])
        return df[
            (df['date'] >= start_date) &
            (df['date'] <= end_date)
        ]

    def get_rainy_days(self) -> pd.DataFrame:
        """获取降雨概率大于 0.5 的天数"""
        if self._data is None:
            raise ValueError("No data loaded")
        return self._data[self._data['rain_probability'] > 0.5]

    def get_statistics(self) -> Dict[str, Any]:
        """获取数据统计信息"""
        if self._data is None:
            raise ValueError("No data loaded")

        return {
            'total_records': len(self._data),
            'date_range': {
                'min': str(self._data['date'].min()),
                'max': str(self._data['date'].max())
            },
            'temperature': {
                'mean': float(self._data['temperature'].mean()),
                'min': float(self._data['temperature'].min()),
                'max': float(self._data['temperature'].max())
            },
            'rain_probability': {
                'mean': float(self._data['rain_probability'].mean()),
                'rainy_days': len(self._data[self._data['rain_probability'] > 0.5])
            }
        }