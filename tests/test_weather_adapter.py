"""
天气适配器测试
"""
import pytest
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'python'))

from adapters.weather_adapter import WeatherAdapter


class TestWeatherAdapter:
    """WeatherAdapter 测试类"""

    @pytest.fixture
    def sample_weather_df(self):
        """模拟天气数据"""
        return pd.DataFrame({
            'date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05'],
            'temperature': [5.0, 8.0, 12.0, 6.0, 3.0],
            'rain_probability': [0.2, 0.8, 0.1, 0.6, 0.3]
        })

    @pytest.fixture
    def weather_adapter(self):
        """创建 WeatherAdapter 实例"""
        return WeatherAdapter()

    def test_load_csv(self, weather_adapter, tmp_path, sample_weather_df):
        """测试从 CSV 加载数据"""
        csv_file = tmp_path / "test_weather.csv"
        sample_weather_df.to_csv(csv_file, index=False)

        df = weather_adapter.load_csv(str(csv_file))

        assert len(df) == 5
        assert 'date' in df.columns
        assert 'temperature' in df.columns
        assert 'rain_probability' in df.columns

    def test_validate_data_valid(self, weather_adapter, sample_weather_df):
        """测试有效数据的验证"""
        result = weather_adapter.validate_data(sample_weather_df)

        assert result['is_valid'] is True
        assert len(result['errors']) == 0

    def test_validate_data_missing_columns(self, weather_adapter):
        """测试缺失列的验证"""
        df = pd.DataFrame({
            'date': ['2024-01-01'],
            'temperature': [5.0]
            # 缺少 rain_probability
        })

        result = weather_adapter.validate_data(df)

        assert result['is_valid'] is False
        assert any('Missing required columns' in e for e in result['errors'])

    def test_validate_data_invalid_temperature(self, weather_adapter):
        """测试无效温度值的验证"""
        df = pd.DataFrame({
            'date': ['2024-01-01'],
            'temperature': ['not_a_number'],
            'rain_probability': [0.5]
        })

        result = weather_adapter.validate_data(df)

        assert result['is_valid'] is False
        assert any('temperature' in e.lower() for e in result['errors'])

    def test_validate_data_invalid_rain_probability_range(self, weather_adapter):
        """测试超出范围的降雨概率"""
        df = pd.DataFrame({
            'date': ['2024-01-01'],
            'temperature': [5.0],
            'rain_probability': [1.5]  # 超出 [0,1] 范围
        })

        result = weather_adapter.validate_data(df)

        assert result['is_valid'] is True  # 不算错误，但会有警告
        assert len(result['warnings']) > 0

    def test_get_data(self, weather_adapter, tmp_path, sample_weather_df):
        """测试获取数据"""
        csv_file = tmp_path / "test_weather.csv"
        sample_weather_df.to_csv(csv_file, index=False)
        weather_adapter.load_csv(str(csv_file))

        df = weather_adapter.get_data()

        assert len(df) == 5

    def test_filter_by_date_range(self, weather_adapter, tmp_path, sample_weather_df):
        """测试日期范围筛选"""
        csv_file = tmp_path / "test_weather.csv"
        sample_weather_df.to_csv(csv_file, index=False)
        weather_adapter.load_csv(str(csv_file))

        filtered = weather_adapter.filter_by_date_range('2024-01-02', '2024-01-04')

        assert len(filtered) == 3

    def test_get_rainy_days(self, weather_adapter, tmp_path, sample_weather_df):
        """测试获取降雨天"""
        csv_file = tmp_path / "test_weather.csv"
        sample_weather_df.to_csv(csv_file, index=False)
        weather_adapter.load_csv(str(csv_file))

        rainy = weather_adapter.get_rainy_days()

        assert len(rainy) == 2  # 2024-01-02 和 2024-01-04

    def test_get_statistics(self, weather_adapter, tmp_path, sample_weather_df):
        """测试获取统计信息"""
        csv_file = tmp_path / "test_weather.csv"
        sample_weather_df.to_csv(csv_file, index=False)
        weather_adapter.load_csv(str(csv_file))

        stats = weather_adapter.get_statistics()

        assert stats['total_records'] == 5
        assert 'temperature' in stats
        assert 'rain_probability' in stats
        assert stats['rain_probability']['rainy_days'] == 2