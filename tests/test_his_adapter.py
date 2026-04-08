"""
HIS 适配器测试
"""
import pytest
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'python'))

from adapters.his_adapter import HisAppointmentAdapter


@pytest.fixture
def sample_appointment_data():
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
def his_adapter(sample_appointment_data, tmp_path):
    """创建带有模拟数据的适配器"""
    csv_path = tmp_path / "test_appointments.csv"
    sample_appointment_data.to_csv(csv_path, index=False, encoding='utf-8')
    adapter = HisAppointmentAdapter()
    adapter.load_csv(str(csv_path))
    return adapter


def test_load_csv(his_adapter):
    """测试 CSV 加载"""
    assert his_adapter._data is not None
    assert len(his_adapter._data) == 5


def test_validate_data_valid(his_adapter):
    """测试有效数据的验证"""
    result = his_adapter.validate_data()
    assert result['is_valid'] is True
    assert len(result['errors']) == 0


def test_validate_data_missing_columns():
    """测试缺少必需列的数据验证"""
    adapter = HisAppointmentAdapter()
    df = pd.DataFrame({
        'patient_id': ['P001'],
        'department': ['内科']
    })
    result = adapter.validate_data(df)
    assert result['is_valid'] is False
    assert len(result['errors']) > 0


def test_filter_by_status(his_adapter):
    """测试按状态筛选"""
    noshow_df = his_adapter.filter_by_status('爽约')
    assert len(noshow_df) == 2
    assert all(noshow_df['status'] == '爽约')


def test_filter_by_department(his_adapter):
    """测试按科室筛选"""
    内科_df = his_adapter.filter_by_department('内科')
    assert len(内科_df) == 2
    assert all(内科_df['department'] == '内科')


def test_get_noshow_records(his_adapter):
    """测试获取爽约记录"""
    noshow_df = his_adapter.get_noshow_records()
    assert len(noshow_df) == 2


def test_get_completed_records(his_adapter):
    """测试获取已完成记录"""
    completed_df = his_adapter.get_completed_records()
    assert len(completed_df) == 2


def test_get_statistics(his_adapter):
    """测试统计信息"""
    stats = his_adapter.get_statistics()
    assert stats['total_records'] == 5
    assert '已完成' in stats['status_counts']
    assert '爽约' in stats['status_counts']
    assert stats['departments'] == 3


def test_load_excel(tmp_path):
    """测试 Excel 加载（使用模拟数据）"""
    excel_path = tmp_path / "test_appointments.xlsx"
    df = pd.DataFrame({
        'patient_id': ['P001', 'P002'],
        'department': ['内科', '外科'],
        'doctor': ['张医生', '李医生'],
        'appointment_date': ['2026-04-01', '2026-04-02'],
        'appointment_time': ['09:00', '10:00'],
        'status': ['已完成', '爽约'],
        'lead_days': [3, 7]
    })
    df.to_excel(excel_path, index=False)

    adapter = HisAppointmentAdapter()
    loaded_df = adapter.load_excel(str(excel_path))
    assert len(loaded_df) == 2
    assert loaded_df['patient_id'].iloc[0] == 'P001'


def test_no_data_error():
    """测试未加载数据时的错误处理"""
    adapter = HisAppointmentAdapter()
    with pytest.raises(ValueError, match="No data loaded"):
        adapter.get_data()
