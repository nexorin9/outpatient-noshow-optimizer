"""
科室/医生主数据适配器测试
"""
import pytest
import pandas as pd
import tempfile
from pathlib import Path
from src.python.adapters.master_data_adapter import MasterDataAdapter


@pytest.fixture
def sample_master_data():
    """生成示例主数据"""
    return pd.DataFrame([
        {
            'department_id': 'D001',
            'department_name': '心内科',
            'doctor_id': 'DOC001',
            'doctor_name': '张医生',
            'avg_no_show_rate': 0.15,
            'weekly_slots': 40
        },
        {
            'department_id': 'D001',
            'department_name': '心内科',
            'doctor_id': 'DOC002',
            'doctor_name': '李医生',
            'avg_no_show_rate': 0.12,
            'weekly_slots': 35
        },
        {
            'department_id': 'D002',
            'department_name': '骨科',
            'doctor_id': 'DOC003',
            'doctor_name': '王医生',
            'avg_no_show_rate': 0.08,
            'weekly_slots': 30
        },
        {
            'department_id': 'D002',
            'department_name': '骨科',
            'doctor_id': 'DOC004',
            'doctor_name': '赵医生',
            'avg_no_show_rate': 0.10,
            'weekly_slots': 25
        },
        {
            'department_id': 'D003',
            'department_name': '儿科',
            'doctor_id': 'DOC005',
            'doctor_name': '刘医生',
            'avg_no_show_rate': 0.20,
            'weekly_slots': 50
        }
    ])


@pytest.fixture
def temp_csv_file(sample_master_data):
    """创建临时 CSV 文件"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
        sample_master_data.to_csv(f, index=False, encoding='utf-8')
        temp_path = f.name
    yield temp_path
    Path(temp_path).unlink(missing_ok=True)


class TestMasterDataAdapter:
    """MasterDataAdapter 测试类"""

    def test_load_csv(self, temp_csv_file):
        """测试 CSV 文件加载"""
        adapter = MasterDataAdapter()
        df = adapter.load_csv(temp_csv_file)

        assert len(df) == 5
        assert 'department_id' in df.columns
        assert 'doctor_id' in df.columns
        assert adapter.file_path == temp_csv_file

    def test_validate_data_success(self, sample_master_data):
        """测试数据校验成功"""
        adapter = MasterDataAdapter()
        result = adapter.validate_data(sample_master_data)

        assert result['is_valid'] is True
        assert len(result['errors']) == 0

    def test_validate_data_missing_columns(self):
        """测试缺少必需列"""
        adapter = MasterDataAdapter()
        df = pd.DataFrame({
            'department_id': ['D001'],
            'department_name': ['心内科']
            # 缺少其他必需列
        })
        result = adapter.validate_data(df)

        assert result['is_valid'] is False
        assert any('Missing required columns' in err for err in result['errors'])

    def test_validate_data_invalid_rate(self):
        """测试无效的爽约率"""
        adapter = MasterDataAdapter()
        df = pd.DataFrame([{
            'department_id': 'D001',
            'department_name': '心内科',
            'doctor_id': 'DOC001',
            'doctor_name': '张医生',
            'avg_no_show_rate': 1.5,  # 超过 1
            'weekly_slots': 40
        }])
        result = adapter.validate_data(df)

        assert result['is_valid'] is False
        assert any('avg_no_show_rate' in err for err in result['errors'])

    def test_validate_data_negative_rate(self):
        """测试负的爽约率"""
        adapter = MasterDataAdapter()
        df = pd.DataFrame([{
            'department_id': 'D001',
            'department_name': '心内科',
            'doctor_id': 'DOC001',
            'doctor_name': '张医生',
            'avg_no_show_rate': -0.1,  # 负数
            'weekly_slots': 40
        }])
        result = adapter.validate_data(df)

        assert result['is_valid'] is False
        assert any('avg_no_show_rate' in err for err in result['errors'])

    def test_validate_data_invalid_slots(self):
        """测试无效的周出诊槽位数"""
        adapter = MasterDataAdapter()
        df = pd.DataFrame([{
            'department_id': 'D001',
            'department_name': '心内科',
            'doctor_id': 'DOC001',
            'doctor_name': '张医生',
            'avg_no_show_rate': 0.15,
            'weekly_slots': 0  # 非正数
        }])
        result = adapter.validate_data(df)

        assert result['is_valid'] is False
        assert any('weekly_slots' in err for err in result['errors'])

    def test_validate_data_null_values(self, sample_master_data):
        """测试空值警告"""
        adapter = MasterDataAdapter()
        df = sample_master_data.copy()
        df.loc[0, 'avg_no_show_rate'] = None
        result = adapter.validate_data(df)

        assert result['is_valid'] is True  # 仍有效，但有警告
        assert any('null values' in w for w in result['warnings'])

    def test_validate_data_duplicate_doctor(self, sample_master_data):
        """测试重复医生ID警告"""
        adapter = MasterDataAdapter()
        df = sample_master_data.copy()
        df.loc[0, 'doctor_id'] = df.loc[1, 'doctor_id']  # 复制 doctor_id
        result = adapter.validate_data(df)

        assert any('duplicate doctor_id' in w for w in result['warnings'])

    def test_get_data(self, temp_csv_file):
        """测试获取数据"""
        adapter = MasterDataAdapter()
        adapter.load_csv(temp_csv_file)
        df = adapter.get_data()

        assert len(df) == 5

    def test_get_data_not_loaded(self):
        """测试未加载数据时抛出异常"""
        adapter = MasterDataAdapter()
        with pytest.raises(ValueError, match="No data loaded"):
            adapter.get_data()

    def test_get_departments(self, temp_csv_file):
        """测试获取科室列表"""
        adapter = MasterDataAdapter()
        adapter.load_csv(temp_csv_file)
        depts = adapter.get_departments()

        assert len(depts) == 3  # D001, D002, D003
        assert 'department_id' in depts.columns
        assert 'department_name' in depts.columns

    def test_get_doctors(self, temp_csv_file):
        """测试获取医生列表"""
        adapter = MasterDataAdapter()
        adapter.load_csv(temp_csv_file)
        doctors = adapter.get_doctors()

        assert len(doctors) == 5

    def test_get_doctors_by_department(self, temp_csv_file):
        """测试按科室获取医生"""
        adapter = MasterDataAdapter()
        adapter.load_csv(temp_csv_file)
        doctors = adapter.get_doctors_by_department('D001')

        assert len(doctors) == 2
        assert all(doctors['department_id'] == 'D001')

    def test_get_department_stats(self, temp_csv_file):
        """测试获取科室统计"""
        adapter = MasterDataAdapter()
        adapter.load_csv(temp_csv_file)
        stats = adapter.get_department_stats('D001')

        assert stats['department_id'] == 'D001'
        assert stats['department_name'] == '心内科'
        assert stats['doctor_count'] == 2
        assert abs(stats['avg_noshow_rate'] - 0.135) < 0.001  # (0.15+0.12)/2
        assert stats['total_weekly_slots'] == 75  # 40+35

    def test_get_department_stats_not_found(self, temp_csv_file):
        """测试获取不存在的科室统计"""
        adapter = MasterDataAdapter()
        adapter.load_csv(temp_csv_file)
        stats = adapter.get_department_stats('D999')

        assert stats == {}

    def test_get_statistics(self, temp_csv_file):
        """测试获取统计信息"""
        adapter = MasterDataAdapter()
        adapter.load_csv(temp_csv_file)
        stats = adapter.get_statistics()

        assert stats['total_doctors'] == 5
        assert stats['total_departments'] == 3
        assert 'avg_noshow_rate_overall' in stats
        assert 'total_weekly_slots' in stats
        assert 'D001' in stats['date_range']['departments']

    def test_load_excel(self, sample_master_data):
        """测试 Excel 文件加载"""
        with tempfile.NamedTemporaryFile(suffix='.xlsx', delete=False) as f:
            temp_path = f.name

        try:
            sample_master_data.to_excel(temp_path, index=False, engine='openpyxl')
            adapter = MasterDataAdapter()
            df = adapter.load_excel(temp_path)

            assert len(df) == 5
            assert 'department_id' in df.columns
        finally:
            Path(temp_path).unlink(missing_ok=True)