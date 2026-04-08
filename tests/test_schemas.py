"""
测试数据 schemas
"""
import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'python'))

from src.python.models.schemas import (
    AppointmentRecord,
    WeatherRecord,
    DoctorMaster,
    validate_appointment,
    validate_weather,
    validate_master,
    validate_appointments_batch,
    validate_weather_batch,
    validate_master_batch,
    AppointmentStatus
)


class TestAppointmentRecord:
    """测试 AppointmentRecord"""

    def test_valid_record(self):
        """测试有效记录"""
        record = AppointmentRecord(
            patient_id="P001",
            department="内科",
            doctor="张三",
            appointment_date="2024-01-15",
            appointment_time="09:00",
            status="已完成",
            lead_days=7
        )
        result = record.validate()
        assert result['is_valid'] is True
        assert len(result['errors']) == 0

    def test_empty_patient_id(self):
        """测试空 patient_id"""
        record = AppointmentRecord(
            patient_id="",
            department="内科",
            doctor="张三",
            appointment_date="2024-01-15",
            appointment_time="09:00",
            status="已完成",
            lead_days=7
        )
        result = record.validate()
        assert result['is_valid'] is False
        assert "patient_id cannot be empty" in result['errors']

    def test_invalid_status(self):
        """测试无效状态"""
        record = AppointmentRecord(
            patient_id="P001",
            department="内科",
            doctor="张三",
            appointment_date="2024-01-15",
            appointment_time="09:00",
            status="无效状态",
            lead_days=7
        )
        result = record.validate()
        assert result['is_valid'] is False
        assert any("Invalid status" in e for e in result['errors'])

    def test_negative_lead_days(self):
        """测试负数提前天数"""
        record = AppointmentRecord(
            patient_id="P001",
            department="内科",
            doctor="张三",
            appointment_date="2024-01-15",
            appointment_time="09:00",
            status="已完成",
            lead_days=-5
        )
        result = record.validate()
        assert result['is_valid'] is False
        assert any("lead_days cannot be negative" in e for e in result['errors'])

    def test_from_dict(self):
        """测试从字典创建"""
        data = {
            'patient_id': 'P001',
            'department': '内科',
            'doctor': '张三',
            'appointment_date': '2024-01-15',
            'appointment_time': '09:00',
            'status': '已完成',
            'lead_days': 7
        }
        record = AppointmentRecord.from_dict(data)
        assert record.patient_id == "P001"
        assert record.lead_days == 7

    def test_all_status_values(self):
        """测试所有有效状态值"""
        for status in [s.value for s in AppointmentStatus]:
            record = AppointmentRecord(
                patient_id="P001",
                department="内科",
                doctor="张三",
                appointment_date="2024-01-15",
                appointment_time="09:00",
                status=status,
                lead_days=7
            )
            result = record.validate()
            assert result['is_valid'] is True, f"Status {status} should be valid"


class TestWeatherRecord:
    """测试 WeatherRecord"""

    def test_valid_record(self):
        """测试有效天气记录"""
        record = WeatherRecord(
            date="2024-01-15",
            temperature=25.5,
            rain_probability=0.3
        )
        result = record.validate()
        assert result['is_valid'] is True
        assert len(result['errors']) == 0

    def test_empty_date(self):
        """测试空日期"""
        record = WeatherRecord(
            date="",
            temperature=25.5,
            rain_probability=0.3
        )
        result = record.validate()
        assert result['is_valid'] is False
        assert "date cannot be empty" in result['errors']

    def test_invalid_rain_probability_negative(self):
        """测试负数降雨概率"""
        record = WeatherRecord(
            date="2024-01-15",
            temperature=25.5,
            rain_probability=-0.5
        )
        result = record.validate()
        assert result['is_valid'] is False
        assert any("rain_probability must be in [0, 1]" in e for e in result['errors'])

    def test_invalid_rain_probability_over_1(self):
        """测试大于1的降雨概率"""
        record = WeatherRecord(
            date="2024-01-15",
            temperature=25.5,
            rain_probability=1.5
        )
        result = record.validate()
        assert result['is_valid'] is False
        assert any("rain_probability must be in [0, 1]" in e for e in result['errors'])

    def test_rain_probability_boundary(self):
        """测试降雨概率边界值"""
        # 边界值 0 和 1 应该有效
        record0 = WeatherRecord(date="2024-01-15", temperature=25.5, rain_probability=0.0)
        assert record0.validate()['is_valid'] is True

        record1 = WeatherRecord(date="2024-01-15", temperature=25.5, rain_probability=1.0)
        assert record1.validate()['is_valid'] is True

    def test_from_dict(self):
        """测试从字典创建"""
        data = {
            'date': '2024-01-15',
            'temperature': '25.5',
            'rain_probability': '0.3'
        }
        record = WeatherRecord.from_dict(data)
        assert record.temperature == 25.5
        assert record.rain_probability == 0.3


class TestDoctorMaster:
    """测试 DoctorMaster"""

    def test_valid_record(self):
        """测试有效医生主数据"""
        record = DoctorMaster(
            department_id="D001",
            department_name="内科",
            doctor_id="DR001",
            doctor_name="张三",
            avg_no_show_rate=0.15,
            weekly_slots=40
        )
        result = record.validate()
        assert result['is_valid'] is True
        assert len(result['errors']) == 0

    def test_empty_department_id(self):
        """测试空科室ID"""
        record = DoctorMaster(
            department_id="",
            department_name="内科",
            doctor_id="DR001",
            doctor_name="张三",
            avg_no_show_rate=0.15,
            weekly_slots=40
        )
        result = record.validate()
        assert result['is_valid'] is False
        assert "department_id cannot be empty" in result['errors']

    def test_invalid_noshow_rate_negative(self):
        """测试负数爽约率"""
        record = DoctorMaster(
            department_id="D001",
            department_name="内科",
            doctor_id="DR001",
            doctor_name="张三",
            avg_no_show_rate=-0.1,
            weekly_slots=40
        )
        result = record.validate()
        assert result['is_valid'] is False
        assert any("avg_no_show_rate must be in [0, 1]" in e for e in result['errors'])

    def test_invalid_noshow_rate_over_1(self):
        """测试大于1的爽约率"""
        record = DoctorMaster(
            department_id="D001",
            department_name="内科",
            doctor_id="DR001",
            doctor_name="张三",
            avg_no_show_rate=1.5,
            weekly_slots=40
        )
        result = record.validate()
        assert result['is_valid'] is False
        assert any("avg_no_show_rate must be in [0, 1]" in e for e in result['errors'])

    def test_invalid_weekly_slots_zero(self):
        """测试零槽位数"""
        record = DoctorMaster(
            department_id="D001",
            department_name="内科",
            doctor_id="DR001",
            doctor_name="张三",
            avg_no_show_rate=0.15,
            weekly_slots=0
        )
        result = record.validate()
        assert result['is_valid'] is False
        assert any("weekly_slots must be positive" in e for e in result['errors'])

    def test_invalid_weekly_slots_negative(self):
        """测试负数槽位数"""
        record = DoctorMaster(
            department_id="D001",
            department_name="内科",
            doctor_id="DR001",
            doctor_name="张三",
            avg_no_show_rate=0.15,
            weekly_slots=-10
        )
        result = record.validate()
        assert result['is_valid'] is False
        assert any("weekly_slots must be positive" in e for e in result['errors'])

    def test_from_dict(self):
        """测试从字典创建"""
        data = {
            'department_id': 'D001',
            'department_name': '内科',
            'doctor_id': 'DR001',
            'doctor_name': '张三',
            'avg_no_show_rate': '0.15',
            'weekly_slots': '40'
        }
        record = DoctorMaster.from_dict(data)
        assert record.avg_no_show_rate == 0.15
        assert record.weekly_slots == 40


class TestValidateFunctions:
    """测试快捷验证函数"""

    def test_validate_appointment(self):
        """测试 validate_appointment 函数"""
        data = {
            'patient_id': 'P001',
            'department': '内科',
            'doctor': '张三',
            'appointment_date': '2024-01-15',
            'appointment_time': '09:00',
            'status': '已完成',
            'lead_days': 7
        }
        result = validate_appointment(data)
        assert result['is_valid'] is True

    def test_validate_weather(self):
        """测试 validate_weather 函数"""
        data = {
            'date': '2024-01-15',
            'temperature': 25.5,
            'rain_probability': 0.3
        }
        result = validate_weather(data)
        assert result['is_valid'] is True

    def test_validate_master(self):
        """测试 validate_master 函数"""
        data = {
            'department_id': 'D001',
            'department_name': '内科',
            'doctor_id': 'DR001',
            'doctor_name': '张三',
            'avg_no_show_rate': 0.15,
            'weekly_slots': 40
        }
        result = validate_master(data)
        assert result['is_valid'] is True


class TestBatchValidation:
    """测试批量验证"""

    def test_validate_appointments_batch(self):
        """测试批量校验预约记录"""
        records = [
            {
                'patient_id': 'P001',
                'department': '内科',
                'doctor': '张三',
                'appointment_date': '2024-01-15',
                'appointment_time': '09:00',
                'status': '已完成',
                'lead_days': 7
            },
            {
                'patient_id': 'P002',
                'department': '外科',
                'doctor': '李四',
                'appointment_date': '2024-01-16',
                'appointment_time': '10:00',
                'status': '爽约',
                'lead_days': 3
            }
        ]
        result = validate_appointments_batch(records)
        assert result['is_valid'] is True
        assert result['total_errors'] == 0

    def test_validate_appointments_batch_with_errors(self):
        """测试批量校验包含错误"""
        records = [
            {
                'patient_id': 'P001',
                'department': '内科',
                'doctor': '张三',
                'appointment_date': '2024-01-15',
                'appointment_time': '09:00',
                'status': '已完成',
                'lead_days': 7
            },
            {
                'patient_id': '',
                'department': '外科',
                'doctor': '李四',
                'appointment_date': '2024-01-16',
                'appointment_time': '10:00',
                'status': '爽约',
                'lead_days': 3
            }
        ]
        result = validate_appointments_batch(records)
        assert result['is_valid'] is False
        assert result['total_errors'] > 0

    def test_validate_weather_batch(self):
        """测试批量校验天气记录"""
        records = [
            {'date': '2024-01-15', 'temperature': 25.5, 'rain_probability': 0.3},
            {'date': '2024-01-16', 'temperature': 22.0, 'rain_probability': 0.8}
        ]
        result = validate_weather_batch(records)
        assert result['is_valid'] is True

    def test_validate_master_batch(self):
        """测试批量校验医生主数据"""
        records = [
            {
                'department_id': 'D001',
                'department_name': '内科',
                'doctor_id': 'DR001',
                'doctor_name': '张三',
                'avg_no_show_rate': 0.15,
                'weekly_slots': 40
            },
            {
                'department_id': 'D002',
                'department_name': '外科',
                'doctor_id': 'DR002',
                'doctor_name': '李四',
                'avg_no_show_rate': 0.20,
                'weekly_slots': 35
            }
        ]
        result = validate_master_batch(records)
        assert result['is_valid'] is True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])