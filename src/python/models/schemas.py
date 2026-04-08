"""
数据模型 schemas
使用 dataclasses 定义 AppointmentRecord、WeatherRecord、DoctorMaster 的数据结构及校验规则
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum


class AppointmentStatus(Enum):
    """预约状态枚举"""
    COMPLETED = "已完成"
    CANCELLED = "取消"
    NO_SHOW = "爽约"


@dataclass
class AppointmentRecord:
    """预约记录数据模型"""
    patient_id: str
    department: str
    doctor: str
    appointment_date: str
    appointment_time: str
    status: str
    lead_days: int

    def validate(self) -> Dict[str, Any]:
        """
        校验预约记录
        返回：is_valid, errors, warnings
        """
        errors = []
        warnings = []

        # 必填字段检查
        if not self.patient_id or not self.patient_id.strip():
            errors.append("patient_id cannot be empty")

        if not self.department or not self.department.strip():
            errors.append("department cannot be empty")

        if not self.doctor or not self.doctor.strip():
            errors.append("doctor cannot be empty")

        if not self.appointment_date or not self.appointment_date.strip():
            errors.append("appointment_date cannot be empty")

        if not self.appointment_time or not self.appointment_time.strip():
            errors.append("appointment_time cannot be empty")

        # status 有效性检查
        valid_statuses = [s.value for s in AppointmentStatus]
        if self.status not in valid_statuses:
            errors.append(f"Invalid status '{self.status}'. Must be one of: {valid_statuses}")

        # lead_days 有效性检查
        if self.lead_days < 0:
            errors.append(f"lead_days cannot be negative: {self.lead_days}")

        # 日期格式检查
        try:
            datetime.strptime(self.appointment_date, "%Y-%m-%d")
        except ValueError:
            warnings.append(f"appointment_date format may be invalid: {self.appointment_date}")

        # 时间格式检查
        try:
            datetime.strptime(self.appointment_time, "%H:%M")
        except ValueError:
            warnings.append(f"appointment_time format may be invalid: {self.appointment_time}")

        return {
            'is_valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AppointmentRecord':
        """从字典创建 AppointmentRecord"""
        return cls(
            patient_id=data.get('patient_id', ''),
            department=data.get('department', ''),
            doctor=data.get('doctor', ''),
            appointment_date=data.get('appointment_date', ''),
            appointment_time=data.get('appointment_time', ''),
            status=data.get('status', ''),
            lead_days=int(data.get('lead_days', 0))
        )


@dataclass
class WeatherRecord:
    """天气记录数据模型"""
    date: str
    temperature: float
    rain_probability: float

    def validate(self) -> Dict[str, Any]:
        """
        校验天气记录
        返回：is_valid, errors, warnings
        """
        errors = []
        warnings = []

        # 必填字段检查
        if not self.date or not self.date.strip():
            errors.append("date cannot be empty")

        # temperature 检查
        if not isinstance(self.temperature, (int, float)):
            errors.append(f"temperature must be numeric, got: {type(self.temperature)}")

        # rain_probability 范围检查
        if not isinstance(self.rain_probability, (int, float)):
            errors.append(f"rain_probability must be numeric, got: {type(self.rain_probability)}")
        elif self.rain_probability < 0 or self.rain_probability > 1:
            errors.append(f"rain_probability must be in [0, 1], got: {self.rain_probability}")

        # 日期格式检查
        try:
            datetime.strptime(self.date, "%Y-%m-%d")
        except ValueError:
            warnings.append(f"date format may be invalid: {self.date}")

        return {
            'is_valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'WeatherRecord':
        """从字典创建 WeatherRecord"""
        return cls(
            date=data.get('date', ''),
            temperature=float(data.get('temperature', 0)),
            rain_probability=float(data.get('rain_probability', 0))
        )


@dataclass
class DoctorMaster:
    """医生主数据模型"""
    department_id: str
    department_name: str
    doctor_id: str
    doctor_name: str
    avg_no_show_rate: float
    weekly_slots: int

    def validate(self) -> Dict[str, Any]:
        """
        校验医生主数据
        返回：is_valid, errors, warnings
        """
        errors = []
        warnings = []

        # 必填字段检查
        if not self.department_id or not self.department_id.strip():
            errors.append("department_id cannot be empty")

        if not self.department_name or not self.department_name.strip():
            errors.append("department_name cannot be empty")

        if not self.doctor_id or not self.doctor_id.strip():
            errors.append("doctor_id cannot be empty")

        if not self.doctor_name or not self.doctor_name.strip():
            errors.append("doctor_name cannot be empty")

        # avg_no_show_rate 范围检查
        if not isinstance(self.avg_no_show_rate, (int, float)):
            errors.append(f"avg_no_show_rate must be numeric, got: {type(self.avg_no_show_rate)}")
        elif self.avg_no_show_rate < 0 or self.avg_no_show_rate > 1:
            errors.append(f"avg_no_show_rate must be in [0, 1], got: {self.avg_no_show_rate}")

        # weekly_slots 检查
        if not isinstance(self.weekly_slots, int):
            errors.append(f"weekly_slots must be integer, got: {type(self.weekly_slots)}")
        elif self.weekly_slots <= 0:
            errors.append(f"weekly_slots must be positive, got: {self.weekly_slots}")

        return {
            'is_valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DoctorMaster':
        """从字典创建 DoctorMaster"""
        return cls(
            department_id=data.get('department_id', ''),
            department_name=data.get('department_name', ''),
            doctor_id=data.get('doctor_id', ''),
            doctor_name=data.get('doctor_name', ''),
            avg_no_show_rate=float(data.get('avg_no_show_rate', 0)),
            weekly_slots=int(data.get('weekly_slots', 0))
        )


def validate_appointment(data: Dict[str, Any]) -> Dict[str, Any]:
    """快捷函数：校验预约记录字典"""
    record = AppointmentRecord.from_dict(data)
    return record.validate()


def validate_weather(data: Dict[str, Any]) -> Dict[str, Any]:
    """快捷函数：校验天气记录字典"""
    record = WeatherRecord.from_dict(data)
    return record.validate()


def validate_master(data: Dict[str, Any]) -> Dict[str, Any]:
    """快捷函数：校验医生主数据字典"""
    record = DoctorMaster.from_dict(data)
    return record.validate()


def validate_appointments_batch(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """批量校验预约记录"""
    results = []
    total_errors = []
    total_warnings = []

    for i, data in enumerate(records):
        result = validate_appointment(data)
        if not result['is_valid']:
            total_errors.append(f"Record {i}: {result['errors']}")
        results.append(result)

    return {
        'is_valid': len(total_errors) == 0,
        'total_errors': len(total_errors),
        'total_warnings': len(total_warnings),
        'details': results
    }


def validate_weather_batch(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """批量校验天气记录"""
    results = []
    total_errors = []

    for i, data in enumerate(records):
        result = validate_weather(data)
        if not result['is_valid']:
            total_errors.append(f"Record {i}: {result['errors']}")
        results.append(result)

    return {
        'is_valid': len(total_errors) == 0,
        'total_errors': len(total_errors),
        'details': results
    }


def validate_master_batch(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """批量校验医生主数据"""
    results = []
    total_errors = []

    for i, data in enumerate(records):
        result = validate_master(data)
        if not result['is_valid']:
            total_errors.append(f"Record {i}: {result['errors']}")
        results.append(result)

    return {
        'is_valid': len(total_errors) == 0,
        'total_errors': len(total_errors),
        'details': results
    }