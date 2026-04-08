#!/usr/bin/env python3
"""
生成示例数据集：sample_appointments.csv (500条), sample_weather.csv, sample_master.csv (10科室/30医生)
"""
import csv
import random
import os
from datetime import datetime, timedelta

# 配置
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 科室和医生配置（10个科室，30名医生）
DEPARTMENTS = [
    {'id': 'D001', 'name': '内科', 'doctors': [
        {'id': 'D001A', 'name': '张医生', 'noshow_rate': 0.18, 'slots': 20},
        {'id': 'D001B', 'name': '吴医生', 'noshow_rate': 0.22, 'slots': 18},
        {'id': 'D001C', 'name': '刘医生', 'noshow_rate': 0.19, 'slots': 22},
    ]},
    {'id': 'D002', 'name': '外科', 'doctors': [
        {'id': 'D002A', 'name': '李医生', 'noshow_rate': 0.25, 'slots': 22},
        {'id': 'D002B', 'name': '郑医生', 'noshow_rate': 0.20, 'slots': 20},
        {'id': 'D002C', 'name': '王医生', 'noshow_rate': 0.23, 'slots': 18},
    ]},
    {'id': 'D003', 'name': '儿科', 'doctors': [
        {'id': 'D003A', 'name': '冯医生', 'noshow_rate': 0.28, 'slots': 24},
        {'id': 'D003B', 'name': '陈医生', 'noshow_rate': 0.15, 'slots': 22},
        {'id': 'D003C', 'name': '赵医生', 'noshow_rate': 0.19, 'slots': 20},
    ]},
    {'id': 'D004', 'name': '妇科', 'doctors': [
        {'id': 'D004A', 'name': '钱医生', 'noshow_rate': 0.12, 'slots': 18},
        {'id': 'D004B', 'name': '孙医生', 'noshow_rate': 0.17, 'slots': 16},
        {'id': 'D004C', 'name': '周医生', 'noshow_rate': 0.14, 'slots': 20},
    ]},
    {'id': 'D005', 'name': '骨科', 'doctors': [
        {'id': 'D005A', 'name': '郑医生', 'noshow_rate': 0.23, 'slots': 20},
        {'id': 'D005B', 'name': '吴医生', 'noshow_rate': 0.19, 'slots': 18},
        {'id': 'D005C', 'name': '刘医生', 'noshow_rate': 0.21, 'slots': 22},
    ]},
    {'id': 'D006', 'name': '眼科', 'doctors': [
        {'id': 'D006A', 'name': '赵医生', 'noshow_rate': 0.16, 'slots': 16},
        {'id': 'D006B', 'name': '周医生', 'noshow_rate': 0.21, 'slots': 14},
        {'id': 'D006C', 'name': '张医生', 'noshow_rate': 0.18, 'slots': 18},
    ]},
    {'id': 'D007', 'name': '耳鼻喉科', 'doctors': [
        {'id': 'D007A', 'name': '孙医生', 'noshow_rate': 0.24, 'slots': 18},
        {'id': 'D007B', 'name': '吴医生', 'noshow_rate': 0.26, 'slots': 16},
        {'id': 'D007C', 'name': '李医生', 'noshow_rate': 0.22, 'slots': 20},
    ]},
    {'id': 'D008', 'name': '皮肤科', 'doctors': [
        {'id': 'D008A', 'name': '周医生', 'noshow_rate': 0.14, 'slots': 20},
        {'id': 'D008B', 'name': '郑医生', 'noshow_rate': 0.19, 'slots': 18},
        {'id': 'D008C', 'name': '王医生', 'noshow_rate': 0.16, 'slots': 22},
    ]},
    {'id': 'D009', 'name': '神经内科', 'doctors': [
        {'id': 'D009A', 'name': '陈医生', 'noshow_rate': 0.20, 'slots': 18},
        {'id': 'D009B', 'name': '刘医生', 'noshow_rate': 0.17, 'slots': 16},
        {'id': 'D009C', 'name': '赵医生', 'noshow_rate': 0.15, 'slots': 20},
    ]},
    {'id': 'D010', 'name': '心血管科', 'doctors': [
        {'id': 'D010A', 'name': '张医生', 'noshow_rate': 0.11, 'slots': 18},
        {'id': 'D010B', 'name': '李医生', 'noshow_rate': 0.13, 'slots': 16},
        {'id': 'D010C', 'name': '王医生', 'noshow_rate': 0.18, 'slots': 14},
    ]},
]

# 时段
TIMES = ['08:00', '08:30', '09:00', '09:30', '10:00', '10:30', '11:00', '11:30',
         '14:00', '14:30', '15:00', '15:30', '16:00', '16:30', '17:00']

# 状态分布
STATUS_DISTRIBUTION = [('已完成', 0.65), ('爽约', 0.25), ('取消', 0.10)]


def generate_master_data():
    """生成科室/医生主数据"""
    filepath = os.path.join(OUTPUT_DIR, 'sample_master.csv')
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['department_id', 'department_name', 'doctor_id', 'doctor_name', 'avg_no_show_rate', 'weekly_slots'])
        for dept in DEPARTMENTS:
            for doctor in dept['doctors']:
                writer.writerow([
                    dept['id'],
                    dept['name'],
                    doctor['id'],
                    doctor['name'],
                    doctor['noshow_rate'],
                    doctor['slots']
                ])
    print(f"生成: {filepath}")


def generate_weather_data():
    """生成天气数据（覆盖预约日期范围约90天）"""
    filepath = os.path.join(OUTPUT_DIR, 'sample_weather.csv')
    start_date = datetime(2026, 3, 1)
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['date', 'temperature', 'rain_probability'])
        for i in range(90):
            date = start_date + timedelta(days=i)
            # 温度：春季范围 10-28度
            temp = round(random.uniform(10, 28), 1)
            # 降雨概率
            rain_prob = round(random.uniform(0.05, 0.75), 2)
            writer.writerow([date.strftime('%Y-%m-%d'), temp, rain_prob])
    print(f"生成: {filepath}")


def generate_appointments_data():
    """生成500条预约记录"""
    filepath = os.path.join(OUTPUT_DIR, 'sample_appointments.csv')
    start_date = datetime(2026, 3, 1)
    end_date = datetime(2026, 5, 31)

    all_doctors = []
    for dept in DEPARTMENTS:
        for doctor in dept['doctors']:
            all_doctors.append({
                'dept_id': dept['id'],
                'dept_name': dept['name'],
                'doctor_id': doctor['id'],
                'doctor_name': doctor['name'],
                'noshow_rate': doctor['noshow_rate']
            })

    appointments = []
    current_date = start_date
    patient_counter = 1

    # 生成约500条记录，分布约3个月
    while len(appointments) < 500:
        for doctor in all_doctors:
            if len(appointments) >= 500:
                break

            # 每天每医生1-3个预约
            num_slots = random.randint(1, 3)
            used_times = random.sample(TIMES, min(num_slots, len(TIMES)))

            for time_slot in used_times:
                if len(appointments) >= 500:
                    break

                # 预约日期
                appt_date = current_date + timedelta(days=random.randint(0, 90))
                if appt_date > end_date:
                    appt_date = end_date

                # 提前预约天数
                lead_days = max(1, (appt_date - current_date).days)
                lead_days = min(lead_days, 30)

                # 根据医生的历史爽约率和lead_days决定状态
                status_roll = random.random()
                cumulative = 0
                status = '已完成'
                for s, prob in STATUS_DISTRIBUTION:
                    cumulative += prob
                    if status_roll < cumulative:
                        status = s
                        break

                # 如果预测爽约率高，且lead_days大，更可能爽约
                if doctor['noshow_rate'] > 0.20 and lead_days > 10:
                    if random.random() < 0.3:
                        status = '爽约'

                appointments.append({
                    'patient_id': f'S{patient_counter:04d}',
                    'department': doctor['dept_name'],
                    'doctor': doctor['doctor_name'],
                    'appointment_date': appt_date.strftime('%Y-%m-%d'),
                    'appointment_time': time_slot,
                    'status': status,
                    'lead_days': lead_days
                })
                patient_counter += 1

        current_date += timedelta(days=1)

    # 排序
    appointments.sort(key=lambda x: (x['appointment_date'], x['appointment_time']))

    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['patient_id', 'department', 'doctor', 'appointment_date', 'appointment_time', 'status', 'lead_days'])
        for appt in appointments:
            writer.writerow([
                appt['patient_id'],
                appt['department'],
                appt['doctor'],
                appt['appointment_date'],
                appt['appointment_time'],
                appt['status'],
                appt['lead_days']
            ])
    print(f"生成: {filepath}")
    return appointments


def generate_predictions_output(appointments):
    """生成预测结果输出"""
    filepath = os.path.join(OUTPUT_DIR, 'sample_predictions_output.csv')

    # 基于预约数据生成预测概率（简化模型：lead_days越长爽约概率越高，有爽约历史的更高）
    predictions = []
    for appt in appointments:
        # 基础概率
        base_prob = 0.25

        # lead_days 影响
        if appt['lead_days'] > 14:
            base_prob += 0.15
        elif appt['lead_days'] > 7:
            base_prob += 0.08

        # 科室爽约率影响
        for dept in DEPARTMENTS:
            if dept['name'] == appt['department']:
                base_prob = base_prob * 0.5 + dept['doctors'][0]['noshow_rate'] * 0.5
                break

        # 添加随机噪声
        prob = min(0.95, max(0.05, base_prob + random.uniform(-0.1, 0.1)))

        predicted_noshow = 1 if prob >= 0.4 else 0

        predictions.append({
            'patient_id': appt['patient_id'],
            'department': appt['department'],
            'doctor': appt['doctor'],
            'appointment_date': appt['appointment_date'],
            'appointment_time': appt['appointment_time'],
            'status': appt['status'],
            'lead_days': appt['lead_days'],
            'noshow_probability': round(prob, 4),
            'predicted_noshow': predicted_noshow
        })

    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['patient_id', 'department', 'doctor', 'appointment_date', 'appointment_time', 'status', 'lead_days', 'noshow_probability', 'predicted_noshow'])
        for pred in predictions:
            writer.writerow([
                pred['patient_id'],
                pred['department'],
                pred['doctor'],
                pred['appointment_date'],
                pred['appointment_time'],
                pred['status'],
                pred['lead_days'],
                pred['noshow_probability'],
                pred['predicted_noshow']
            ])
    print(f"生成: {filepath}")


if __name__ == '__main__':
    print("生成示例数据集...")
    generate_master_data()
    generate_weather_data()
    appointments = generate_appointments_data()
    generate_predictions_output(appointments)
    print("完成！")