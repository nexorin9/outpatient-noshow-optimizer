"""
门诊爽约预测与候诊窗口优化系统 - CLI 主入口
使用 argparse 实现子命令：predict, optimize, report, demo
"""
import argparse
import sys
import os
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

# 尝试导入 tqdm（进度条）
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    # 如果 tqdm 不可用，创建一个空的 tqdm 类用于兼容
    class tqdm:
        def __init__(self, iterable=None, total=None, **kwargs):
            self.iterable = iterable
            self.total = total
            self.n = 0
        def __iter__(self):
            if self.iterable:
                for item in self.iterable:
                    yield item
            else:
                for i in range(self.total if self.total else 0):
                    yield i
        def update(self, n=1):
            self.n += n
        def set_description(self, desc):
            pass
        def close(self):
            pass

# 导入项目模块
from src.python.adapters import HisAppointmentAdapter, WeatherAdapter, MasterDataAdapter
from src.python.models import NoShowPredictor
from src.python.models.feature_matrix import FeatureMatrixBuilder
from src.python.engine import AppointmentScheduler, ScheduleProblem, TimeSlot


def predict_command(args):
    """
    predict 子命令：从输入文件读取预约数据，预测爽约概率
    """
    print(f"[predict] Loading appointments from: {args.input}")

    # 加载预约数据
    his_adapter = HisAppointmentAdapter()
    if args.input.endswith('.csv'):
        appointments = his_adapter.load_csv(args.input)
    elif args.input.endswith(('.xlsx', '.xls')):
        appointments = his_adapter.load_excel(args.input)
    else:
        print(f"[predict] Error: Unsupported file format. Use CSV or Excel.")
        return 1

    # 验证数据
    validation = his_adapter.validate_data()
    if not validation['is_valid']:
        print(f"[predict] Warning: Data validation issues: {validation['errors']}")

    # 加载天气数据（可选）
    weather_df = None
    if args.weather:
        print(f"[predict] Loading weather data from: {args.weather}")
        weather_adapter = WeatherAdapter()
        weather_df = weather_adapter.load_csv(args.weather)

    # 加载主数据（可选）
    master_df = None
    if args.master_data:
        print(f"[predict] Loading master data from: {args.master_data}")
        master_adapter = MasterDataAdapter()
        if args.master_data.endswith('.csv'):
            master_df = master_adapter.load_csv(args.master_data)
        elif args.master_data.endswith(('.xlsx', '.xls')):
            master_df = master_adapter.load_excel(args.master_data)

    # 构建特征矩阵
    print("[predict] Building feature matrix...")
    builder = FeatureMatrixBuilder(appointments, master_df, weather_df)
    feature_matrix = builder.build()

    # 获取特征列（排除目标变量）
    feature_names = builder.get_feature_names()
    X = feature_matrix[feature_names]

    # 加载模型
    print(f"[predict] Loading model from: {args.model}")
    predictor = NoShowPredictor(model_dir=os.path.dirname(args.model) or "models")
    try:
        predictor.load(args.model)
    except FileNotFoundError:
        print(f"[predict] Error: Model file not found: {args.model}")
        print("[predict] Please train a model first using: python scripts/train_model.py")
        return 1

    # 预测
    print("[predict] Predicting no-show probabilities...")
    # 使用 tqdm 显示预测进度
    n_samples = len(X)
    with tqdm(total=n_samples, desc="[predict] Predicting", unit="samples") as pbar:
        probas = predictor.predict_proba(X)[:, 1]
        pbar.update(n_samples)

    # 添加预测结果到原始数据
    appointments['noshow_probability'] = probas
    appointments['predicted_noshow'] = (probas >= args.threshold).astype(int)

    # 保存结果
    output_path = args.output or 'prediction_results.csv'
    appointments.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"[predict] Results saved to: {output_path}")

    # 打印统计
    total = len(appointments)
    high_risk = (probas >= args.threshold).sum()
    print(f"\n[predict] Summary:")
    print(f"  Total appointments: {total}")
    print(f"  High risk (prob >= {args.threshold}): {high_risk} ({high_risk/total*100:.1f}%)")
    print(f"  Average no-show probability: {probas.mean():.3f}")

    return 0


def optimize_command(args):
    """
    optimize 子命令：读取预测结果，调用 CP-SAT 求解器优化排班
    """
    print(f"[optimize] Loading prediction results from: {args.input}")

    # 加载预测结果
    predictions_df = None
    if args.input.endswith('.csv'):
        import pandas as pd
        predictions_df = pd.read_csv(args.input)
    elif args.input.endswith(('.xlsx', '.xls')):
        import pandas as pd
        predictions_df = pd.read_excel(args.input)
    else:
        print(f"[optimize] Error: Unsupported file format. Use CSV or Excel.")
        return 1

    # 加载主数据
    print(f"[optimize] Loading master data from: {args.master_data}")
    master_adapter = MasterDataAdapter()
    if args.master_data.endswith('.csv'):
        master_df = master_adapter.load_csv(args.master_data)
    elif args.master_data.endswith(('.xlsx', '.xls')):
        master_df = master_adapter.load_excel(args.master_data)

    # 获取科室列表
    departments = master_df['department_id'].unique().tolist()
    if args.department_filter:
        departments = [d for d in departments if d in args.department_filter]
        print(f"[optimize] Filtering to departments: {departments}")

    # 获取日期范围
    import pandas as pd
    predictions_df['appointment_date'] = pd.to_datetime(predictions_df['appointment_date'])
    dates = predictions_df['appointment_date'].dt.strftime('%Y-%m-%d').unique().tolist()

    print(f"[optimize] Optimizing for {len(departments)} departments, {len(dates)} dates")

    # 构建爽约概率字典
    noshow_prob: dict = {}
    for dept in departments:
        noshow_prob[dept] = {}
        for date in dates:
            dept_date_preds = predictions_df[
                (predictions_df['department'] == dept) &
                (predictions_df['appointment_date'].dt.strftime('%Y-%m-%d') == date)
            ]
            if not dept_date_preds.empty:
                # 计算该科室该日各时段的平均爽约率
                for slot in TimeSlot:
                    slot_hour = {'morning': 10, 'afternoon': 14, 'evening': 19}[slot.value]
                    slot_preds = dept_date_preds[
                        dept_date_preds['appointment_time'].apply(
                            lambda x: int(str(x).split(':')[0]) >= slot_hour - 4 and int(str(x).split(':')[0]) < slot_hour
                        ) if hasattr(dept_date_preds['appointment_time'].iloc[0], 'split') else True
                    ]
                    if not slot_preds.empty:
                        prob = slot_preds['noshow_probability'].mean()
                    else:
                        prob = dept_date_preds['noshow_probability'].mean()
                    noshow_prob[dept].setdefault(date, {})[slot] = prob

    # 获取科室最大出诊槽位数
    dept_max_slots = {}
    for dept in departments:
        dept_data = master_df[master_df['department_id'] == dept]
        if not dept_data.empty:
            dept_max_slots[dept] = int(dept_data['weekly_slots'].sum() / max(len(dates) / 7, 1))

    # 定义优化问题
    problem = ScheduleProblem(
        departments=departments,
        dates=dates,
        noshow_prob=noshow_prob,
        department_max_slots=dept_max_slots,
        max_capacity_per_slot=args.max_capacity or 20,
        min_departments_per_slot=args.min_departments or 1,
        max_daily_per_dept=args.max_daily or 100,
    )

    # 求解
    print(f"[optimize] Running CP-SAT solver (time limit: {args.time_limit}s)...")
    scheduler = AppointmentScheduler(problem)
    result = scheduler.solve(time_limit_seconds=args.time_limit or 30)

    print(f"\n[optimize] Solver status: {result.status}")
    print(f"[optimize] Total expected visits: {result.total_expected_visits:.2f}")
    print(f"[optimize] Improvement vs baseline: {result.improvement_vs_baseline:.2f}%")

    # 输出结果
    output_df = result.to_dataframe()
    output_path = args.output or 'optimal_slots.csv'
    output_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"[optimize] Results saved to: {output_path}")

    # 保存详细 JSON
    json_path = output_path.replace('.csv', '.json')
    import json
    json_result = {
        'status': result.status,
        'total_expected_visits': result.total_expected_visits,
        'improvement_vs_baseline': result.improvement_vs_baseline,
        'utilization': result.utilization,
        'assignments': [
            {
                'department': dv.department,
                'date': dv.date,
                'slot': dv.slot.value,
                'recommended_appointments': val,
                'expected_attendance': round(val * (1 - result.noshow_by_slot.get(dv, 0.3)), 2),
                'noshow_probability': result.noshow_by_slot.get(dv, 0.3),
            }
            for dv, val in result.assignment.items()
        ]
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_result, f, ensure_ascii=False, indent=2)
    print(f"[optimize] JSON results saved to: {json_path}")

    return 0


def report_command(args):
    """
    report 子命令：生成爽约分析报告
    """
    print(f"[report] Generating report...")

    import pandas as pd
    from jinja2 import Template
    from pathlib import Path

    # 加载预测结果
    if args.input:
        if args.input.endswith('.csv'):
            predictions_df = pd.read_csv(args.input)
        else:
            predictions_df = pd.read_excel(args.input)
    else:
        # 尝试默认路径
        default_path = 'prediction_results.csv'
        if os.path.exists(default_path):
            predictions_df = pd.read_csv(default_path)
        else:
            print(f"[report] Error: No input file specified and prediction_results.csv not found.")
            return 1

    # 确保 noshow_probability 列存在
    if 'noshow_probability' not in predictions_df.columns:
        print(f"[report] Error: noshow_probability column not found in input file.")
        return 1

    # 生成科室爽约率排名
    print("[report] Computing department no-show ranking...")
    dept_noshow = predictions_df.groupby('department').agg(
        total=('noshow_probability', 'count'),
        avg_noshow_prob=('noshow_probability', 'mean'),
        high_risk_count=('predicted_noshow', 'sum') if 'predicted_noshow' in predictions_df.columns else ('noshow_probability', lambda x: (x >= 0.5).sum())
    ).sort_values('avg_noshow_prob', ascending=False)

    # 生成高风险患者列表
    print("[report] Identifying high-risk patients...")
    high_risk = predictions_df[predictions_df['noshow_probability'] >= 0.5].sort_values(
        'noshow_probability', ascending=False
    ).head(50)

    high_risk_patients = []
    for _, row in high_risk.iterrows():
        high_risk_patients.append({
            'patient_id': str(row.get('patient_id', 'N/A')),
            'department': str(row.get('department', 'N/A')),
            'doctor': str(row.get('doctor', 'N/A')),
            'appointment_date': str(row.get('appointment_date', 'N/A')),
            'appointment_time': str(row.get('appointment_time', 'N/A')),
            'noshow_probability': float(row['noshow_probability']),
        })

    # 准备报告数据
    summary = {
        'generated_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_appointments': len(predictions_df),
        'high_risk_count': int((predictions_df['noshow_probability'] >= 0.5).sum()),
        'average_noshow_probability': float(predictions_df['noshow_probability'].mean()),
        'department_count': int(len(dept_noshow)),
        'department_ranking': dept_noshow.reset_index().to_dict('records'),
    }

    # 打印控制台摘要
    print("\n" + "="*60)
    print("科室爽约率排名 (Top 10)")
    print("="*60)
    print(f"{'科室':<20} {'预约数':>8} {'平均爽约概率':>12} {'高风险数':>10}")
    print("-"*60)
    for idx, row in enumerate(dept_noshow.head(10).itertuples(), 1):
        print(f"{row.Index:<20} {int(row.total):>8} {row.avg_noshow_prob:>12.3f} {int(row.high_risk_count):>10}")

    print("\n" + "="*60)
    print("高风险患者列表 (Top 20)")
    print("="*60)
    print(f"{'患者ID':<15} {'科室':<15} {'医生':<10} {'爽约概率':>10}")
    print("-"*60)
    for _, row in high_risk.head(20).iterrows():
        print(f"{str(row.get('patient_id', 'N/A')):<15} {str(row.get('department', 'N/A')):<15} "
              f"{str(row.get('doctor', 'N/A')):<10} {row['noshow_probability']:>10.3f}")

    # 输出到文件
    if args.format in ['html', 'both']:
        html_path = args.output or 'noshow_report.html'
        print(f"[report] Rendering HTML report using Jinja2 template...")

        # 选择模板：detailed 或 standard
        template_name = 'detailed_report.html' if args.detailed else 'report_template.html'
        template_path = Path(__file__).parent.parent.parent.parent / 'templates' / template_name

        # 构建详细报告所需的额外数据
        render_kwargs = {
            'generated_at': summary['generated_at'],
            'summary': summary,
            'department_ranking': {str(row['department']): row for row in summary['department_ranking']},
            'high_risk_patients': high_risk_patients,
        }

        # 如果是详细报告，添加额外数据
        if args.detailed:
            # 数据周期
            if 'appointment_date' in predictions_df.columns:
                dates = pd.to_datetime(predictions_df['appointment_date'])
                render_kwargs['data_period'] = {
                    'start': dates.min().strftime('%Y-%m-%d') if len(dates) > 0 else 'N/A',
                    'end': dates.max().strftime('%Y-%m-%d') if len(dates) > 0 else 'N/A',
                }
            else:
                render_kwargs['data_period'] = {'start': 'N/A', 'end': 'N/A'}

            # 优化参数
            render_kwargs['optimization_params'] = {
                'time_limit': getattr(args, 'time_limit', 30),
                'max_capacity': getattr(args, 'max_capacity', 20),
            }

            # 加载最优窗口数据
            optimal_slots_data = []
            if args.optimal_slots and os.path.exists(args.optimal_slots):
                import json as json_module
                with open(args.optimal_slots, 'r', encoding='utf-8') as f:
                    opt_data = json_module.load(f)
                    if 'schedule' in opt_data:
                        for item in opt_data['schedule']:
                            if item.get('recommended_appointments', 0) > 0:
                                optimal_slots_data.append({
                                    'department': item.get('department', 'N/A'),
                                    'date': item.get('date', 'N/A'),
                                    'slot': item.get('slot', 'N/A'),
                                    'recommended': item.get('recommended_appointments', 0),
                                })
                    elif 'assignments' in opt_data:
                        for item in opt_data['assignments']:
                            if item.get('recommended_appointments', 0) > 0:
                                optimal_slots_data.append({
                                    'department': item.get('department', 'N/A'),
                                    'date': item.get('date', 'N/A'),
                                    'slot': item.get('slot', 'N/A'),
                                    'recommended': item.get('recommended_appointments', 0),
                                })
            render_kwargs['optimal_slots'] = optimal_slots_data

            # 计算改善幅度
            render_kwargs['summary']['improvement'] = opt_data.get('improvement', {}).get('relative_improvement_pct', 0) if optimal_slots_data else 0
            render_kwargs['summary']['expected_visits'] = opt_data.get('total_expected_visits', 0) if optimal_slots_data else 0

            # 计算趋势数据（按科室按日期的爽约率）
            trend_data = {'dates': {}}
            if 'appointment_date' in predictions_df.columns and 'noshow_probability' in predictions_df.columns:
                predictions_df['_date_str'] = pd.to_datetime(predictions_df['appointment_date']).dt.strftime('%Y-%m-%d')
                for dept in predictions_df['department'].unique():
                    dept_preds = predictions_df[predictions_df['department'] == dept]
                    for date, group in dept_preds.groupby('_date_str'):
                        trend_data['dates'][date] = trend_data['dates'].get(date, [])
                        trend_data.setdefault(dept, {})[date] = group['noshow_probability'].mean()
            render_kwargs['trend_data'] = trend_data

            # 计算时段分析数据
            if 'appointment_time' in predictions_df.columns:
                def get_slot(time_val):
                    try:
                        hour = int(str(time_val).split(':')[0])
                        if hour < 12:
                            return '上午'
                        elif hour < 18:
                            return '下午'
                        else:
                            return '晚间'
                    except:
                        return '未知'

                predictions_df['_slot'] = predictions_df['appointment_time'].apply(get_slot)
                slot_stats = predictions_df.groupby('_slot')['noshow_probability'].mean()
                slot_map = {'上午': 0, '下午': 1, '晚间': 2}
                render_kwargs['time_slot_data'] = {
                    'labels': ['上午', '下午', '晚间'],
                    'probabilities': [slot_stats.get(k, 0) for k in ['上午', '下午', '晚间']],
                }
            else:
                render_kwargs['time_slot_data'] = {'labels': ['上午', '下午', '晚间'], 'probabilities': [0, 0, 0]}

        if template_path.exists():
            with open(template_path, 'r', encoding='utf-8') as f:
                template_content = f.read()
            template = Template(template_content)
            html_content = template.render(**render_kwargs)
        else:
            # fallback: 简单 HTML
            html_content = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>门诊爽约分析报告</title></head>
<body><h1>门诊爽约分析报告</h1>
<p>生成时间: {summary['generated_at']}</p>
<p>总预约数: {summary['total_appointments']}</p>
<p>高风险患者: {summary['high_risk_count']}</p>
<p>平均爽约概率: {summary['average_noshow_probability']:.1%}</p>
</body></html>"""

        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"[report] HTML report saved to: {html_path}")

    if args.format in ['json', 'both']:
        json_path = args.output_json or 'report_summary.json'
        json_summary = {
            'generated_at': summary['generated_at'],
            'total_appointments': summary['total_appointments'],
            'high_risk_count': summary['high_risk_count'],
            'average_noshow_probability': summary['average_noshow_probability'],
            'department_count': summary['department_count'],
            'department_ranking': dept_noshow.to_dict('index'),
            'high_risk_patients': high_risk_patients,
        }
        import json
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_summary, f, ensure_ascii=False, indent=2)
        print(f"[report] JSON summary saved to: {json_path}")

    if args.format in ['csv', 'both']:
        csv_path = args.output_csv or 'department_noshow_ranking.csv'
        dept_noshow.to_csv(csv_path, encoding='utf-8-sig')
        print(f"[report] CSV ranking saved to: {csv_path}")

    print("\n[report] Report generation complete!")
    return 0


def run_demo_pipeline(
    appointments_path: str,
    weather_path: str,
    master_path: str,
    output_dir: str = 'demo_output',
    time_limit: int = 30
) -> dict:
    """
    使用指定的数据文件运行完整演示流程：训练 → 预测 → 优化 → 报告

    Args:
        appointments_path: 预约数据文件路径
        weather_path: 天气数据文件路径
        master_path: 主数据文件路径
        output_dir: 输出目录
        time_limit: CP-SAT 求解超时秒数

    Returns:
        dict: 包含各步骤结果的字典
    """
    import pandas as pd
    from pathlib import Path

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Step 1: 加载数据
    print("[demo] Loading sample data...")
    his_adapter = HisAppointmentAdapter()
    appointments_df = his_adapter.load_csv(appointments_path)

    weather_adapter = WeatherAdapter()
    weather_df = weather_adapter.load_csv(weather_path)

    master_adapter = MasterDataAdapter()
    master_df = master_adapter.load_csv(master_path)

    print(f"[demo] Loaded {len(appointments_df)} appointments, "
          f"{len(weather_df)} weather records, "
          f"{len(master_df)} master records")

    # Step 2: 构建特征矩阵并训练
    print("\n[demo] Step 1: Training prediction model...")
    builder = FeatureMatrixBuilder(appointments_df, master_df, weather_df)
    feature_matrix = builder.build()
    feature_names = builder.get_feature_names()

    if len(feature_matrix) != len(appointments_df):
        X = feature_matrix[feature_names].values
    else:
        X = feature_matrix[feature_names].values

    y = feature_matrix['_is_noshow'].values

    predictor = NoShowPredictor(model_dir=str(output_path / 'models'))
    metrics = predictor.train(
        pd.DataFrame(X, columns=feature_names),
        pd.Series(y, name='_is_noshow')
    )
    predictor.save(str(output_path / 'models' / 'noshow_model.pkl'))
    print(f"[demo] Model trained! AUC: {metrics['auc']:.4f}")

    # Step 3: 预测
    print("\n[demo] Step 2: Predicting no-show probabilities...")
    probas = predictor.predict_proba(pd.DataFrame(X, columns=feature_names))

    n_original = min(len(appointments_df), len(probas))
    result_df = appointments_df.iloc[:n_original].copy()
    result_df['noshow_probability'] = probas[:n_original, 1]
    result_df['predicted_noshow'] = (probas[:n_original, 1] >= 0.5).astype(int)

    test_appointments = result_df[result_df['status'].isin(['已完成', '爽约'])].copy()

    pred_path = output_path / 'sample_predictions.csv'
    result_df.to_csv(pred_path, index=False, encoding='utf-8')
    print(f"[demo] Predictions saved: {pred_path}")
    print(f"[demo] High risk count: {(probas[:n_original, 1] >= 0.5).sum()}")

    # Step 4: 优化排班
    print("\n[demo] Step 3: Optimizing schedule...")
    dates = test_appointments['appointment_date'].unique()[:7].tolist()
    noshow_prob = {}
    for dept in test_appointments['department'].unique():
        noshow_prob[dept] = {}
        for date in dates:
            subset = test_appointments[
                (test_appointments['department'] == dept) &
                (test_appointments['appointment_date'] == date)
            ]
            if not subset.empty:
                for slot in TimeSlot:
                    noshow_prob[dept].setdefault(str(date), {})[slot] = subset['noshow_probability'].mean()

    dept_max_slots = master_df.groupby('department_id')['weekly_slots'].sum().to_dict()
    dept_id_to_name = dict(zip(master_df['department_id'], master_df['department_name']))
    departments = [dept_id_to_name.get(d, d) for d in noshow_prob.keys()]

    problem = ScheduleProblem(
        departments=departments,
        dates=[str(d) for d in dates],
        noshow_prob={dept_id_to_name.get(d, d): v for d, v in noshow_prob.items()},
        department_max_slots=dept_max_slots,
    )

    scheduler = AppointmentScheduler(problem)
    result = scheduler.solve(time_limit_seconds=time_limit)

    opt_path = output_path / 'optimal_slots.csv'
    result.to_dataframe().to_csv(opt_path, index=False, encoding='utf-8')
    print(f"[demo] Optimization saved: {opt_path}")
    print(f"[demo] Status: {result.status}, Improvement: {result.improvement_vs_baseline:.2f}%")

    # Step 5: 生成报告
    print("\n[demo] Step 4: Generating report...")
    dept_noshow = test_appointments.groupby('department').agg(
        total=('noshow_probability', 'count'),
        avg_noshow_prob=('noshow_probability', 'mean'),
    ).sort_values('avg_noshow_prob', ascending=False)

    report_path = output_path / 'demo_report.csv'
    dept_noshow.to_csv(report_path, encoding='utf-8-sig')
    print(f"[demo] Report saved: {report_path}")

    return {
        'predictions': str(pred_path),
        'optimization': str(opt_path),
        'report': str(report_path),
        'auc': metrics['auc'],
        'status': result.status,
        'improvement': result.improvement_vs_baseline,
    }


def demo_command(args):
    """
    demo 子命令：使用内置模拟数据完整演示全流程
    """
    print("[demo] Running demo with sample data...")
    print("="*60)

    # 使用 data/demo/ 目录下的预生成示例数据
    data_dir = Path(__file__).parent.parent.parent.parent / 'data' / 'demo'
    appointments_path = data_dir / 'sample_appointments.csv'
    weather_path = data_dir / 'sample_weather.csv'
    master_path = data_dir / 'sample_master.csv'

    # 检查数据文件是否存在
    if not appointments_path.exists():
        print(f"[demo] Error: Sample appointments not found: {appointments_path}")
        return 1
    if not weather_path.exists():
        print(f"[demo] Error: Sample weather data not found: {weather_path}")
        return 1
    if not master_path.exists():
        print(f"[demo] Error: Sample master data not found: {master_path}")
        return 1

    print(f"[demo] Using sample data from: {data_dir}")

    # 创建 demo 输出目录
    demo_output = Path('demo_output')
    demo_output.mkdir(exist_ok=True)

    # 将示例数据复制到 demo_output/（供用户查看和使用）
    import shutil
    for src_file, dst_name in [
        (appointments_path, 'sample_appointments.csv'),
        (weather_path, 'sample_weather.csv'),
        (master_path, 'sample_master.csv'),
    ]:
        shutil.copy2(src_file, demo_output / dst_name)
        print(f"[demo] Copied sample data: {dst_name}")

    # 运行完整流程（使用已复制到 demo_output/ 的数据）
    result = run_demo_pipeline(
        appointments_path=str(demo_output / 'sample_appointments.csv'),
        weather_path=str(demo_output / 'sample_weather.csv'),
        master_path=str(demo_output / 'sample_master.csv'),
        output_dir=str(demo_output),
        time_limit=30,
    )

    print("\n" + "="*60)
    print("[demo] Demo complete! Output files in: demo_output/")
    print("="*60)
    print(f"\nFiles created:")
    for f in demo_output.rglob('*'):
        if f.is_file():
            print(f"  - {f.relative_to(demo_output)}")

    return 0


def predict_main():
    """noshow-predict 命令入口（用于 entry_points）"""
    import argparse
    parser = argparse.ArgumentParser(description='预测爽约概率')
    parser.add_argument('--input', '-i', required=True, help='输入预约数据文件（CSV/Excel）')
    parser.add_argument('--output', '-o', help='输出文件路径（CSV）')
    parser.add_argument('--model', '-m', default='models/noshow_model.pkl', help='模型文件路径')
    parser.add_argument('--weather', '-w', help='天气数据文件（CSV）')
    parser.add_argument('--master-data', '-d', help='科室/医生主数据文件（CSV/Excel）')
    parser.add_argument('--threshold', '-t', type=float, default=0.5, help='爽约概率阈值（默认0.5）')
    args = parser.parse_args()
    return predict_command(args)


def optimize_main():
    """noshow-optimize 命令入口（用于 entry_points）"""
    import argparse
    parser = argparse.ArgumentParser(description='优化候诊窗口排班')
    parser.add_argument('--input', '-i', required=True, help='预测结果文件（CSV/Excel）')
    parser.add_argument('--output', '-o', help='输出文件路径（CSV）')
    parser.add_argument('--master-data', '-d', required=True, help='科室/医生主数据文件（CSV/Excel）')
    parser.add_argument('--time-limit', '-t', type=int, default=30, help='CP-SAT超时秒数（默认30）')
    parser.add_argument('--department-filter', '-f', nargs='+', help='只优化指定科室')
    parser.add_argument('--max-capacity', type=int, help='每时段最大预约数')
    parser.add_argument('--min-departments', type=int, help='每时段最少开诊科室数')
    parser.add_argument('--max-daily', type=int, help='每日每科最大预约数')
    args = parser.parse_args()
    return optimize_command(args)


def report_main():
    """noshow-report 命令入口（用于 entry_points）"""
    import argparse
    parser = argparse.ArgumentParser(description='生成爽约分析报告')
    parser.add_argument('--input', '-i', help='预测结果文件（CSV/Excel）')
    parser.add_argument('--output', '-o', help='HTML输出路径')
    parser.add_argument('--output-json', help='JSON输出路径')
    parser.add_argument('--output-csv', help='CSV输出路径（科室排名）')
    parser.add_argument('--format', '-f', choices=['html', 'json', 'csv', 'both'], default='csv', help='输出格式')
    parser.add_argument('--detailed', action='store_true', help='生成详细报告（含趋势图、时段分析、最优窗口）')
    parser.add_argument('--optimal-slots', help='最优窗口JSON文件（detailed报告用）')
    args = parser.parse_args()
    return report_command(args)


def main():
    """CLI 主入口"""
    parser = argparse.ArgumentParser(
        description='门诊爽约预测与候诊窗口优化系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 预测爽约概率
  python -m src.python.cli.main predict --input data/appointments.csv --model models/noshow_model.pkl

  # 优化排班
  python -m src.python.cli.main optimize --input prediction_results.csv --master-data data/master.csv

  # 生成报告
  python -m src.python.cli.main report --input prediction_results.csv

  # 运行演示
  python -m src.python.cli.main demo
"""
    )

    subparsers = parser.add_subparsers(dest='command', help='子命令')

    # predict 子命令
    predict_parser = subparsers.add_parser('predict', help='预测爽约概率')
    predict_parser.add_argument('--input', '-i', required=True, help='输入预约数据文件（CSV/Excel）')
    predict_parser.add_argument('--output', '-o', help='输出文件路径（CSV）')
    predict_parser.add_argument('--model', '-m', default='models/noshow_model.pkl', help='模型文件路径')
    predict_parser.add_argument('--weather', '-w', help='天气数据文件（CSV）')
    predict_parser.add_argument('--master-data', '-d', help='科室/医生主数据文件（CSV/Excel）')
    predict_parser.add_argument('--threshold', '-t', type=float, default=0.5, help='爽约概率阈值（默认0.5）')

    # optimize 子命令
    optimize_parser = subparsers.add_parser('optimize', help='优化候诊窗口排班')
    optimize_parser.add_argument('--input', '-i', required=True, help='预测结果文件（CSV/Excel）')
    optimize_parser.add_argument('--output', '-o', help='输出文件路径（CSV）')
    optimize_parser.add_argument('--master-data', '-d', required=True, help='科室/医生主数据文件（CSV/Excel）')
    optimize_parser.add_argument('--time-limit', '-t', type=int, default=30, help='CP-SAT超时秒数（默认30）')
    optimize_parser.add_argument('--department-filter', '-f', nargs='+', help='只优化指定科室')
    optimize_parser.add_argument('--max-capacity', type=int, help='每时段最大预约数')
    optimize_parser.add_argument('--min-departments', type=int, help='每时段最少开诊科室数')
    optimize_parser.add_argument('--max-daily', type=int, help='每日每科最大预约数')

    # report 子命令
    report_parser = subparsers.add_parser('report', help='生成爽约分析报告')
    report_parser.add_argument('--input', '-i', help='预测结果文件（CSV/Excel）')
    report_parser.add_argument('--output', '-o', help='HTML输出路径')
    report_parser.add_argument('--output-json', help='JSON输出路径')
    report_parser.add_argument('--output-csv', help='CSV输出路径（科室排名）')
    report_parser.add_argument('--format', '-f', choices=['html', 'json', 'csv', 'both'], default='csv', help='输出格式')
    report_parser.add_argument('--detailed', action='store_true', help='生成详细报告（含趋势图、时段分析、最优窗口）')
    report_parser.add_argument('--optimal-slots', help='最优窗口JSON文件（detailed报告用）')

    # demo 子命令
    demo_parser = subparsers.add_parser('demo', help='使用内置模拟数据运行完整演示')

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    # 根据子命令分发
    if args.command == 'predict':
        return predict_command(args)
    elif args.command == 'optimize':
        return optimize_command(args)
    elif args.command == 'report':
        return report_command(args)
    elif args.command == 'demo':
        return demo_command(args)
    else:
        parser.print_help()
        return 1


if __name__ == '__main__':
    sys.exit(main())