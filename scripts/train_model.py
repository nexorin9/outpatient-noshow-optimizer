"""
训练爽约预测模型脚本

从 data/demo/ 目录读取训练数据，训练基线模型和 LightGBM 模型，
输出对比报告 (baseline_vs_lgbm.png)，保存最优模型到 models/
"""
import os
import sys
import argparse
import pickle
from pathlib import Path

# 添加 src/python 到路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "python"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix,
    roc_curve, precision_recall_curve
)

from models.feature_matrix import build_feature_matrix
from models.noshow_predictor import NoShowPredictor


def generate_demo_data(n_records: int = 500, random_seed: int = 42) -> pd.DataFrame:
    """
    生成模拟预约数据用于训练演示

    Args:
        n_records: 记录数量
        random_seed: 随机种子
    """
    np.random.seed(random_seed)

    base_date = pd.Timestamp('2024-01-01')
    departments = ['内科', '外科', '儿科', '妇科', '骨科', '眼科', '耳鼻喉科', '皮肤科', '口腔科', '中医科']
    doctors_per_dept = 3

    data = []
    patient_ids = [f"P{i:04d}" for i in range(100)]  # 100个不同患者

    for i in range(n_records):
        # 患者（有些患者有多次预约）
        patient_id = np.random.choice(patient_ids)

        # 科室和医生
        dept = np.random.choice(departments)
        doctor = f"{dept[:2]}医生{np.random.randint(1, doctors_per_dept + 1)}"

        # 日期（在基准日期后 0-180 天内）
        days_offset = np.random.randint(0, 180)
        appt_date = base_date + pd.Timedelta(days=days_offset)

        # 预约提前天数（与爽约强相关）
        lead_days = np.random.exponential(scale=10) + 1  # 平均10天，最少1天
        lead_days = int(min(max(lead_days, 1), 90))

        # 时段
        hour = np.random.choice([8, 9, 10, 11, 13, 14, 15, 16, 17])
        appt_time = f"{hour:02d}:00"

        # 爽约概率建模（与提前天数、患者历史、天气等相关）
        # 提前天数越长，爽约概率越高
        noshow_prob = 0.1 + 0.02 * lead_days

        # 如果患者之前爽约过，增加概率
        if i > 0 and np.random.rand() < 0.3:
            noshow_prob += 0.2

        # 周末爽约率略高
        if appt_date.dayofweek >= 5:
            noshow_prob += 0.05

        # 降雨天爽约率略高
        if np.random.rand() < 0.2:
            noshow_prob += 0.1

        # 限制在 0-1 之间
        noshow_prob = min(max(noshow_prob, 0.0), 0.95)

        # 根据概率决定状态
        if np.random.rand() < noshow_prob:
            status = '爽约'
        else:
            # 大部分已完成，少量取消
            status = '已完成' if np.random.rand() < 0.85 else '取消'

        data.append({
            'patient_id': patient_id,
            'department': dept,
            'doctor': doctor,
            'appointment_date': appt_date.strftime('%Y-%m-%d'),
            'appointment_time': appt_time,
            'status': status,
            'lead_days': lead_days
        })

    return pd.DataFrame(data)


def train_baseline_model(X: pd.DataFrame, y: pd.Series) -> dict:
    """
    训练基线模型：规则 lead_days > 7 预测爽约

    Returns:
        评估指标字典
    """
    # 基线规则：提前超过7天预约更容易爽约
    y_pred = (X['lead_days'] > 7).astype(int).values
    y_pred_proba = np.clip((X['lead_days'] - 7) / 30, 0, 1)  # 转换为概率

    # 计算指标
    auc = roc_auc_score(y, y_pred_proba)
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred, zero_division=0)
    recall = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)
    cm = confusion_matrix(y, y_pred)

    return {
        'auc': auc,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm.tolist(),
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }


def plot_baseline_vs_lgbm(
    baseline_metrics: dict,
    lgbm_metrics: dict,
    output_path: str
):
    """
    Plot baseline vs LightGBM model comparison

    Args:
        baseline_metrics: baseline model metrics
        lgbm_metrics: LightGBM model metrics
        output_path: output image path
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('Baseline vs LightGBM No-Show Prediction Comparison', fontsize=16, fontweight='bold')

    # 颜色设置
    baseline_color = '#FF6B6B'  # 红色系
    lgbm_color = '#4ECDC4'     # 青色系

    # ========== 1. 指标对比柱状图 ==========
    ax1 = axes[0, 0]
    metrics_names = ['AUC', 'Accuracy', 'Precision', 'Recall', 'F1']
    baseline_values = [
        baseline_metrics['auc'],
        baseline_metrics['accuracy'],
        baseline_metrics['precision'],
        baseline_metrics['recall'],
        baseline_metrics['f1']
    ]
    lgbm_values = [
        lgbm_metrics['auc'],
        lgbm_metrics['accuracy'],
        lgbm_metrics['precision'],
        lgbm_metrics['recall'],
        lgbm_metrics['f1']
    ]

    x = np.arange(len(metrics_names))
    width = 0.35

    bars1 = ax1.bar(x - width/2, baseline_values, width, label='Baseline (lead_days>7)', color=baseline_color, alpha=0.8)
    bars2 = ax1.bar(x + width/2, lgbm_values, width, label='LightGBM', color=lgbm_color, alpha=0.8)

    ax1.set_ylabel('Score')
    ax1.set_title('Metrics Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_names)
    ax1.legend()
    ax1.set_ylim(0, 1.1)
    ax1.grid(axis='y', alpha=0.3)

    # 添加数值标签
    for bar, val in zip(bars1, baseline_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    for bar, val in zip(bars2, lgbm_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    # ========== 2. ROC Curve Comparison ==========
    ax2 = axes[0, 1]

    # LightGBM ROC
    if 'y_pred_proba' in lgbm_metrics:
        fpr_lgbm, tpr_lgbm, _ = roc_curve(lgbm_metrics.get('y_true', np.array([0])), lgbm_metrics['y_pred_proba'])
        ax2.plot(fpr_lgbm, tpr_lgbm, color=lgbm_color, lw=2,
                label=f'LightGBM (AUC = {lgbm_metrics["auc"]:.4f})')

    # Baseline
    fpr_base, tpr_base, _ = roc_curve(lgbm_metrics.get('y_true', np.array([0])), baseline_metrics['y_pred_proba'])
    ax2.plot(fpr_base, tpr_base, color=baseline_color, lw=2, linestyle='--',
            label=f'Baseline (AUC = {baseline_metrics["auc"]:.4f})')

    ax2.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Guess')
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('ROC Curve Comparison')
    ax2.legend(loc='lower right')
    ax2.grid(alpha=0.3)

    # ========== 3. Confusion Matrix Comparison ==========
    ax3 = axes[1, 0]
    cm_baseline = np.array(baseline_metrics['confusion_matrix'])
    cm_lgbm = np.array(lgbm_metrics['confusion_matrix'])

    # 归一化
    cm_baseline_norm = cm_baseline.astype('float') / cm_baseline.sum(axis=1)[:, np.newaxis]
    cm_lgbm_norm = cm_lgbm.astype('float') / cm_lgbm.sum(axis=1)[:, np.newaxis]

    # 合并显示
    im = ax3.imshow([[0.5]], cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    ax3.axis('off')

    # 添加文字说明
    textstr = 'Confusion Matrix (Row: True, Col: Pred)\n\n'
    textstr += f'Baseline:\n{cm_baseline}\n(Row-normalized)\n{cm_baseline_norm.round(3)}\n\n'
    textstr += f'LightGBM:\n{cm_lgbm}\n(Row-normalized)\n{cm_lgbm_norm.round(3)}'

    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax3.text(0.5, 0.5, textstr, transform=ax3.transAxes, fontsize=9,
            verticalalignment='center', horizontalalignment='center',
            bbox=props, family='monospace')

    # ========== 4. Feature Importance (LightGBM only) ==========
    ax4 = axes[1, 1]
    if 'feature_importance' in lgbm_metrics and lgbm_metrics['feature_importance'] is not None:
        importance = lgbm_metrics['feature_importance'].head(15)  # Top 15
        y_pos = np.arange(len(importance))

        ax4.barh(y_pos, importance['importance'].values, color=lgbm_color, alpha=0.8)
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels(importance['feature'].values)
        ax4.invert_yaxis()
        ax4.set_xlabel('Importance')
        ax4.set_title('LightGBM Feature Importance (Top 15)')
        ax4.grid(axis='x', alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'Feature Importance\nN/A', transform=ax4.transAxes,
                ha='center', va='center', fontsize=14)
        ax4.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # 添加图例说明
    better_str = "outperforms" if lgbm_metrics['auc'] > baseline_metrics['auc'] else "does not outperform"
    legend_text = (
        f"Baseline Rule: lead_days > 7 => No-Show\n"
        f"LightGBM: Gradient Boosting Classifier\n"
        f"Conclusion: LightGBM {better_str} baseline "
        f"(AUC diff: {lgbm_metrics['auc'] - baseline_metrics['auc']:+.4f})"
    )
    fig.text(0.5, 0.01, legend_text, ha='center', va='bottom', fontsize=10,
            style='italic', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"对比图已保存: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='训练爽约预测模型')
    parser.add_argument('--data-dir', type=str, default='data/demo',
                       help='数据目录路径')
    parser.add_argument('--output-dir', type=str, default='models',
                       help='模型输出目录')
    parser.add_argument('--n-records', type=int, default=500,
                       help='生成模拟数据记录数')
    parser.add_argument('--test-size', type=float, default=0.2,
                       help='测试集比例')
    parser.add_argument('--random-seed', type=int, default=42,
                       help='随机种子')
    parser.add_argument('--plot-output', type=str, default='baseline_vs_lgbm.png',
                       help='对比图输出文件名')

    args = parser.parse_args()

    # 确保输出目录存在
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    print("=" * 60)
    print("门诊爽约预测模型训练")
    print("=" * 60)

    # ========== 1. 加载或生成数据 ==========
    sample_appointments_path = os.path.join(args.data_dir, 'sample_appointments.csv')

    if os.path.exists(sample_appointments_path):
        print(f"\n[1/5] 从文件加载训练数据: {sample_appointments_path}")
        appointments = pd.read_csv(sample_appointments_path)
    else:
        print(f"\n[1/5] 生成模拟训练数据 ({args.n_records} 条)...")
        appointments = generate_demo_data(n_records=args.n_records, random_seed=args.random_seed)
        # 保存生成的模拟数据
        appointments.to_csv(sample_appointments_path, index=False, encoding='utf-8')
        print(f"  模拟数据已保存: {sample_appointments_path}")

    print(f"  总记录数: {len(appointments)}")
    print(f"  爽约记录: {(appointments['status'] == '爽约').sum()}")
    print(f"  未爽约记录: {(appointments['status'] != '爽约').sum()}")

    # ========== 2. 构建特征矩阵 ==========
    print("\n[2/5] 构建特征矩阵...")
    feature_matrix = build_feature_matrix(appointments)

    # 分离特征和目标变量
    feature_cols = [c for c in feature_matrix.columns if c != '_is_noshow']
    X = feature_matrix[feature_cols]
    y = feature_matrix['_is_noshow']

    print(f"  特征数量: {len(feature_cols)}")
    print(f"  特征列表: {feature_cols}")

    # ========== 3. 训练基线模型 ==========
    print("\n[3/5] 训练基线模型 (lead_days > 7 规则)...")
    baseline_metrics = train_baseline_model(X, y)
    print(f"  AUC: {baseline_metrics['auc']:.4f}")
    print(f"  Accuracy: {baseline_metrics['accuracy']:.4f}")
    print(f"  Precision: {baseline_metrics['precision']:.4f}")
    print(f"  Recall: {baseline_metrics['recall']:.4f}")
    print(f"  F1: {baseline_metrics['f1']:.4f}")

    # ========== 4. 训练 LightGBM 模型 ==========
    print("\n[4/5] 训练 LightGBM 模型...")
    predictor = NoShowPredictor(model_dir=args.output_dir)

    lgbm_metrics = predictor.train(
        X, y,
        test_size=args.test_size,
        random_state=args.random_seed
    )

    # 保存模型
    model_path = predictor.save()
    print(f"  模型已保存: {model_path}")
    print(f"  AUC: {lgbm_metrics['auc']:.4f}")
    print(f"  Accuracy: {lgbm_metrics['accuracy']:.4f}")
    print(f"  Precision: {lgbm_metrics['precision']:.4f}")
    print(f"  Recall: {lgbm_metrics['recall']:.4f}")
    print(f"  F1: {lgbm_metrics['f1']:.4f}")

    # 添加用于绘图的数据
    lgbm_metrics['y_pred_proba'] = predictor.predict_proba(X)[:, 1]
    lgbm_metrics['y_true'] = y.values
    lgbm_metrics['feature_importance'] = predictor.get_feature_importance()

    # ========== 5. 生成对比报告 ==========
    print("\n[5/5] 生成对比报告...")

    plot_output = os.path.join(args.output_dir, args.plot_output)
    plot_baseline_vs_lgbm(baseline_metrics, lgbm_metrics, plot_output)

    # ========== 总结 ==========
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"\n模型文件: {model_path}")
    print(f"对比图: {plot_output}")

    print("\n模型对比总结:")
    print("-" * 40)
    print(f"{'指标':<15} {'基线模型':<12} {'LightGBM':<12} {'差异':<10}")
    print("-" * 40)

    for metric in ['auc', 'accuracy', 'precision', 'recall', 'f1']:
        baseline_val = baseline_metrics[metric]
        lgbm_val = lgbm_metrics[metric]
        diff = lgbm_val - baseline_val
        diff_str = f"{diff:+.4f}" if metric != 'accuracy' else f"{diff:+.4f}"
        print(f"{metric:<15} {baseline_val:<12.4f} {lgbm_val:<12.4f} {diff_str}")

    # 判断 LightGBM 是否优于基线
    improvement = lgbm_metrics['auc'] - baseline_metrics['auc']
    if improvement > 0:
        print(f"\n结论: LightGBM 优于基线模型 (AUC 提升 {improvement:.4f})")
        print("推荐使用 LightGBM 模型进行预测。")
    else:
        print(f"\n结论: LightGBM 不优于基线模型 (AUC 差异 {improvement:.4f})")
        print("考虑调整特征工程或模型参数。")

    return predictor, baseline_metrics, lgbm_metrics


if __name__ == '__main__':
    main()