"""
爽约预测模型测试
"""
import os
import pickle
import tempfile
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.python.models.noshow_predictor import NoShowPredictor


# ---- 模拟数据生成 ----

def _make_sample_data(n_samples: int = 300, random_state: int = 42):
    """生成二分类模拟数据（模拟爽约特征）"""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        n_classes=2,
        weights=[0.7, 0.3],  # 70% 未爽约，30% 爽约
        random_state=random_state,
    )
    feature_names = [
        'lead_days', 'patient_noshow_count', 'patient_noshow_rate',
        'patient_total_appointments', 'patient_last_noshow',
        'day_of_week', 'is_weekend', 'is_holiday',
        'dept_avg_noshow_rate', 'doctor_noshow_rate',
    ]
    df = pd.DataFrame(X, columns=feature_names)
    return df, pd.Series(y, name='is_noshow')


class TestNoShowPredictor:
    """NoShowPredictor 测试类"""

    @pytest.fixture
    def sample_data(self):
        """生成样本数据"""
        X, y = _make_sample_data(n_samples=300, random_state=42)
        return X, y

    @pytest.fixture
    def predictor(self):
        """创建预测器实例"""
        return NoShowPredictor(model_dir=tempfile.mkdtemp())

    def test_init(self, predictor):
        """测试初始化"""
        assert predictor.model is None
        assert predictor.feature_names == []
        assert isinstance(predictor.model_dir, os.PathLike)

    def test_train(self, predictor, sample_data):
        """测试训练"""
        X, y = sample_data
        result = predictor.train(X, y, test_size=0.2, random_state=42, n_estimators=50)

        # 验证返回指标
        assert 'auc' in result
        assert 'accuracy' in result
        assert 'precision' in result
        assert 'recall' in result
        assert 'f1' in result
        assert 'confusion_matrix' in result
        assert 'n_features' in result
        assert 'train_size' in result
        assert 'test_size' in result

        # 指标范围合理
        assert 0 <= result['accuracy'] <= 1
        assert 0 <= result['precision'] <= 1
        assert 0 <= result['recall'] <= 1
        assert 0 <= result['f1'] <= 1
        assert 0 <= result['auc'] <= 1

        # 确认模型已训练
        assert predictor.model is not None
        assert len(predictor.feature_names) == 10

    def test_train_auc_improves(self, predictor, sample_data):
        """测试 AUC > 0.5（随机基线）"""
        X, y = sample_data
        result = predictor.train(X, y, test_size=0.2, random_state=42, n_estimators=50)
        # 有意义的模型 AUC 应 > 0.5
        assert result['auc'] > 0.5

    def test_predict_proba(self, predictor, sample_data):
        """测试概率预测"""
        X, y = sample_data
        predictor.train(X, y, test_size=0.2, random_state=42, n_estimators=50)

        proba = predictor.predict_proba(X)
        assert proba.shape == (len(X), 2)
        # 概率范围 [0, 1]
        assert proba[:, 0].min() >= 0
        assert proba[:, 1].max() <= 1
        # 两列和为 1
        np.testing.assert_array_almost_equal(proba.sum(axis=1), 1.0)

    def test_predict(self, predictor, sample_data):
        """测试标签预测"""
        X, y = sample_data
        predictor.train(X, y, test_size=0.2, random_state=42, n_estimators=50)

        labels = predictor.predict(X, threshold=0.5)
        assert labels.shape == (len(X),)
        assert set(labels).issubset({0, 1})

    def test_predict_custom_threshold(self, predictor, sample_data):
        """测试自定义阈值"""
        X, y = sample_data
        predictor.train(X, y, test_size=0.2, random_state=42, n_estimators=50)

        # 高阈值：更少正例
        labels_high = predictor.predict(X, threshold=0.9)
        # 低阈值：更多正例
        labels_low = predictor.predict(X, threshold=0.1)

        assert labels_high.sum() <= labels_low.sum()

    def test_evaluate(self, predictor, sample_data):
        """测试评估方法"""
        X, y = sample_data
        predictor.train(X, y, test_size=0.2, random_state=42, n_estimators=50)

        metrics = predictor.evaluate(X, y, threshold=0.5)

        assert 'auc' in metrics
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'confusion_matrix' in metrics
        assert 'threshold' in metrics
        assert metrics['threshold'] == 0.5

    def test_feature_importance(self, predictor, sample_data):
        """测试特征重要性"""
        X, y = sample_data
        predictor.train(X, y, test_size=0.2, random_state=42, n_estimators=50)

        importance = predictor.get_feature_importance()
        assert importance is not None
        assert 'feature' in importance.columns
        assert 'importance' in importance.columns
        assert len(importance) == 10
        # 已按重要性降序排列
        assert importance['importance'].is_monotonic_decreasing

    def test_save_and_load(self, predictor, sample_data):
        """测试模型保存与加载"""
        X, y = sample_data
        predictor.train(X, y, test_size=0.2, random_state=42, n_estimators=50)

        # 保存
        saved_path = predictor.save()
        assert os.path.exists(saved_path)

        # 加载到新实例
        new_predictor = NoShowPredictor(model_dir=os.path.dirname(saved_path))
        new_predictor.load(saved_path)

        # 验证加载后预测一致
        proba1 = predictor.predict_proba(X)
        proba2 = new_predictor.predict_proba(X)
        np.testing.assert_array_almost_equal(proba1, proba2)
        assert predictor.feature_names == new_predictor.feature_names

    def test_predict_without_train_raises(self, predictor, sample_data):
        """测试未训练时调用 predict 抛出异常"""
        X, _ = sample_data
        with pytest.raises(ValueError, match="not trained"):
            predictor.predict_proba(X)

    def test_load_nonexistent_raises(self, predictor):
        """测试加载不存在文件抛出异常"""
        with pytest.raises(FileNotFoundError):
            predictor.load("nonexistent_path/model.pkl")

    def test_binary_class_weight(self, sample_data):
        """测试 class_weight 参数"""
        X, y = sample_data
        predictor = NoShowPredictor(model_dir=tempfile.mkdtemp())
        result = predictor.train(
            X, y, test_size=0.2, random_state=42,
            n_estimators=50, is_unbalance=True
        )
        assert result['auc'] > 0.5

    def test_feature_names_after_train(self, predictor, sample_data):
        """测试训练后特征名正确"""
        X, y = sample_data
        predictor.train(X, y, test_size=0.2, random_state=42, n_estimators=50)
        assert predictor.feature_names == list(X.columns)

    def test_lgbm_early_stopping(self, sample_data):
        """测试早停机制生效（更多迭代但早停）"""
        X, y = sample_data
        predictor = NoShowPredictor(model_dir=tempfile.mkdtemp())
        result = predictor.train(
            X, y, test_size=0.2, random_state=42,
            n_estimators=500  # 多迭代
        )
        # 早停后 best_iteration 应 < n_estimators
        assert result['best_iteration'] < 500
