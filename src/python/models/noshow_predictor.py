"""
爽约预测模型（LightGBM）
使用历史预约数据训练 LightGBM 二分类模型，预测患者爽约概率
"""
import os
import pickle
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


class NoShowPredictor:
    """爽约预测器（LightGBM）"""

    def __init__(self, model_dir: str = "models"):
        """
        初始化预测器

        Args:
            model_dir: 模型保存目录
        """
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model: Optional[lgb.LGBMClassifier] = None
        self.feature_names: list = []
        self.feature_importance_: Optional[pd.DataFrame] = None

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
        random_state: int = 42,
        **lgb_kwargs
    ) -> Dict[str, Any]:
        """
        训练 LightGBM 模型

        Args:
            X: 特征矩阵
            y: 目标变量（0=未爽约，1=爽约）
            test_size: 测试集比例
            random_state: 随机种子
            **lgb_kwargs: LightGBM 额外参数

        Returns:
            训练结果字典（包含评估指标）
        """
        # 记录特征名
        self.feature_names = list(X.columns)

        # 划分训练集/测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state,
            stratify=y
        )

        # 默认 LightGBM 参数
        default_params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'random_state': random_state,
            'n_estimators': 200,
        }
        default_params.update(lgb_kwargs)

        # 创建并训练模型
        self.model = lgb.LGBMClassifier(**default_params)
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
        )

        # 预测
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]

        # 计算评估指标
        auc = roc_auc_score(y_test, y_pred_proba)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        # 特征重要性
        self.feature_importance_ = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        return {
            'auc': auc,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm.tolist(),
            'best_iteration': self.model.best_iteration_,
            'n_features': len(self.feature_names),
            'train_size': len(X_train),
            'test_size': len(X_test),
        }

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测爽约概率

        Args:
            X: 特征矩阵

        Returns:
            概率数组（[:, 1] 为爽约概率）
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() or load() first.")

        return self.model.predict_proba(X)

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """
        预测爽约标签

        Args:
            X: 特征矩阵
            threshold: 分类阈值

        Returns:
            标签数组（0=未爽约，1=爽约）
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)

    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        评估模型性能

        Args:
            X: 特征矩阵
            y: 真实标签
            threshold: 分类阈值

        Returns:
            评估指标字典
        """
        y_pred = self.predict(X, threshold=threshold)
        y_pred_proba = self.predict_proba(X)[:, 1]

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
            'threshold': threshold,
        }

    def get_feature_importance(self) -> pd.DataFrame:
        """获取特征重要性"""
        return self.feature_importance_

    def save(self, path: Optional[str] = None) -> str:
        """
        保存模型到文件

        Args:
            path: 保存路径（默认为 models/noshow_model.pkl）

        Returns:
            实际保存路径
        """
        if self.model is None:
            raise ValueError("No model to save. Train first.")

        if path is None:
            path = self.model_dir / "noshow_model.pkl"
        else:
            path = Path(path)

        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            'model': self.model,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance_,
        }

        with open(path, 'wb') as f:
            pickle.dump(payload, f)

        return str(path)

    def load(self, path: Optional[str] = None) -> 'NoShowPredictor':
        """
        从文件加载模型

        Args:
            path: 加载路径（默认为 models/noshow_model.pkl）

        Returns:
            self
        """
        if path is None:
            path = self.model_dir / "noshow_model.pkl"
        else:
            path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        with open(path, 'rb') as f:
            payload = pickle.load(f)

        self.model = payload['model']
        self.feature_names = payload['feature_names']
        self.feature_importance_ = payload.get('feature_importance')

        return self


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_dir: str = "models",
    **kwargs
) -> Tuple[NoShowPredictor, Dict[str, Any]]:
    """
    快捷函数：训练并保存模型

    Args:
        X: 特征矩阵
        y: 目标变量
        model_dir: 模型保存目录
        **kwargs: LightGBM 参数

    Returns:
        (训练好的模型, 评估结果)
    """
    predictor = NoShowPredictor(model_dir=model_dir)
    metrics = predictor.train(X, y, **kwargs)
    predictor.save()
    return predictor, metrics
