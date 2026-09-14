"""山火发生概率模型训练与评估。

刻意做了三套验证方案的对比，因为这是这类模型最容易自欺的地方：

* ``random``   普通 KFold —— 同一场火的邻近像元会同时进训练集和验证集，AUC 虚高；
* ``spatial``  按 0.05 度空间分块的 GroupKFold —— 验证块与训练块空间不重叠；
* ``temporal`` 按年份切分 —— 用历史年训练、最后一年测试，最接近上线后的真实处境。

对外汇报只认后两个数字。首选 LightGBM，环境缺失时自动回退到
sklearn 的 HistGradientBoostingClassifier，二者接口在本模块内已统一。
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from .features import CATEGORICAL, FEATURES

try:                                                     # LightGBM 为首选实现
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:                                      # 回退实现，保证流程可跑通
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_LGB = False

LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, max_depth=-1,
                  min_data_in_leaf=40, feature_fraction=0.85, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=1.0, verbose=-1, n_estimators=500)


@dataclass
class FireModel:
    """训练好的模型及其元信息。"""

    booster: object
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    backend: str = "lightgbm" if HAS_LGB else "sklearn-hgb"
    metrics: dict = field(default_factory=dict)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """返回火点发生概率。"""
        xx = _prepare(x[self.features])
        if self.backend == "lightgbm":
            return self.booster.predict_proba(xx)[:, 1]
        return self.booster.predict_proba(xx)[:, 1]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        with open(path.with_suffix(".metrics.json"), "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, ensure_ascii=False, indent=2)
        return path

    @staticmethod
    def load(path: str | Path) -> "FireModel":
        with open(path, "rb") as f:
            return pickle.load(f)


def _prepare(x: pd.DataFrame) -> pd.DataFrame:
    """统一类别特征的处理方式。"""
    xx = x.copy()
    for c in CATEGORICAL:
        if c in xx.columns:
            xx[c] = xx[c].astype("category" if HAS_LGB else "float64")
    return xx


def _new_model():
    if HAS_LGB:
        return lgb.LGBMClassifier(**LGB_PARAMS)
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, max_leaf_nodes=31,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          early_stopping=False, random_state=0)


def _fit(x: pd.DataFrame, y: np.ndarray):
    model = _new_model()
    model.fit(_prepare(x[FEATURES]), y)
    return model


def _score(y_true: np.ndarray, p: np.ndarray) -> dict:
    return {"auc": round(float(roc_auc_score(y_true, p)), 4),
            "pr_auc": round(float(average_precision_score(y_true, p)), 4),
            "n": int(len(y_true)), "pos_rate": round(float(np.mean(y_true)), 4)}


def cross_validate(x: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                   dates: pd.Series, n_splits: int = 5) -> dict:
    """三套验证方案各跑一遍，返回可直接写进报告的指标字典。"""
    out: dict[str, dict] = {}

    # ---- 随机 KFold：故意保留，用来展示空间自相关带来的乐观偏差
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=0).split(x, y):
        oof[va] = _fit(x.iloc[tr], y[tr]).predict_proba(_prepare(x.iloc[va][FEATURES]))[:, 1]
    out["random_kfold"] = _score(y, oof)

    # ---- 空间分块 GroupKFold
    uniq = np.unique(groups)
    if len(uniq) >= n_splits:
        oof = np.zeros(len(y))
        for tr, va in GroupKFold(n_splits=n_splits).split(x, y, groups=groups):
            oof[va] = _fit(x.iloc[tr], y[tr]).predict_proba(_prepare(x.iloc[va][FEATURES]))[:, 1]
        out["spatial_blockcv"] = _score(y, oof)

    # ---- 时间外推：最后一年做测试集
    year = pd.to_datetime(dates).dt.year.to_numpy()
    last = year.max()
    tr, va = year < last, year == last
    if tr.sum() > 100 and va.sum() > 50 and len(np.unique(y[va])) == 2:
        p = _fit(x[tr], y[tr]).predict_proba(_prepare(x[va][FEATURES]))[:, 1]
        out["temporal_holdout"] = _score(y[va], p) | {"test_year": int(last)}
    return out


def feature_importance(model: FireModel, x: pd.DataFrame, y: np.ndarray,
                       n_repeat: int = 5, seed: int = 0) -> pd.DataFrame:
    """排列重要性（按 AUC 下降量），比 split/gain 更贴近业务解释。"""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict(x))
    rows = []
    for f in model.features:
        drops = []
        for _ in range(n_repeat):
            xs = x.copy()
            xs[f] = rng.permutation(xs[f].to_numpy())
            drops.append(base - roc_auc_score(y, model.predict(xs)))
        rows.append({"feature": f, "auc_drop": float(np.mean(drops))})
    return pd.DataFrame(rows).sort_values("auc_drop", ascending=False).reset_index(drop=True)


def train_final(x: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                dates: pd.Series, n_splits: int = 5) -> FireModel:
    """先做三套验证，再用全量数据训练最终模型。"""
    metrics = cross_validate(x, y, groups, dates, n_splits=n_splits)
    model = FireModel(booster=_fit(x, y), metrics=metrics)
    return model
