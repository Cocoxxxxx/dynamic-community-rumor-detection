from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# 全局中文字体配置（优先用 SimHei 或 Microsoft YaHei）
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

def evaluate_with_feature_sets(
    df: pd.DataFrame,
    y: pd.Series,
    title_prefix: str = "",
    save_dir: Optional[str] = None,
) -> List[Dict[str, float]]:
    """分别用不同行为 / 社区特征配置训练并评估分类模型。

    重点考察社区特征本身的预测能力，以及其在行为特征上的增益。
    """
    # 配置 1：仅行为特征（不含任何基于虚假信息次数的比例特征）
    behavior_cols = [
        "tweets_total",
        "retweets_total",
        "replies_total",
        "follow_in_degree",
        "follow_out_degree",
    ]

    # 静态 / 动态社区特征
    static_comm_cols = [
        "static_comm_size",
        "static_internal_degree",
    ]
    dynamic_comm_cols = [
        "dyn_presence",
        "dyn_presence_ratio",
        "dyn_comm_changes",
        "dyn_avg_comm_size",
    ]

    # 多种对比配置
    configs = [
        ("behavior_only", behavior_cols),
        ("static_only", static_comm_cols),
        ("dynamic_only", dynamic_comm_cols),
        ("community_only", static_comm_cols + dynamic_comm_cols),
        (
            "behavior_plus_community",
            behavior_cols + static_comm_cols + dynamic_comm_cols,
        ),
    ]

    all_results: List[Dict[str, float]] = []

    for name, cols in configs:
        X = df[cols].values
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y.values,
            test_size=0.2,
            random_state=42,
            stratify=y.values,
        )

        # 使用随机森林提高非线性表达能力，class_weight 处理类别不平衡
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            n_jobs=-1,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        print("=" * 80)
        print(f"配置: {name}")
        print("分类报告:")
        print(classification_report(y_test, y_pred, digits=4))
        print("混淆矩阵:")
        print(confusion_matrix(y_test, y_pred))
        try:
            auc = roc_auc_score(y_test, y_prob)
            ap = average_precision_score(y_test, y_prob)
            print(f"ROC-AUC: {auc:.4f}")
            print(f"PR-AUC (Average Precision): {ap:.4f}")
        except ValueError:
            # 如果只有一个类别，AUC 指标不可计算
            print("AUC 指标无法计算（测试集中标签类别不足）。")
            auc, ap = float("nan"), float("nan")

        all_results.append(
            {
                "config": name,
                "accuracy": acc,
                "roc_auc": auc,
                "pr_auc": ap,
            }
        )

    # 可选：保存可视化图表
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        labels = [r["config"] for r in all_results]
        roc_vals = [r["roc_auc"] for r in all_results]
        pr_vals = [r["pr_auc"] for r in all_results]

        x = np.arange(len(labels))
        width = 0.35

        plt.figure(figsize=(10, 4))
        plt.bar(x - width / 2, roc_vals, width, label="ROC-AUC")
        plt.bar(x + width / 2, pr_vals, width, label="PR-AUC")
        plt.xticks(x, labels, rotation=20)
        plt.ylim(0, 1.05)
        plt.ylabel("Score")
        plt.title(f"{title_prefix} 特征配置对比" if title_prefix else "特征配置对比")
        plt.legend()
        plt.tight_layout()
        fname = f"{title_prefix}_roc_pr.png" if title_prefix else "roc_pr.png"
        plt.savefig(os.path.join(save_dir, fname), dpi=200)
        plt.close()

    return all_results


__all__ = ["evaluate_with_feature_sets"]
