"""Evaluation metrics for binary mortality prediction.

ROC-AUC : area under the ROC curve (ranking quality).
PR-AUC  : area under the precision-recall curve (matters when positives are rare).
minRP   : max over thresholds of min(recall, precision) (a single operating point
          where precision and recall are both as high as possible).
"""

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score


def evaluate(y_true, y_score):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.min() == y_true.max():  # only one class present: metrics undefined
        return {"auroc": float("nan"), "auprc": float("nan"), "minrp": float("nan")}
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return {
        "auroc": float(roc_auc_score(y_true, y_score)),
        "auprc": float(auc(recall, precision)),
        "minrp": float(np.max(np.minimum(precision, recall))),
    }
