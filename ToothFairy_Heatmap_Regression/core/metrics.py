"""
metrics.py
----------
评估指标计算模块：用于量化预测曲线与真实曲线之间的空间距离。

提供:
    - calculate_ASSD  : 平均对称表面距离（Average Symmetric Surface Distance）
    - calculate_HD95  : 95% Hausdorff 距离（95th-percentile Hausdorff Distance）

输入：从热图中提取的预测曲线点阵（N×2）与真实标签曲线点阵（M×2），
每行坐标格式为 [x, y]（即 [列, 行]）。
"""

import numpy as np
from scipy.spatial.distance import cdist


def _check_points(pred: np.ndarray, gt: np.ndarray) -> None:
    """验证输入点阵的合法性。"""
    if pred.ndim != 2 or pred.shape[1] != 2:
        raise ValueError(f"pred 应为 N×2 的数组，实际形状：{pred.shape}")
    if gt.ndim != 2 or gt.shape[1] != 2:
        raise ValueError(f"gt 应为 M×2 的数组，实际形状：{gt.shape}")


def _pairwise_distances(pred: np.ndarray, gt: np.ndarray) -> tuple:
    """
    计算双向最近点距离。

    Returns:
        (d_pred2gt, d_gt2pred):
            d_pred2gt: 对 pred 中每个点，到 gt 中最近点的欧氏距离，形状 (N,)。
            d_gt2pred: 对 gt 中每个点，到 pred 中最近点的欧氏距离，形状 (M,)。
    """
    # dist_matrix[i, j] = euclidean(pred[i], gt[j])
    dist_matrix = cdist(pred.astype(np.float64), gt.astype(np.float64), metric="euclidean")
    d_pred2gt = dist_matrix.min(axis=1)  # 每个 pred 点到最近 gt 点的距离
    d_gt2pred = dist_matrix.min(axis=0)  # 每个 gt 点到最近 pred 点的距离
    return d_pred2gt, d_gt2pred


def calculate_ASSD(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    计算平均对称表面距离（Average Symmetric Surface Distance, ASSD）。

    ASSD = (mean(d_pred2gt) + mean(d_gt2pred)) / 2

    衡量两条曲线之间的平均对称距离，值越小表示预测越准确。

    Args:
        pred (np.ndarray): 预测曲线点阵，形状 (N, 2)，每行 [x, y]。
        gt   (np.ndarray): 真实曲线点阵，形状 (M, 2)，每行 [x, y]。

    Returns:
        float: ASSD 值（单位：像素）。若点阵为空，返回 float('inf')。
    """
    if len(pred) == 0 or len(gt) == 0:
        return float("inf")

    _check_points(pred, gt)
    d_pred2gt, d_gt2pred = _pairwise_distances(pred, gt)
    assd = (d_pred2gt.mean() + d_gt2pred.mean()) / 2.0
    return float(assd)


def calculate_HD95(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    计算 95% Hausdorff 距离（95th-percentile Hausdorff Distance, HD95）。

    HD95 = max(P95(d_pred2gt), P95(d_gt2pred))

    相比标准 Hausdorff 距离（取最大值），HD95 对离群点更鲁棒。

    Args:
        pred (np.ndarray): 预测曲线点阵，形状 (N, 2)，每行 [x, y]。
        gt   (np.ndarray): 真实曲线点阵，形状 (M, 2)，每行 [x, y]。

    Returns:
        float: HD95 值（单位：像素）。若点阵为空，返回 float('inf')。
    """
    if len(pred) == 0 or len(gt) == 0:
        return float("inf")

    _check_points(pred, gt)
    d_pred2gt, d_gt2pred = _pairwise_distances(pred, gt)
    hd95 = max(
        float(np.percentile(d_pred2gt, 95)),
        float(np.percentile(d_gt2pred, 95)),
    )
    return hd95
