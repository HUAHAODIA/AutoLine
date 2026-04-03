"""
post_process.py
---------------
后处理模块：从预测的单通道连续热图中提取曲线点坐标。

任务背景：
    下颌基准线（Mandibular Baseline）是一条贯穿图像的 U 型曲线。
    模型输出的热图中，曲线经过的区域具有较高的概率值。
    通过逐列 Argmax 提取每列的最大概率位置，即可还原出曲线的绝对坐标点阵。
"""

from typing import Optional

import numpy as np


def extract_curve_from_heatmap(
    pred_heatmap: np.ndarray,
    threshold: float = 0.3,
) -> np.ndarray:
    """
    从预测热图中逐列提取曲线关键点坐标。

    算法：
        遍历热图的每一列（沿 X 轴），使用 np.argmax 找出该列概率最大的 Y 坐标。
        若该列的最大概率值低于 threshold，视为无效列（曲线未经过此处），跳过。

    Args:
        pred_heatmap (np.ndarray): 单通道预测热图，形状 (H, W)，值域 [0, 1]，float32。
                                   若输入形状为 (1, H, W) 或 (B, 1, H, W)，会自动压缩至 (H, W)。
        threshold    (float)     : 概率阈值，低于此值的列将被忽略，默认 0.3。

    Returns:
        np.ndarray: N × 2 的绝对坐标点阵，每行为 [x, y]（列索引, 行索引）。
                    若无有效点，返回形状为 (0, 2) 的空数组。
    """
    # 自动处理多余的 batch/channel 维度
    heatmap = np.squeeze(pred_heatmap)
    if heatmap.ndim != 2:
        raise ValueError(
            f"热图应为 2D 数组（H, W），但得到形状 {pred_heatmap.shape}。"
        )

    H, W = heatmap.shape
    points = []

    for col in range(W):
        col_values = heatmap[:, col]         # 该列所有行的概率值
        max_val = float(col_values.max())

        if max_val < threshold:
            # 概率不足，跳过该列
            continue

        row = int(np.argmax(col_values))     # 概率最大的行索引（Y 坐标）
        points.append([col, row])            # [x, y]

    if not points:
        return np.zeros((0, 2), dtype=np.int32)

    return np.array(points, dtype=np.int32)
