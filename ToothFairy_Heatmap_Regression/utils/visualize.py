"""
visualize.py
------------
可视化工具模块：将原始图像与热图/提取的曲线叠加显示，便于调试与结果分析。
"""

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# 非交互式后端，适合服务器环境
matplotlib.use("Agg")


def overlay_heatmap_on_image(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    将热图叠加在灰度图上，生成伪彩色可视化图。

    Args:
        image    (np.ndarray): 灰度图，形状 (H, W)，uint8 或 float32 [0,1] 均可。
        heatmap  (np.ndarray): 热图，形状 (H, W)，float32，值域 [0, 1]。
        alpha    (float)     : 热图叠加透明度，0=不显示热图，1=完全覆盖原图。
        colormap (int)       : OpenCV 颜色映射，默认 COLORMAP_JET。

    Returns:
        np.ndarray: 叠加后的 BGR 图像，形状 (H, W, 3)，uint8。
    """
    # 统一转换为 uint8 灰度图
    if image.dtype != np.uint8:
        img_u8 = np.clip(image * 255, 0, 255).astype(np.uint8)
    else:
        img_u8 = image.copy()

    # 灰度 -> BGR（3 通道）
    if img_u8.ndim == 2:
        img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    else:
        img_bgr = img_u8.copy()

    # 热图 -> 伪彩色
    hm_u8 = np.clip(heatmap * 255, 0, 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(hm_u8, colormap)  # (H, W, 3) BGR

    # 叠加
    overlay = cv2.addWeighted(img_bgr, 1.0 - alpha, hm_color, alpha, 0)
    return overlay


def draw_curve_on_image(
    image: np.ndarray,
    points: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """
    在图像上绘制曲线关键点（连线）。

    Args:
        image     (np.ndarray)         : 背景图像，形状 (H, W) 或 (H, W, 3)，uint8。
        points    (np.ndarray)         : N×2 点阵，每行 [x, y]，形状 (N, 2)。
        color     (Tuple[int,int,int]) : BGR 颜色，默认绿色 (0, 255, 0)。
        thickness (int)                : 线宽，默认 2。

    Returns:
        np.ndarray: 绘制曲线后的 BGR 图像，shape (H, W, 3)，uint8。
    """
    if image.dtype != np.uint8:
        img_u8 = np.clip(image * 255, 0, 255).astype(np.uint8)
    else:
        img_u8 = image.copy()

    if img_u8.ndim == 2:
        canvas = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    else:
        canvas = img_u8.copy()

    if len(points) < 2:
        return canvas

    # 按 x 排序，连接相邻点
    pts_sorted = points[np.argsort(points[:, 0])]
    for i in range(len(pts_sorted) - 1):
        pt1 = tuple(pts_sorted[i].astype(int))
        pt2 = tuple(pts_sorted[i + 1].astype(int))
        cv2.line(canvas, pt1, pt2, color, thickness)

    return canvas


def save_comparison(
    image: np.ndarray,
    gt_heatmap: np.ndarray,
    pred_heatmap: np.ndarray,
    pred_points: Optional[np.ndarray],
    save_path: str,
    title: str = "",
) -> None:
    """
    生成并保存四格对比图：
        [原始图像] [真实热图叠加] [预测热图叠加] [预测曲线叠加]

    Args:
        image        (np.ndarray)         : 原始灰度图，(H, W) 或 (H, W, 1)，float32 或 uint8。
        gt_heatmap   (np.ndarray)         : 真实热图，(H, W) 或 (1, H, W)，float32 [0, 1]。
        pred_heatmap (np.ndarray)         : 预测热图，(H, W) 或 (1, H, W)，float32 [0, 1]。
        pred_points  (Optional[np.ndarray]): 预测曲线点阵，(N, 2) 或 None。
        save_path    (str)                : 保存路径（含文件名，推荐 .png 格式）。
        title        (str)                : 图表标题，默认空字符串。
    """
    # 统一压缩维度
    img = np.squeeze(image)
    gt_hm = np.squeeze(gt_heatmap)
    pred_hm = np.squeeze(pred_heatmap)

    overlay_gt = overlay_heatmap_on_image(img, gt_hm)
    overlay_pred = overlay_heatmap_on_image(img, pred_hm)

    if img.dtype != np.uint8:
        img_show = np.clip(img * 255, 0, 255).astype(np.uint8)
    else:
        img_show = img

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    if title:
        fig.suptitle(title, fontsize=14)

    axes[0].imshow(img_show, cmap="gray")
    axes[0].set_title("原始图像")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(overlay_gt, cv2.COLOR_BGR2RGB))
    axes[1].set_title("真实热图")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(overlay_pred, cv2.COLOR_BGR2RGB))
    axes[2].set_title("预测热图")
    axes[2].axis("off")

    # 预测曲线图
    if pred_points is not None and len(pred_points) > 0:
        curve_img = draw_curve_on_image(img_show, pred_points)
        axes[3].imshow(cv2.cvtColor(curve_img, cv2.COLOR_BGR2RGB))
    else:
        axes[3].imshow(img_show, cmap="gray")
    axes[3].set_title("预测曲线")
    axes[3].axis("off")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    val_assds: Optional[List[float]] = None,
    val_hd95s: Optional[List[float]] = None,
    save_path: str = "training_curves.png",
) -> None:
    """
    绘制并保存训练损失曲线及验证指标曲线。

    Args:
        train_losses (List[float])          : 每个 epoch 的训练损失列表。
        val_losses   (List[float])          : 每个 epoch 的验证损失列表。
        val_assds    (Optional[List[float]]): 验证集 ASSD 列表（可选）。
        val_hd95s    (Optional[List[float]]): 验证集 HD95 列表（可选）。
        save_path    (str)                  : 图表保存路径。
    """
    num_plots = 1 + (val_assds is not None) + (val_hd95s is not None)
    fig, axes = plt.subplots(1, num_plots, figsize=(6 * num_plots, 4))
    if num_plots == 1:
        axes = [axes]

    epochs = range(1, len(train_losses) + 1)

    # 损失曲线
    axes[0].plot(epochs, train_losses, label="Train Loss", color="tab:blue")
    axes[0].plot(epochs, val_losses, label="Val Loss", color="tab:orange")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("训练/验证损失")
    axes[0].legend()
    axes[0].grid(True)

    # ASSD
    ax_idx = 1
    if val_assds is not None:
        axes[ax_idx].plot(epochs, val_assds, color="tab:green")
        axes[ax_idx].set_xlabel("Epoch")
        axes[ax_idx].set_ylabel("ASSD (pixels)")
        axes[ax_idx].set_title("验证集 ASSD")
        axes[ax_idx].grid(True)
        ax_idx += 1

    # HD95
    if val_hd95s is not None:
        axes[ax_idx].plot(epochs, val_hd95s, color="tab:red")
        axes[ax_idx].set_xlabel("Epoch")
        axes[ax_idx].set_ylabel("HD95 (pixels)")
        axes[ax_idx].set_title("验证集 HD95")
        axes[ax_idx].grid(True)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
