"""
loss.py
-------
损失函数定义：用于单通道高斯热图回归任务。

提供:
    - HeatmapMSELoss  : 标准均方误差损失（MSE）
    - AWingLoss       : Adaptive Wing Loss，对小值更敏感，适合稀疏热图
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HeatmapMSELoss(nn.Module):
    """
    均方误差热图损失（Mean Squared Error）。

    计算预测热图与真实热图之间的逐像素 MSE，可选择性地加权前景区域，
    以缓解背景（值为 0 的区域）主导梯度的问题。

    Args:
        use_target_weight (bool): 是否对前景像素施加额外权重（默认 False）。
        fg_weight         (float): 前景权重倍数，仅在 use_target_weight=True 时生效（默认 10.0）。
    """

    def __init__(self, use_target_weight: bool = False, fg_weight: float = 10.0):
        super().__init__()
        self.use_target_weight = use_target_weight
        self.fg_weight = fg_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred   (torch.Tensor): 模型预测热图，形状 (B, 1, H, W)，值域 [0, 1]。
            target (torch.Tensor): 真实高斯热图，形状 (B, 1, H, W)，值域 [0, 1]。

        Returns:
            torch.Tensor: 标量损失值。
        """
        if self.use_target_weight:
            # 对前景（target > 0）赋予更高权重，缓解热图稀疏性导致的梯度不平衡
            weight = torch.ones_like(target)
            weight[target > 0.0] = self.fg_weight
            loss = (weight * (pred - target) ** 2).mean()
        else:
            loss = F.mse_loss(pred, target)
        return loss


class AWingLoss(nn.Module):
    """
    Adaptive Wing Loss（自适应翼形损失）。

    在热图中，对较大误差（远离曲线的背景区域）和较小误差（曲线附近）
    采用不同的惩罚曲线，对小误差具有更高的敏感度，适合稀疏热图回归。

    参考:
        Wang et al., "Adaptive Wing Loss for Robust Face Alignment via Heatmap Regression",
        ICCV 2019.

    Args:
        omega  (float): 分段阈值，默认 14.0。
        theta  (float): 小误差区域阈值，默认 0.5。
        epsilon(float): 对数项平滑因子，默认 1.0。
        alpha  (float): 控制背景像素权重的超参数，默认 2.1。
    """

    def __init__(
        self,
        omega: float = 14.0,
        theta: float = 0.5,
        epsilon: float = 1.0,
        alpha: float = 2.1,
    ):
        super().__init__()
        self.omega = omega
        self.theta = theta
        self.epsilon = epsilon
        self.alpha = alpha

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred   (torch.Tensor): 预测热图，形状 (B, 1, H, W)，值域 [0, 1]。
            target (torch.Tensor): 真实热图，形状 (B, 1, H, W)，值域 [0, 1]。

        Returns:
            torch.Tensor: 标量损失值。
        """
        delta = (pred - target).abs()

        # 计算自适应权重 A（与目标值相关，热图高处权重更大）
        A = self.omega * (
            1 / (1 + (self.theta / self.epsilon) ** (self.alpha - target))
        ) * (self.alpha - target) * (
            (self.theta / self.epsilon) ** (self.alpha - target - 1)
        ) * (1 / self.epsilon)

        # 分段损失
        C = self.theta - self.omega * torch.log(
            1 + (self.theta / self.epsilon) ** (self.alpha - target)
        )

        large_err = A * delta - C
        small_err = self.omega * torch.log(
            1 + (delta / self.epsilon) ** (self.alpha - target)
        )

        loss = torch.where(delta >= self.theta, large_err, small_err)
        return loss.mean()
