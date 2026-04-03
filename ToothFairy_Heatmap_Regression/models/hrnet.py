"""
hrnet.py
--------
轻量级 HRNet（High-Resolution Network）核心网络实现（HRNet-W18 规模）。

核心设计：
    - 并行多分辨率子网（Parallel Multi-Resolution Subnets）
    - 跨分辨率特征融合（Multi-Scale Fusion）
    - 保持高分辨率表示贯穿全程，适合空间精确的密集预测任务（如热图回归）

参考：
    Wang et al., "Deep High-Resolution Representation Learning for Visual Recognition",
    TPAMI 2020.

适配修改：
    - 输入通道由 3（RGB）改为可配置的 in_channels（默认 1，单通道灰度图）
    - 输出通道由多类别改为可配置的 out_channels（默认 1，单通道热图）
    - 最终激活函数使用 Sigmoid（而非 Softmax），使输出约束在 [0, 1]
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 基本构建块
# ---------------------------------------------------------------------------

class BasicBlock(nn.Module):
    """标准残差基本块（两层 3x3 卷积）。"""

    expansion: int = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 如果输入输出通道或步幅不匹配，需要下采样捷径
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class Bottleneck(nn.Module):
    """瓶颈残差块（1x1 - 3x3 - 1x1 卷积）。"""

    expansion: int = 4

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        mid_channels = out_channels  # 3x3 卷积通道数
        expanded = out_channels * self.expansion

        self.conv1 = nn.Conv2d(in_channels, mid_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, expanded, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(expanded)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or in_channels != expanded:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, expanded, 1, stride=stride, bias=False),
                nn.BatchNorm2d(expanded),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


def make_layer(
    block_cls,
    in_channels: int,
    out_channels: int,
    num_blocks: int,
    stride: int = 1,
) -> nn.Sequential:
    """构建由若干残差块组成的层。"""
    layers = [block_cls(in_channels, out_channels, stride=stride)]
    for _ in range(1, num_blocks):
        layers.append(block_cls(out_channels * block_cls.expansion, out_channels))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# 多分辨率融合模块
# ---------------------------------------------------------------------------

class FusionModule(nn.Module):
    """
    跨分辨率特征融合：将来自不同分支的特征图融合到每一个分辨率。

    对于 N 个分辨率分支（第 0 分支分辨率最高），融合规则为：
        - 同分辨率: 直接相加（恒等映射）
        - 低分辨率 -> 高分辨率: 双线性上采样后用 1x1 卷积对齐通道
        - 高分辨率 -> 低分辨率: 3x3 卷积（stride=2）下采样，可叠加多次
    """

    def __init__(self, num_branches: int, in_channels: List[int], out_channels: List[int]):
        """
        Args:
            num_branches (int)      : 分支（分辨率）数量。
            in_channels  (List[int]): 每个输入分支的通道数。
            out_channels (List[int]): 每个输出分支的通道数。
        """
        super().__init__()
        self.num_branches = num_branches
        self.fuse_layers = nn.ModuleList()

        for i in range(num_branches):  # 目标分支
            layer_i = nn.ModuleList()
            for j in range(num_branches):  # 来源分支
                if j > i:
                    # 上采样：低分辨率 -> 高分辨率
                    layer_i.append(
                        nn.Sequential(
                            nn.Conv2d(in_channels[j], out_channels[i], 1, bias=False),
                            nn.BatchNorm2d(out_channels[i]),
                        )
                    )
                elif j == i:
                    # 同分辨率：若通道一致直接跳过；否则对齐通道
                    if in_channels[j] == out_channels[i]:
                        layer_i.append(nn.Identity())
                    else:
                        layer_i.append(
                            nn.Sequential(
                                nn.Conv2d(in_channels[j], out_channels[i], 1, bias=False),
                                nn.BatchNorm2d(out_channels[i]),
                            )
                        )
                else:
                    # 下采样：高分辨率 -> 低分辨率（可能多次 stride=2）
                    downs = []
                    for k in range(i - j):
                        in_ch = in_channels[j] if k == 0 else out_channels[i]
                        is_last = (k == i - j - 1)
                        downs.append(
                            nn.Conv2d(in_ch, out_channels[i], 3, stride=2, padding=1, bias=False)
                        )
                        downs.append(nn.BatchNorm2d(out_channels[i]))
                        if not is_last:
                            downs.append(nn.ReLU(inplace=True))
                    layer_i.append(nn.Sequential(*downs))
            self.fuse_layers.append(layer_i)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            features: 各分支特征图列表，features[i] 形状 (B, C_i, H_i, W_i)。

        Returns:
            融合后的各分支特征图列表。
        """
        out = []
        for i in range(self.num_branches):
            fused = None
            for j in range(self.num_branches):
                feat = self.fuse_layers[i][j](features[j])
                if j > i:
                    # 上采样到目标分辨率
                    feat = F.interpolate(
                        feat,
                        size=features[i].shape[2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                fused = feat if fused is None else fused + feat
            out.append(self.relu(fused))
        return out


# ---------------------------------------------------------------------------
# HRNet Stage（单阶段：含若干 BasicBlock + 融合模块）
# ---------------------------------------------------------------------------

class HRNetStage(nn.Module):
    """
    HRNet 的一个阶段（Stage）：在各并行分支上独立执行若干残差块，
    最后进行一次多分辨率特征融合。

    Args:
        num_branches (int)      : 本阶段的分支数。
        in_channels  (List[int]): 各输入分支的通道数。
        out_channels (List[int]): 各输出分支的通道数。
        num_blocks   (int)      : 每个分支的残差块数量。
        block_cls             : 使用的残差块类型（BasicBlock 或 Bottleneck）。
    """

    def __init__(
        self,
        num_branches: int,
        in_channels: List[int],
        out_channels: List[int],
        num_blocks: int = 4,
        block_cls=BasicBlock,
    ):
        super().__init__()
        self.num_branches = num_branches

        # 每个分支的残差层
        self.branch_layers = nn.ModuleList()
        for i in range(num_branches):
            self.branch_layers.append(
                make_layer(block_cls, in_channels[i], out_channels[i], num_blocks)
            )

        # 特征融合模块
        expanded_out = [c * block_cls.expansion for c in out_channels]
        self.fusion = FusionModule(num_branches, expanded_out, expanded_out)

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        # 各分支独立前向传播
        branch_out = [self.branch_layers[i](features[i]) for i in range(self.num_branches)]
        # 多分辨率融合
        return self.fusion(branch_out)


# ---------------------------------------------------------------------------
# HRNet 过渡模块（Transition）：新增分支并对齐通道
# ---------------------------------------------------------------------------

def build_transition(
    prev_channels: List[int],
    next_channels: List[int],
) -> nn.ModuleList:
    """
    构建阶段间的过渡层（Transition Layer），负责：
        - 保持已有分支（对齐通道）
        - 新增分辨率减半的分支（stride=2）

    Args:
        prev_channels (List[int]): 前一阶段各分支的输出通道数。
        next_channels (List[int]): 下一阶段各分支所需的输入通道数。

    Returns:
        nn.ModuleList: 过渡卷积列表。
    """
    transitions = nn.ModuleList()
    num_prev = len(prev_channels)
    num_next = len(next_channels)

    for i in range(num_next):
        if i < num_prev:
            # 已有分支：若通道一致，使用 Identity；否则用 1x1 卷积对齐
            if prev_channels[i] != next_channels[i]:
                transitions.append(
                    nn.Sequential(
                        nn.Conv2d(prev_channels[i], next_channels[i], 3, padding=1, bias=False),
                        nn.BatchNorm2d(next_channels[i]),
                        nn.ReLU(inplace=True),
                    )
                )
            else:
                transitions.append(nn.Identity())
        else:
            # 新增分支：对最后一个已有分支做下采样
            transitions.append(
                nn.Sequential(
                    nn.Conv2d(prev_channels[-1], next_channels[i], 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(next_channels[i]),
                    nn.ReLU(inplace=True),
                )
            )
    return transitions


# ---------------------------------------------------------------------------
# HRNet 主网络
# ---------------------------------------------------------------------------

class HRNet(nn.Module):
    """
    HRNet-W18 级别的主网络，适用于单通道灰度图输入与单通道热图输出的回归任务。

    架构概要（W18 超参配置）：
        Stage 1: Stem（stride 下采样）+ 4 个 Bottleneck 块
        Stage 2: 2 个并行分支（通道数 [18, 36]）+ 融合
        Stage 3: 3 个并行分支（通道数 [18, 36, 72]）+ 融合
        Stage 4: 4 个并行分支（通道数 [18, 36, 72, 144]）+ 融合

    最后将所有分支上采样至最高分辨率后拼接，经 1x1 卷积输出单通道热图，
    并使用 Sigmoid 将结果约束至 [0, 1]。

    Args:
        in_channels  (int): 输入图像通道数，默认 1（单通道灰度）。
        out_channels (int): 输出热图通道数，默认 1（单通道热图）。
        width        (int): 基础通道宽度，默认 18（HRNet-W18）。
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1, width: int = 18):
        super().__init__()

        # ---------- Stage 1: Stem ----------
        # 两次 stride=2 卷积将输入下采样至 1/4 分辨率
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # Stage 1 使用 Bottleneck 块，输出通道 = 64 * 4 = 256
        self.stage1_layer = make_layer(Bottleneck, 64, 64, num_blocks=4)
        stage1_out_ch = 64 * Bottleneck.expansion  # 256

        # W = width (18); 各阶段各分支通道数
        W = width
        s2_channels = [W, W * 2]           # [18, 36]
        s3_channels = [W, W * 2, W * 4]    # [18, 36, 72]
        s4_channels = [W, W * 2, W * 4, W * 8]  # [18, 36, 72, 144]

        # ---------- Transition 1 ----------
        self.transition1 = build_transition([stage1_out_ch], s2_channels)

        # ---------- Stage 2 ----------
        self.stage2 = HRNetStage(
            num_branches=2,
            in_channels=s2_channels,
            out_channels=s2_channels,
            num_blocks=4,
            block_cls=BasicBlock,
        )

        # ---------- Transition 2 ----------
        self.transition2 = build_transition(s2_channels, s3_channels)

        # ---------- Stage 3 ----------
        self.stage3 = nn.Sequential(
            *[
                HRNetStage(
                    num_branches=3,
                    in_channels=s3_channels,
                    out_channels=s3_channels,
                    num_blocks=4,
                    block_cls=BasicBlock,
                )
                for _ in range(4)  # Stage 3 重复 4 次
            ]
        )

        # ---------- Transition 3 ----------
        self.transition3 = build_transition(s3_channels, s4_channels)

        # ---------- Stage 4 ----------
        self.stage4 = nn.Sequential(
            *[
                HRNetStage(
                    num_branches=4,
                    in_channels=s4_channels,
                    out_channels=s4_channels,
                    num_blocks=4,
                    block_cls=BasicBlock,
                )
                for _ in range(3)  # Stage 4 重复 3 次
            ]
        )

        # ---------- 输出头 ----------
        # 将所有分支上采样至最高分辨率后拼接，再映射至目标通道数
        total_channels = sum(s4_channels)  # 18+36+72+144 = 270
        self.final_conv = nn.Sequential(
            nn.Conv2d(total_channels, out_channels, kernel_size=1, bias=False),
            nn.Sigmoid(),  # 约束输出至 [0, 1]，与高斯热图值域匹配
        )

    # ------------------------------------------------------------------
    # 辅助方法：执行过渡层
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_transition(
        transitions: nn.ModuleList,
        features: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        """
        将过渡层应用于特征列表，处理新增分支的情况。

        新增分支（索引 >= 原分支数）以最后一个已有分支为输入。
        """
        num_prev = len(features)
        out = []
        for i, trans in enumerate(transitions):
            src_idx = min(i, num_prev - 1)
            out.append(trans(features[src_idx]))
        return out

    # ------------------------------------------------------------------
    # Stage 3 & 4 前向（Sequential 内每个元素是 HRNetStage）
    # ------------------------------------------------------------------

    @staticmethod
    def _forward_stage_seq(stage_seq: nn.Sequential, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """顺序执行 Stage 内每个 HRNetStage 模块（非标准 Sequential 用法）。"""
        x = features
        for module in stage_seq:
            x = module(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): 输入图像，形状 (B, in_channels, H, W)。

        Returns:
            torch.Tensor: 预测热图，形状 (B, out_channels, H, W)，值域 [0, 1]。
        """
        # Stem + Stage 1
        x = self.stem(x)           # (B, 64, H/4, W/4)
        x = self.stage1_layer(x)   # (B, 256, H/4, W/4)

        # Transition 1 -> Stage 2
        feats = self._apply_transition(self.transition1, [x])
        feats = self.stage2(feats)

        # Transition 2 -> Stage 3
        feats = self._apply_transition(self.transition2, feats)
        feats = self._forward_stage_seq(self.stage3, feats)

        # Transition 3 -> Stage 4
        feats = self._apply_transition(self.transition3, feats)
        feats = self._forward_stage_seq(self.stage4, feats)

        # 将所有分支上采样至最高分辨率（feats[0] 的 H/W）并拼接
        target_size = feats[0].shape[2:]
        upsampled = [feats[0]] + [
            F.interpolate(f, size=target_size, mode="bilinear", align_corners=False)
            for f in feats[1:]
        ]
        fused = torch.cat(upsampled, dim=1)  # (B, sum_channels, H/4, W/4)

        # 上采样至原始输入分辨率
        # 注意：stem 做了 2 次 stride=2，故特征图是输入的 1/4；
        # 最终上采样回原始分辨率
        out = F.interpolate(fused, scale_factor=4, mode="bilinear", align_corners=False)

        # 输出卷积 + Sigmoid
        out = self.final_conv(out)  # (B, out_channels, H, W)
        return out
