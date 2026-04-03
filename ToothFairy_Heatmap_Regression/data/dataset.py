"""
dataset.py
----------
PyTorch Dataset 类：加载 2D MIP 单通道灰度图和对应的高斯热图 (.npy)。

目录结构约定:
    image_dir/
        case_001.png
        case_002.png
        ...
    heatmap_dir/
        case_001.npy
        case_002.npy
        ...

文件名（不含扩展名）必须一一对应。
"""

import os
from typing import List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .transforms import build_train_transforms, build_val_transforms


class HeatmapDataset(Dataset):
    """
    高斯热图回归任务的 PyTorch Dataset。

    每个样本包含：
        - image   : 单通道灰度 MIP 投影图，归一化至 [0, 1]，形状 (1, H, W)。
        - heatmap : 对应的单通道高斯热图（float32），形状 (1, H, W)，值域 [0, 1]。

    Args:
        image_dir   (str)           : 原始 .png 灰度图所在目录。
        heatmap_dir (str)           : 对应 .npy 高斯热图所在目录。
        image_size  (tuple)         : 图像统一缩放目标尺寸 (H, W)，默认 (512, 512)。
        transform   (optional)      : Albumentations Compose 管线；若为 None，则自动选择。
        is_train    (bool)          : True 表示训练集（使用数据增强），False 表示验证/测试集。
        normalize   (str)           : 归一化方式，'minmax' 或 'zscore'。
    """

    def __init__(
        self,
        image_dir: str,
        heatmap_dir: str,
        image_size: tuple = (512, 512),
        transform=None,
        is_train: bool = True,
        normalize: str = "minmax",
    ):
        super().__init__()
        self.image_dir = image_dir
        self.heatmap_dir = heatmap_dir
        self.image_size = image_size
        self.normalize = normalize

        # 自动构建增强管线（若用户未提供）
        if transform is not None:
            self.transform = transform
        elif is_train:
            self.transform = build_train_transforms(image_size=image_size)
        else:
            self.transform = build_val_transforms(image_size=image_size)

        # 收集并对齐图像与热图文件列表
        self.samples: List[dict] = self._collect_samples()

    def _collect_samples(self) -> List[dict]:
        """
        扫描图像目录，逐一检查对应热图是否存在，返回有效样本列表。
        """
        samples = []
        png_files = sorted(
            [f for f in os.listdir(self.image_dir) if f.lower().endswith(".png")]
        )

        for png_name in png_files:
            stem = os.path.splitext(png_name)[0]
            image_path = os.path.join(self.image_dir, png_name)
            heatmap_path = os.path.join(self.heatmap_dir, f"{stem}.npy")

            if not os.path.isfile(heatmap_path):
                print(f"警告：找不到对应热图 {heatmap_path}，跳过该样本。")
                continue

            samples.append({"image_path": image_path, "heatmap_path": heatmap_path})

        if not samples:
            raise RuntimeError(
                f"未找到任何有效样本对。\n"
                f"图像目录：{self.image_dir}\n"
                f"热图目录：{self.heatmap_dir}"
            )

        return samples

    def _normalize_image(self, img: np.ndarray) -> np.ndarray:
        """
        对灰度图像进行归一化。

        Args:
            img (np.ndarray): float32 灰度图，值域 [0, 255]。

        Returns:
            np.ndarray: 归一化后的 float32 图像。
        """
        if self.normalize == "zscore":
            mean = img.mean()
            std = img.std()
            if std < 1e-6:
                std = 1e-6
            return ((img - mean) / std).astype(np.float32)
        else:
            # minmax 归一化至 [0, 1]
            return (img / 255.0).astype(np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        """
        加载并返回一个样本字典。

        Returns:
            dict: {
                'image'   : torch.Tensor, shape (1, H, W), float32,
                'heatmap' : torch.Tensor, shape (1, H, W), float32,
            }
        """
        sample = self.samples[idx]

        # ---------- 读取图像 ----------
        img = cv2.imread(sample["image_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"无法读取图像：{sample['image_path']}")
        img = img.astype(np.float32)

        # ---------- 读取热图 ----------
        heatmap = np.load(sample["heatmap_path"]).astype(np.float32)
        # 确保热图值域在 [0, 1]
        heatmap = np.clip(heatmap, 0.0, 1.0)

        # ---------- 图像归一化 ----------
        img = self._normalize_image(img)

        # ---------- Albumentations 数据增强 ----------
        # Albumentations 期望 image 为 HxW 或 HxWxC 的 numpy 数组
        # 热图注册为 additional_targets={'heatmap': 'mask'}，会同步做空间变换
        augmented = self.transform(image=img, heatmap=heatmap)
        img_aug = augmented["image"]        # shape (H, W), float32
        hm_aug = augmented["heatmap"]       # shape (H, W), float32

        # ---------- 转换为 Tensor ----------
        # 添加 channel 维度: (H, W) -> (1, H, W)
        img_tensor = torch.from_numpy(img_aug).unsqueeze(0)        # (1, H, W)
        heatmap_tensor = torch.from_numpy(hm_aug).unsqueeze(0)     # (1, H, W)

        return {"image": img_tensor, "heatmap": heatmap_tensor}


def build_dataloader(
    image_dir: str,
    heatmap_dir: str,
    image_size: tuple = (512, 512),
    batch_size: int = 4,
    is_train: bool = True,
    num_workers: int = 4,
    normalize: str = "minmax",
) -> DataLoader:
    """
    便捷工厂函数：创建 HeatmapDataset 并封装为 DataLoader。

    Args:
        image_dir   (str)  : 图像目录。
        heatmap_dir (str)  : 热图目录。
        image_size  (tuple): 目标尺寸 (H, W)。
        batch_size  (int)  : 每批样本数。
        is_train    (bool) : 是否为训练集（影响数据增强和 shuffle）。
        num_workers (int)  : DataLoader 工作进程数。
        normalize   (str)  : 归一化方式，'minmax' 或 'zscore'。

    Returns:
        DataLoader: 配置好的 PyTorch DataLoader。
    """
    dataset = HeatmapDataset(
        image_dir=image_dir,
        heatmap_dir=heatmap_dir,
        image_size=image_size,
        is_train=is_train,
        normalize=normalize,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=is_train,  # 训练时丢弃不完整的最后一批，避免 BatchNorm 问题
    )
    return loader
