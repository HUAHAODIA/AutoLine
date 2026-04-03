"""
transforms.py
-------------
数据增强逻辑：封装基于 Albumentations 的空间变换和像素级增强。

所有空间变换（平移、旋转、缩放）会同步作用于图像和热图标签，
确保两者保持空间对齐。
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_train_transforms(
    image_size: tuple = (512, 512),
    rotate_limit: int = 15,
    scale_limit: float = 0.1,
    shift_limit: float = 0.05,
    noise_var_limit: tuple = (5.0, 20.0),
) -> A.Compose:
    """
    构建训练阶段的数据增强 Pipeline。

    空间变换（Affine）会同时精确地作用于图像和热图标签，保证两者对齐。
    热图插值使用双线性（INTER_LINEAR）以保持高斯分布的平滑性。

    Args:
        image_size     (tuple): 目标图像尺寸 (H, W)。
        rotate_limit   (int)  : 随机旋转角度范围 [-limit, +limit]，单位度。
        scale_limit    (float): 随机缩放比例范围 [-limit, +limit]。
        shift_limit    (float): 随机平移比例范围 [-limit, +limit]（相对于图像尺寸）。
        noise_var_limit(tuple): 高斯噪声方差范围（仅作用于图像，不影响热图）。

    Returns:
        A.Compose: Albumentations 增强管线，支持 additional_targets={'heatmap': 'mask'}。
    """
    import cv2

    transforms = A.Compose(
        [
            # 统一缩放到目标尺寸
            A.Resize(height=image_size[0], width=image_size[1]),
            # 随机仿射变换：平移 + 旋转 + 缩放，同步作用于图像与热图
            A.ShiftScaleRotate(
                shift_limit=shift_limit,
                scale_limit=scale_limit,
                rotate_limit=rotate_limit,
                interpolation=cv2.INTER_LINEAR,    # 图像插值
                border_mode=cv2.BORDER_CONSTANT,   # 边界填充 0
                value=0,
                mask_value=0,
                p=0.8,
            ),
            # 随机水平翻转（若任务允许左右对称，可启用；下颌曲线任务通常允许）
            A.HorizontalFlip(p=0.5),
            # 仅作用于图像的像素级增强（热图不受影响）
            A.GaussNoise(var_limit=noise_var_limit, p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
        ],
        # 将热图注册为 'mask' 类型，Albumentations 会自动同步空间变换
        additional_targets={"heatmap": "mask"},
    )
    return transforms


def build_val_transforms(image_size: tuple = (512, 512)) -> A.Compose:
    """
    构建验证/测试阶段的数据预处理 Pipeline（无数据增强，仅 Resize）。

    Args:
        image_size (tuple): 目标图像尺寸 (H, W)。

    Returns:
        A.Compose: Albumentations 预处理管线。
    """
    transforms = A.Compose(
        [
            A.Resize(height=image_size[0], width=image_size[1]),
        ],
        additional_targets={"heatmap": "mask"},
    )
    return transforms
