"""
make_heatmaps.py
----------------
独立脚本：将 0/1 二值掩码 PNG 图像转换为高斯连续概率热图，并保存为 .npy 格式。

算法步骤:
    1. 读取输入目录下所有 .png 二值掩码 (前景 > 0，背景 = 0)。
    2. 若线条较粗，先使用 cv2.ximgproc.thinning 提取骨架（单像素中心线）。
    3. 使用 scipy.ndimage.distance_transform_edt 计算每个像素到最近前景骨架的欧氏距离。
    4. 应用高斯核衰减: H(x,y) = exp(-d^2 / (2 * sigma^2))。
    5. 将结果保存为 float32 类型的 .npy 文件（值域 [0, 1]）。

用法示例:
    python make_heatmaps.py --input_dir /data/masks --output_dir /data/heatmaps --sigma 3.0 --thin
"""

import argparse
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm


def mask_to_heatmap(mask: np.ndarray, sigma: float = 3.0, thin: bool = True) -> np.ndarray:
    """
    将单张二值掩码转换为高斯热图。

    Args:
        mask  (np.ndarray): 二值掩码，形状 (H, W)，uint8 类型，前景像素 > 0。
        sigma (float)     : 高斯核标准差，控制热图的宽窄，默认 3.0。
        thin  (bool)      : 若为 True，先对掩码执行骨架化（单像素中心线）提取。

    Returns:
        np.ndarray: float32 类型热图，值域 [0.0, 1.0]，形状 (H, W)。

    Raises:
        ValueError: 如果掩码为空（无前景像素）。
    """
    # 确保掩码为 uint8
    binary = (mask > 0).astype(np.uint8) * 255

    # 如果掩码为空，抛出异常由调用方处理
    if binary.max() == 0:
        raise ValueError("掩码为空（无前景像素），跳过该文件。")

    if thin:
        # 使用 ximgproc 骨架化，将较粗的线条细化为单像素中心线
        # cv2.ximgproc.thinning 需要 opencv-contrib-python
        try:
            skeleton = cv2.ximgproc.thinning(binary, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
        except AttributeError:
            # 若未安装 opencv-contrib，回退至原始掩码
            print("警告：cv2.ximgproc 不可用，已跳过骨架化步骤。请安装 opencv-contrib-python。")
            skeleton = binary
    else:
        skeleton = binary

    # 构建"背景"布尔数组：骨架像素为 False（前景），其余为 True（背景）
    # distance_transform_edt 计算的是每个"背景"像素到最近"前景"像素的距离
    # 我们需要每个像素到最近骨架点的距离，因此将骨架作为前景
    foreground = skeleton > 0  # True 表示骨架像素
    background = ~foreground   # True 表示背景像素

    # 计算欧氏距离变换：对 background 中的每个 True 像素，求到最近 False（骨架）的距离
    dist = distance_transform_edt(background)  # shape (H, W), float64

    # 应用高斯衰减公式: H = exp(-d^2 / (2 * sigma^2))
    heatmap = np.exp(-(dist ** 2) / (2.0 * sigma ** 2))

    # 返回 float32，值域已在 (0, 1] 之间（骨架处为 1.0）
    return heatmap.astype(np.float32)


def process_directory(
    input_dir: str,
    output_dir: str,
    sigma: float = 3.0,
    thin: bool = True,
) -> None:
    """
    批量处理输入目录下所有 .png 文件，将其转换为高斯热图并保存至输出目录。

    Args:
        input_dir  (str)  : 输入目录路径，包含 .png 二值掩码文件。
        output_dir (str)  : 输出目录路径，用于保存 .npy 热图文件。
        sigma      (float): 高斯核标准差，默认 3.0。
        thin       (bool) : 是否在转换前先骨架化掩码，默认 True。
    """
    os.makedirs(output_dir, exist_ok=True)

    # 收集所有 PNG 文件
    png_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(".png")])
    if not png_files:
        print(f"未在 {input_dir} 中找到任何 .png 文件。")
        return

    skipped = 0
    processed = 0

    for filename in tqdm(png_files, desc="生成高斯热图", unit="file"):
        input_path = os.path.join(input_dir, filename)

        # 以灰度模式读取掩码
        mask = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"警告：无法读取文件 {input_path}，已跳过。")
            skipped += 1
            continue

        try:
            heatmap = mask_to_heatmap(mask, sigma=sigma, thin=thin)
        except ValueError as e:
            # 掩码为空，跳过
            print(f"警告：{filename} — {e}")
            skipped += 1
            continue

        # 构建输出路径，保持文件名一致（替换扩展名为 .npy）
        stem = os.path.splitext(filename)[0]
        output_path = os.path.join(output_dir, f"{stem}.npy")
        np.save(output_path, heatmap)
        processed += 1

    print(f"\n完成！已处理 {processed} 个文件，跳过 {skipped} 个文件。")
    print(f"热图已保存至：{output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将二值掩码 PNG 转换为高斯热图 .npy 文件"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="包含 .png 二值掩码的输入目录",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="保存 .npy 热图的输出目录",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=3.0,
        help="高斯核标准差，控制热图宽度（默认：3.0）",
    )
    parser.add_argument(
        "--thin",
        action="store_true",
        default=True,
        help="是否先骨架化掩码（默认：True）",
    )
    parser.add_argument(
        "--no_thin",
        dest="thin",
        action="store_false",
        help="禁用骨架化步骤",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"错误：输入目录不存在：{args.input_dir}")
        sys.exit(1)

    process_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        sigma=args.sigma,
        thin=args.thin,
    )
