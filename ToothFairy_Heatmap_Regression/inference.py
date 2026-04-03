"""
inference.py
------------
测试与推理脚本：加载训练好的权重，对单张或批量图像进行预测，输出热图和曲线坐标。

用法示例:
    # 单张图像推理
    python inference.py --checkpoint checkpoints/best_model.pth \\
                        --image_path /data/test/case_001.png \\
                        --output_dir /results

    # 批量推理（目录）
    python inference.py --checkpoint checkpoints/best_model.pth \\
                        --image_dir /data/test_images \\
                        --output_dir /results \\
                        --save_heatmap --save_curve
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from core.post_process import extract_curve_from_heatmap
from models.build_model import build_hrnet
from utils.visualize import overlay_heatmap_on_image, draw_curve_on_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ToothFairy Heatmap Regression 推理脚本")

    # 模型
    parser.add_argument("--checkpoint", type=str, required=True, help="模型权重路径 (.pth)")
    parser.add_argument("--in_channels", type=int, default=1, help="输入通道数")
    parser.add_argument("--out_channels", type=int, default=1, help="输出通道数")
    parser.add_argument("--width", type=int, default=18, help="HRNet 基础通道宽度")
    parser.add_argument("--image_size", type=int, nargs=2, default=[512, 512], help="推理图像尺寸 H W")

    # 输入
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image_path", type=str, help="单张图像路径")
    group.add_argument("--image_dir", type=str, help="批量推理：图像目录")

    # 输出
    parser.add_argument("--output_dir", type=str, default="./results", help="结果保存目录")
    parser.add_argument("--save_heatmap", action="store_true", help="保存预测热图 (.npy)")
    parser.add_argument("--save_curve", action="store_true", help="保存提取曲线坐标 (.npy)")
    parser.add_argument("--save_visualization", action="store_true", default=True,
                        help="保存可视化图像（热图+曲线叠加）")

    # 推理参数
    parser.add_argument("--threshold", type=float, default=0.3, help="曲线提取概率阈值")
    parser.add_argument("--normalize", type=str, default="minmax",
                        choices=["minmax", "zscore"], help="图像归一化方式")
    parser.add_argument("--device", type=str, default="cuda", help="推理设备 (cuda/cpu)")

    return parser.parse_args()


def load_model(
    checkpoint_path: str,
    in_channels: int,
    out_channels: int,
    width: int,
    device: torch.device,
) -> torch.nn.Module:
    """加载训练好的模型权重。"""
    model = build_hrnet(in_channels=in_channels, out_channels=out_channels, width=width)
    ckpt = torch.load(checkpoint_path, map_location=device)

    # 兼容不同的 checkpoint 格式
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    print(f"模型已加载：{checkpoint_path}")
    return model


def preprocess_image(
    image_path: str,
    image_size: tuple,
    normalize: str = "minmax",
) -> tuple:
    """
    读取并预处理单张图像。

    Returns:
        tuple: (tensor, original_image)
            tensor         : 预处理后的 Tensor，形状 (1, 1, H, W)。
            original_image : 原始灰度 numpy 图像，(H_orig, W_orig)，uint8。
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"无法读取图像：{image_path}")

    original = img.copy()
    img_resized = cv2.resize(img, (image_size[1], image_size[0]), interpolation=cv2.INTER_LINEAR)
    img_f = img_resized.astype(np.float32)

    if normalize == "zscore":
        mean, std = img_f.mean(), img_f.std()
        std = max(std, 1e-6)
        img_f = (img_f - mean) / std
    else:
        img_f = img_f / 255.0

    tensor = torch.from_numpy(img_f).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    return tensor, original


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """
    对单张图像进行推理。

    Returns:
        np.ndarray: 预测热图，形状 (H, W)，float32，值域 [0, 1]。
    """
    image_tensor = image_tensor.to(device)
    pred = model(image_tensor)          # (1, 1, H, W)
    heatmap = pred[0, 0].cpu().numpy()  # (H, W)
    return heatmap.astype(np.float32)


def run_single(
    model: torch.nn.Module,
    image_path: str,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: str,
) -> dict:
    """
    对单张图像执行推理并保存结果。

    Returns:
        dict: {'heatmap': np.ndarray, 'curve': np.ndarray}
    """
    stem = Path(image_path).stem
    image_size = tuple(args.image_size)

    # 预处理
    tensor, original = preprocess_image(image_path, image_size, normalize=args.normalize)

    # 推理
    heatmap = predict(model, tensor, device)

    # 提取曲线
    curve = extract_curve_from_heatmap(heatmap, threshold=args.threshold)

    # 保存热图 .npy
    if args.save_heatmap:
        np.save(os.path.join(output_dir, f"{stem}_heatmap.npy"), heatmap)

    # 保存曲线坐标 .npy
    if args.save_curve:
        np.save(os.path.join(output_dir, f"{stem}_curve.npy"), curve)

    # 保存可视化图
    if args.save_visualization:
        overlay = overlay_heatmap_on_image(original, cv2.resize(heatmap, (original.shape[1], original.shape[0])))
        if len(curve) > 0:
            # 将坐标从推理尺寸映射回原始尺寸
            scale_x = original.shape[1] / image_size[1]
            scale_y = original.shape[0] / image_size[0]
            curve_orig = curve.astype(np.float32)
            curve_orig[:, 0] *= scale_x
            curve_orig[:, 1] *= scale_y
            vis = draw_curve_on_image(overlay, curve_orig.astype(np.int32))
        else:
            vis = overlay
        cv2.imwrite(os.path.join(output_dir, f"{stem}_vis.png"), vis)

    return {"heatmap": heatmap, "curve": curve}


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")

    # 加载模型
    model = load_model(
        checkpoint_path=args.checkpoint,
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        width=args.width,
        device=device,
    )

    # 单张推理
    if args.image_path:
        result = run_single(model, args.image_path, args, device, args.output_dir)
        print(f"推理完成：{args.image_path}")
        print(f"  热图形状：{result['heatmap'].shape}")
        print(f"  提取曲线点数：{len(result['curve'])}")
        return

    # 批量推理
    image_files = sorted([
        os.path.join(args.image_dir, f)
        for f in os.listdir(args.image_dir)
        if f.lower().endswith(".png")
    ])

    if not image_files:
        print(f"未在 {args.image_dir} 中找到 .png 文件。")
        return

    print(f"共找到 {len(image_files)} 张图像，开始批量推理...\n")
    total_points = []

    for image_path in tqdm(image_files, desc="推理进度", unit="img"):
        try:
            result = run_single(model, image_path, args, device, args.output_dir)
            total_points.append(len(result["curve"]))
        except Exception as exc:
            print(f"警告：推理失败 {image_path}：{exc}")

    print(f"\n批量推理完成！")
    print(f"  成功处理：{len(total_points)} 张")
    if total_points:
        print(f"  平均曲线点数：{sum(total_points) / len(total_points):.1f}")
    print(f"  结果保存至：{args.output_dir}")


if __name__ == "__main__":
    main()
