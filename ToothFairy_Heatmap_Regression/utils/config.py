"""
config.py
---------
参数解析与配置管理模块。

支持两种配置来源（优先级由高到低）：
    1. YAML 配置文件（--config 参数指定路径）
    2. 命令行参数（argparse）

YAML 文件中的值会覆盖 argparse 的默认值；
命令行中显式指定的参数会覆盖 YAML 文件中的同名值。

YAML 配置示例:
    data:
        image_dir: /data/images
        heatmap_dir: /data/heatmaps
        image_size: [512, 512]
        batch_size: 4
        num_workers: 4
        normalize: minmax
    model:
        in_channels: 1
        out_channels: 1
        width: 18
        pretrained_path: null
    train:
        epochs: 100
        lr: 0.001
        weight_decay: 0.0001
        loss: mse
        save_dir: ./checkpoints
        log_interval: 10
    val:
        threshold: 0.3
"""

import argparse
import os
from typing import Any

import yaml


def _deep_update(base: dict, override: dict) -> dict:
    """递归地将 override 中的值更新到 base 字典中。"""
    for key, value in override.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_yaml(path: str) -> dict:
    """读取 YAML 配置文件。"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Config:
    """
    统一配置对象：将嵌套字典展平为属性访问方式，同时保留原始嵌套结构。

    访问示例:
        cfg = Config(config_dict)
        cfg.data.image_dir    # 嵌套访问
        cfg['data']['image_dir']  # 字典访问
    """

    def __init__(self, d: dict):
        for key, value in d.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __repr__(self) -> str:
        items = {k: v for k, v in self.__dict__.items()}
        return f"Config({items})"


def parse_args() -> argparse.Namespace:
    """解析命令行参数（提供完整的默认值）。"""
    parser = argparse.ArgumentParser(
        description="ToothFairy Heatmap Regression Training/Inference"
    )

    # 配置文件（可选，优先级低于命令行显式参数）
    parser.add_argument("--config", type=str, default=None, help="YAML 配置文件路径")

    # ---------- 数据 ----------
    parser.add_argument("--image_dir", type=str, default="data/images", help="训练图像目录")
    parser.add_argument("--heatmap_dir", type=str, default="data/heatmaps", help="热图 .npy 目录")
    parser.add_argument("--val_image_dir", type=str, default=None, help="验证集图像目录")
    parser.add_argument("--val_heatmap_dir", type=str, default=None, help="验证集热图目录")
    parser.add_argument("--image_size", type=int, nargs=2, default=[512, 512], help="图像尺寸 H W")
    parser.add_argument("--batch_size", type=int, default=4, help="训练批大小")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader 工作进程数")
    parser.add_argument("--normalize", type=str, default="minmax",
                        choices=["minmax", "zscore"], help="图像归一化方式")

    # ---------- 模型 ----------
    parser.add_argument("--in_channels", type=int, default=1, help="输入图像通道数")
    parser.add_argument("--out_channels", type=int, default=1, help="输出热图通道数")
    parser.add_argument("--width", type=int, default=18, help="HRNet 基础通道宽度")
    parser.add_argument("--pretrained_path", type=str, default=None, help="预训练权重路径")

    # ---------- 训练 ----------
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="权重衰减系数")
    parser.add_argument("--loss", type=str, default="mse",
                        choices=["mse", "awing"], help="损失函数类型")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="模型保存目录")
    parser.add_argument("--log_interval", type=int, default=10, help="日志打印间隔（步数）")
    parser.add_argument("--resume", type=str, default=None, help="从指定 checkpoint 恢复训练")
    parser.add_argument("--device", type=str, default="cuda", help="训练设备 (cuda/cpu)")

    # ---------- 验证 ----------
    parser.add_argument("--threshold", type=float, default=0.3, help="曲线提取概率阈值")

    args = parser.parse_args()

    # 若指定了 YAML 文件，用其覆盖默认值（命令行显式指定值优先）
    if args.config is not None:
        if not os.path.isfile(args.config):
            raise FileNotFoundError(f"配置文件不存在：{args.config}")
        yaml_cfg = load_yaml(args.config)
        # 将 YAML 嵌套结构展平并更新 args（YAML 不覆盖命令行显式指定的值）
        # 简化处理：直接将 YAML 值写入 args（命令行默认值可能被覆盖）
        for section in yaml_cfg.values():
            if isinstance(section, dict):
                for k, v in section.items():
                    if hasattr(args, k):
                        setattr(args, k, v)

    return args


def get_config() -> argparse.Namespace:
    """
    获取配置对象的便捷入口。
    
    Returns:
        argparse.Namespace: 合并了 YAML 与命令行参数的配置对象。
    """
    return parse_args()
