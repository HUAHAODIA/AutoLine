"""
build_model.py
--------------
模型实例化模块：提供 build_hrnet() 工厂函数，以及可选的权重初始化和预训练加载逻辑。

使用方法:
    from models.build_model import build_hrnet

    model = build_hrnet(in_channels=1, out_channels=1, width=18)
"""

import torch
import torch.nn as nn

from .hrnet import HRNet


def _init_weights(module: nn.Module) -> None:
    """
    递归初始化网络权重：
        - Conv2d      : Kaiming 正态初始化（适合 ReLU 激活）
        - BatchNorm2d : weight=1，bias=0
        - Linear      : 正态分布初始化
    """
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.01)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def build_hrnet(
    in_channels: int = 1,
    out_channels: int = 1,
    width: int = 18,
    pretrained_path: str = None,
) -> HRNet:
    """
    实例化 HRNet 回归模型并完成权重初始化。

    Args:
        in_channels     (int) : 输入图像通道数，默认 1（单通道灰度 MIP 图）。
        out_channels    (int) : 输出热图通道数，默认 1（单通道高斯热图）。
        width           (int) : 基础通道宽度，默认 18（HRNet-W18）。
        pretrained_path (str) : 可选。若提供有效路径，从该路径加载预训练权重（.pth 文件）。
                                加载方式为 strict=False，允许首尾层通道不匹配（跳过不兼容层）。

    Returns:
        HRNet: 初始化完毕的 HRNet 模型实例。
    """
    model = HRNet(in_channels=in_channels, out_channels=out_channels, width=width)

    # Kaiming 初始化全部权重
    _init_weights(model)

    # 若提供预训练权重路径，尝试加载（跳过不匹配的层）
    if pretrained_path is not None:
        try:
            state_dict = torch.load(pretrained_path, map_location="cpu")
            # 某些预训练 checkpoint 将权重嵌套在 'model' 或 'state_dict' 键下
            if "model" in state_dict:
                state_dict = state_dict["model"]
            elif "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]

            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            print(f"[build_hrnet] 预训练权重加载完成：{pretrained_path}")
            if missing:
                print(f"  缺失的键（将使用随机初始化）：{missing}")
            if unexpected:
                print(f"  多余的键（已忽略）：{unexpected}")
        except FileNotFoundError:
            print(f"[build_hrnet] 警告：预训练权重文件不存在：{pretrained_path}，使用随机初始化。")
        except Exception as exc:
            print(f"[build_hrnet] 警告：加载预训练权重失败（{exc}），使用随机初始化。")

    return model


def count_parameters(model: nn.Module) -> int:
    """统计模型可训练参数总量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 简单的可用性验证
    model = build_hrnet(in_channels=1, out_channels=1, width=18)
    model.eval()

    dummy = torch.randn(2, 1, 512, 512)
    with torch.no_grad():
        output = model(dummy)

    print(f"输入形状  : {dummy.shape}")
    print(f"输出形状  : {output.shape}")
    print(f"输出值域  : [{output.min().item():.4f}, {output.max().item():.4f}]")
    print(f"可训练参数: {count_parameters(model):,}")
