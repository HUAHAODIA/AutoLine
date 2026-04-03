"""
train.py
--------
训练主干脚本：包含完整的训练循环（Train Loop）、验证循环（Val Loop）和模型保存逻辑。

用法示例:
    # 使用命令行参数
    python train.py --image_dir /data/images --heatmap_dir /data/heatmaps \\
                    --val_image_dir /data/val_images --val_heatmap_dir /data/val_heatmaps \\
                    --epochs 100 --lr 0.001 --batch_size 4

    # 使用 YAML 配置文件
    python train.py --config config.yaml
"""

import os
import sys

# 将项目根目录添加到 Python 路径，确保模块可正确导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.optim as optim

from core.loss import AWingLoss, HeatmapMSELoss
from core.metrics import calculate_ASSD, calculate_HD95
from core.post_process import extract_curve_from_heatmap
from data.dataset import build_dataloader
from models.build_model import build_hrnet
from utils.config import get_config
from utils.visualize import plot_training_curves, save_comparison


def build_loss(loss_type: str):
    """根据配置构建损失函数。"""
    if loss_type == "awing":
        return AWingLoss()
    return HeatmapMSELoss()


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    criterion,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_interval: int = 10,
) -> float:
    """
    执行一个训练 epoch。

    Returns:
        float: 本 epoch 的平均训练损失。
    """
    model.train()
    total_loss = 0.0
    num_steps = len(loader)

    for step, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)       # (B, 1, H, W)
        heatmaps = batch["heatmap"].to(device, non_blocking=True)   # (B, 1, H, W)

        optimizer.zero_grad()
        pred = model(images)                    # (B, 1, H, W)
        loss = criterion(pred, heatmaps)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (step + 1) % log_interval == 0 or (step + 1) == num_steps:
            avg_so_far = total_loss / (step + 1)
            print(
                f"  [Epoch {epoch:03d}] Step {step+1:4d}/{num_steps} "
                f"| Loss: {loss.item():.6f} | Avg: {avg_so_far:.6f}"
            )

    return total_loss / num_steps


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader,
    criterion,
    device: torch.device,
    threshold: float = 0.3,
) -> tuple:
    """
    在验证集上评估模型。

    Returns:
        tuple: (avg_loss, avg_assd, avg_hd95)
    """
    model.eval()
    total_loss = 0.0
    assd_list = []
    hd95_list = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        heatmaps = batch["heatmap"].to(device, non_blocking=True)

        pred = model(images)
        loss = criterion(pred, heatmaps)
        total_loss += loss.item()

        # 对 batch 中的每张图提取曲线并计算指标
        pred_np = pred.cpu().numpy()     # (B, 1, H, W)
        gt_np = heatmaps.cpu().numpy()  # (B, 1, H, W)

        for i in range(pred_np.shape[0]):
            pred_curve = extract_curve_from_heatmap(pred_np[i, 0], threshold=threshold)
            gt_curve = extract_curve_from_heatmap(gt_np[i, 0], threshold=threshold)

            assd_list.append(calculate_ASSD(pred_curve, gt_curve))
            hd95_list.append(calculate_HD95(pred_curve, gt_curve))

    avg_loss = total_loss / len(loader)
    # 过滤掉 inf（空曲线导致），计算有效值的平均
    valid_assd = [v for v in assd_list if v != float("inf")]
    valid_hd95 = [v for v in hd95_list if v != float("inf")]
    avg_assd = sum(valid_assd) / len(valid_assd) if valid_assd else float("inf")
    avg_hd95 = sum(valid_hd95) / len(valid_hd95) if valid_hd95 else float("inf")

    return avg_loss, avg_assd, avg_hd95


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    save_dir: str,
    filename: str = "checkpoint.pth",
) -> None:
    """保存训练 checkpoint。"""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
        },
        path,
    )


def main():
    args = get_config()

    # ---------- 设备 ----------
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")

    # ---------- 数据加载 ----------
    train_loader = build_dataloader(
        image_dir=args.image_dir,
        heatmap_dir=args.heatmap_dir,
        image_size=tuple(args.image_size),
        batch_size=args.batch_size,
        is_train=True,
        num_workers=args.num_workers,
        normalize=args.normalize,
    )
    print(f"训练集样本数：{len(train_loader.dataset)}")

    val_loader = None
    if args.val_image_dir and args.val_heatmap_dir:
        val_loader = build_dataloader(
            image_dir=args.val_image_dir,
            heatmap_dir=args.val_heatmap_dir,
            image_size=tuple(args.image_size),
            batch_size=args.batch_size,
            is_train=False,
            num_workers=args.num_workers,
            normalize=args.normalize,
        )
        print(f"验证集样本数：{len(val_loader.dataset)}")

    # ---------- 模型 ----------
    model = build_hrnet(
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        width=args.width,
        pretrained_path=args.pretrained_path,
    ).to(device)

    # ---------- 损失函数与优化器 ----------
    criterion = build_loss(args.loss)
    optimizer = optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 1
    best_val_loss = float("inf")

    # ---------- 断点续训 ----------
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("val_loss", float("inf"))
        print(f"从 epoch {start_epoch} 恢复训练，当前最佳验证损失：{best_val_loss:.6f}")

    # ---------- 记录曲线 ----------
    train_losses, val_losses, val_assds, val_hd95s = [], [], [], []

    print(f"\n开始训练，共 {args.epochs} 个 epoch...\n")

    for epoch in range(start_epoch, args.epochs + 1):
        # 训练
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.log_interval
        )
        scheduler.step()
        train_losses.append(train_loss)

        # 验证
        if val_loader is not None:
            val_loss, avg_assd, avg_hd95 = validate(
                model, val_loader, criterion, device, threshold=args.threshold
            )
            val_losses.append(val_loss)
            val_assds.append(avg_assd)
            val_hd95s.append(avg_hd95)

            print(
                f"[Epoch {epoch:03d}] Train Loss: {train_loss:.6f} "
                f"| Val Loss: {val_loss:.6f} "
                f"| ASSD: {avg_assd:.2f}px "
                f"| HD95: {avg_hd95:.2f}px"
            )

            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model, optimizer, epoch, val_loss, args.save_dir, "best_model.pth"
                )
                print(f"  ✓ 最佳模型已保存（val_loss={val_loss:.6f}）")
        else:
            print(f"[Epoch {epoch:03d}] Train Loss: {train_loss:.6f}")
            val_losses.append(train_loss)  # 无验证集时用训练损失占位

        # 每 10 个 epoch 保存一次 checkpoint
        if epoch % 10 == 0:
            save_checkpoint(
                model, optimizer, epoch, val_losses[-1], args.save_dir,
                f"checkpoint_epoch{epoch:04d}.pth"
            )

    # ---------- 保存最终模型与训练曲线 ----------
    save_checkpoint(model, optimizer, args.epochs, val_losses[-1], args.save_dir, "last_model.pth")

    curve_path = os.path.join(args.save_dir, "training_curves.png")
    plot_training_curves(
        train_losses=train_losses,
        val_losses=val_losses,
        val_assds=val_assds if val_assds else None,
        val_hd95s=val_hd95s if val_hd95s else None,
        save_path=curve_path,
    )
    print(f"\n训练完成！训练曲线已保存至：{curve_path}")


if __name__ == "__main__":
    main()
