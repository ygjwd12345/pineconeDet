#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO 有监督训练脚本

功能：使用标注数据训练 YOLO 模型进行松果检测
支持：YOLOv8 / YOLOv11 (YOLO11)

作者：Auto-generated
日期：2026-01-18
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO 有监督训练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # 数据集配置
    parser.add_argument("--data", type=str, default="./dataset/pinecone_yolo/data.yaml",
                        help="数据集配置文件路径")
    
    # 模型配置
    parser.add_argument("--model", type=str, default="yolo11s.pt",
                        help="预训练模型 (yolo11n/s/m/l/x.pt 或 yolov8n/s/m/l/x.pt)")
    parser.add_argument("--resume", type=str, default="",
                        help="从检查点恢复训练")
    
    # 训练参数
    parser.add_argument("--epochs", type=int, default=100,
                        help="训练轮数")
    parser.add_argument("--batch", type=int, default=16,
                        help="批次大小")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="训练图像尺寸")
    parser.add_argument("--device", type=str, default="",
                        help="训练设备 (cuda:0 / cpu / mps)")
    parser.add_argument("--workers", type=int, default=8,
                        help="数据加载线程数")
    
    # 优化器参数
    parser.add_argument("--optimizer", type=str, default="auto",
                        choices=["SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp", "auto"],
                        help="优化器")
    parser.add_argument("--lr0", type=float, default=0.01,
                        help="初始学习率")
    parser.add_argument("--lrf", type=float, default=0.01,
                        help="最终学习率 (lr0 * lrf)")
    parser.add_argument("--momentum", type=float, default=0.937,
                        help="SGD 动量 / Adam beta1")
    parser.add_argument("--weight-decay", type=float, default=0.0005,
                        help="权重衰减")
    
    # 数据增强
    parser.add_argument("--hsv-h", type=float, default=0.015,
                        help="色调增强")
    parser.add_argument("--hsv-s", type=float, default=0.7,
                        help="饱和度增强")
    parser.add_argument("--hsv-v", type=float, default=0.4,
                        help="亮度增强")
    parser.add_argument("--degrees", type=float, default=0.0,
                        help="旋转角度")
    parser.add_argument("--translate", type=float, default=0.1,
                        help="平移比例")
    parser.add_argument("--scale", type=float, default=0.5,
                        help="缩放比例")
    parser.add_argument("--shear", type=float, default=0.0,
                        help="剪切角度")
    parser.add_argument("--flipud", type=float, default=0.0,
                        help="上下翻转概率")
    parser.add_argument("--fliplr", type=float, default=0.5,
                        help="左右翻转概率")
    parser.add_argument("--mosaic", type=float, default=1.0,
                        help="马赛克增强概率")
    parser.add_argument("--mixup", type=float, default=0.0,
                        help="MixUp 增强概率")
    parser.add_argument("--copy-paste", type=float, default=0.0,
                        help="Copy-Paste 增强概率")
    
    # 输出配置
    parser.add_argument("--project", type=str, default="./runs/train",
                        help="项目输出目录")
    parser.add_argument("--name", type=str, default="pinecone",
                        help="实验名称")
    parser.add_argument("--exist-ok", action="store_true",
                        help="覆盖已存在的实验")
    parser.add_argument("--patience", type=int, default=50,
                        help="早停耐心值")
    parser.add_argument("--save-period", type=int, default=-1,
                        help="每隔多少轮保存模型 (-1 禁用)")
    
    # 小目标优化
    parser.add_argument("--small-object", action="store_true",
                        help="启用小目标优化参数")
    
    return parser.parse_args()


def get_small_object_config():
    """获取小目标检测优化配置"""
    return {
        'imgsz': 1280,          # 更大的输入尺寸
        'mosaic': 0.5,          # 降低马赛克，避免小目标被过度遮挡
        'scale': 0.3,           # 减小缩放范围
        'copy_paste': 0.3,      # 启用 copy-paste 增强小目标
    }


def train(args):
    """执行训练"""
    
    print("=" * 60)
    print("YOLO 有监督训练")
    print("=" * 60)
    print(f"数据集: {args.data}")
    print(f"模型: {args.model}")
    print(f"训练轮数: {args.epochs}")
    print(f"批次大小: {args.batch}")
    print(f"图像尺寸: {args.imgsz}")
    print(f"设备: {args.device if args.device else 'auto'}")
    print(f"小目标优化: {args.small_object}")
    print("=" * 60)
    
    # 检查数据集配置文件
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"数据集配置文件不存在: {args.data}")
    
    # 加载模型
    if args.resume:
        print(f"\n从检查点恢复: {args.resume}")
        model = YOLO(args.resume)
    else:
        print(f"\n加载预训练模型: {args.model}")
        model = YOLO(args.model)
    
    # 构建训练参数
    train_kwargs = {
        'data': str(data_path),
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'patience': args.patience,
        'save_period': args.save_period,
        'project': args.project,
        'name': args.name,
        'exist_ok': args.exist_ok,
        'workers': args.workers,
        'optimizer': args.optimizer,
        'lr0': args.lr0,
        'lrf': args.lrf,
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        'hsv_h': args.hsv_h,
        'hsv_s': args.hsv_s,
        'hsv_v': args.hsv_v,
        'degrees': args.degrees,
        'translate': args.translate,
        'scale': args.scale,
        'shear': args.shear,
        'flipud': args.flipud,
        'fliplr': args.fliplr,
        'mosaic': args.mosaic,
        'mixup': args.mixup,
        'copy_paste': args.copy_paste,
        'verbose': True,
    }
    
    # 设备
    if args.device:
        train_kwargs['device'] = args.device
    
    # 小目标优化
    if args.small_object:
        print("\n启用小目标优化配置...")
        small_config = get_small_object_config()
        train_kwargs.update(small_config)
        print(f"  - 图像尺寸: {small_config['imgsz']}")
        print(f"  - 马赛克: {small_config['mosaic']}")
        print(f"  - 缩放: {small_config['scale']}")
        print(f"  - Copy-Paste: {small_config['copy_paste']}")
    
    # 开始训练
    print("\n开始训练...")
    results = model.train(**train_kwargs)
    
    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"最佳模型: {args.project}/{args.name}/weights/best.pt")
    print(f"最后模型: {args.project}/{args.name}/weights/last.pt")
    print("=" * 60)
    
    return results


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
