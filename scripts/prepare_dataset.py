#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO 数据集准备工具

功能：
1. 划分训练集/验证集
2. 生成 YOLO 数据集配置文件 (data.yaml)
3. 验证标注文件完整性

作者：Auto-generated
日期：2026-01-18
"""

import argparse
from pathlib import Path
import shutil
import random
import yaml
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO 数据集准备工具",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument("--image-dir", type=str, default="./dataset/pine-v1/image",
                        help="原始图像目录")
    parser.add_argument("--label-dir", type=str, default="./dataset/pine-v1/label",
                        help="标签目录（YOLO 格式 txt）")
    parser.add_argument("--output", type=str, default="./dataset/pinecone_yolo",
                        help="输出数据集目录")
    parser.add_argument("--val-ratio", type=float, default=0.2,
                        help="验证集比例")
    parser.add_argument("--test-ratio", type=float, default=0.0,
                        help="测试集比例（可选）")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    parser.add_argument("--copy", action="store_true",
                        help="复制文件（默认创建符号链接）")
    parser.add_argument("--class-names", type=str, nargs="+", default=["pinecone"],
                        help="类别名称列表")
    
    return parser.parse_args()


def get_paired_files(image_dir, label_dir):
    """获取配对的图像和标签文件"""
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    
    # 支持的图像格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    
    # 收集所有图像
    images = {}
    for ext in image_extensions:
        for img_path in image_dir.glob(f"*{ext}"):
            images[img_path.stem] = img_path
        for img_path in image_dir.glob(f"*{ext.upper()}"):
            images[img_path.stem] = img_path
    
    # 收集所有标签
    labels = {}
    for label_path in label_dir.glob("*.txt"):
        labels[label_path.stem] = label_path
    
    # 找出配对的文件
    paired = []
    missing_labels = []
    missing_images = []
    
    for name, img_path in images.items():
        if name in labels:
            paired.append((name, img_path, labels[name]))
        else:
            missing_labels.append(name)
    
    for name in labels:
        if name not in images:
            missing_images.append(name)
    
    return paired, missing_labels, missing_images


def split_dataset(paired_files, val_ratio, test_ratio, seed):
    """划分数据集"""
    random.seed(seed)
    
    # 打乱顺序
    files = paired_files.copy()
    random.shuffle(files)
    
    n_total = len(files)
    n_test = int(n_total * test_ratio)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val - n_test
    
    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:] if n_test > 0 else []
    
    return train_files, val_files, test_files


def create_dataset_structure(output_dir, train_files, val_files, test_files, copy_files=False):
    """创建 YOLO 数据集目录结构"""
    output_dir = Path(output_dir)
    
    # 创建目录结构
    splits = {
        'train': train_files,
        'val': val_files,
    }
    if test_files:
        splits['test'] = test_files
    
    for split_name, files in splits.items():
        img_dir = output_dir / 'images' / split_name
        lbl_dir = output_dir / 'labels' / split_name
        
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        
        for name, img_path, lbl_path in files:
            # 目标路径
            dst_img = img_dir / img_path.name
            dst_lbl = lbl_dir / lbl_path.name
            
            if copy_files:
                # 复制文件
                shutil.copy2(img_path, dst_img)
                shutil.copy2(lbl_path, dst_lbl)
            else:
                # 创建符号链接
                if dst_img.exists() or dst_img.is_symlink():
                    dst_img.unlink()
                if dst_lbl.exists() or dst_lbl.is_symlink():
                    dst_lbl.unlink()
                
                dst_img.symlink_to(img_path.resolve())
                dst_lbl.symlink_to(lbl_path.resolve())
    
    return splits


def create_yaml_config(output_dir, class_names, splits):
    """创建 YOLO 数据集配置文件"""
    output_dir = Path(output_dir)
    
    config = {
        'path': str(output_dir.resolve()),
        'train': 'images/train',
        'val': 'images/val',
        'names': {i: name for i, name in enumerate(class_names)},
        'nc': len(class_names),
    }
    
    if 'test' in splits:
        config['test'] = 'images/test'
    
    yaml_path = output_dir / 'data.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    return yaml_path


def validate_labels(paired_files, num_classes):
    """验证标签文件"""
    issues = []
    stats = defaultdict(int)
    
    for name, img_path, lbl_path in paired_files:
        with open(lbl_path, 'r') as f:
            lines = f.readlines()
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 5:
                issues.append(f"{lbl_path.name}:{i+1} - 列数不足: {len(parts)}")
                continue
            
            try:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # 检查类别 ID
                if class_id < 0 or class_id >= num_classes:
                    issues.append(f"{lbl_path.name}:{i+1} - 无效类别 ID: {class_id}")
                
                # 检查坐标范围
                for val, name_val in [(x_center, 'x_center'), (y_center, 'y_center'),
                                       (width, 'width'), (height, 'height')]:
                    if val < 0 or val > 1:
                        issues.append(f"{lbl_path.name}:{i+1} - {name_val} 超出范围: {val}")
                
                stats[class_id] += 1
                
            except ValueError as e:
                issues.append(f"{lbl_path.name}:{i+1} - 解析错误: {e}")
    
    return issues, dict(stats)


def main():
    args = parse_args()
    
    print("=" * 60)
    print("YOLO 数据集准备工具")
    print("=" * 60)
    print(f"图像目录: {args.image_dir}")
    print(f"标签目录: {args.label_dir}")
    print(f"输出目录: {args.output}")
    print(f"验证集比例: {args.val_ratio}")
    print(f"测试集比例: {args.test_ratio}")
    print(f"类别: {args.class_names}")
    print("=" * 60)
    
    # 获取配对文件
    print("\n正在扫描文件...")
    paired, missing_labels, missing_images = get_paired_files(
        args.image_dir, args.label_dir
    )
    
    print(f"配对文件: {len(paired)}")
    if missing_labels:
        print(f"缺少标签的图像: {len(missing_labels)}")
        if len(missing_labels) <= 10:
            for name in missing_labels:
                print(f"  - {name}")
    if missing_images:
        print(f"缺少图像的标签: {len(missing_images)}")
    
    if not paired:
        print("\n错误: 没有找到配对的图像和标签！")
        return
    
    # 验证标签
    print("\n正在验证标签...")
    issues, stats = validate_labels(paired, len(args.class_names))
    
    if issues:
        print(f"发现 {len(issues)} 个问题:")
        for issue in issues[:20]:
            print(f"  - {issue}")
        if len(issues) > 20:
            print(f"  ... 还有 {len(issues) - 20} 个问题")
    else:
        print("标签验证通过！")
    
    print("\n标签统计:")
    for class_id, count in sorted(stats.items()):
        class_name = args.class_names[class_id] if class_id < len(args.class_names) else f"unknown_{class_id}"
        print(f"  - {class_name} (id={class_id}): {count} 个实例")
    
    # 划分数据集
    print("\n正在划分数据集...")
    train_files, val_files, test_files = split_dataset(
        paired, args.val_ratio, args.test_ratio, args.seed
    )
    
    print(f"训练集: {len(train_files)}")
    print(f"验证集: {len(val_files)}")
    if test_files:
        print(f"测试集: {len(test_files)}")
    
    # 创建数据集结构
    print("\n正在创建数据集...")
    splits = create_dataset_structure(
        args.output, train_files, val_files, test_files, args.copy
    )
    
    # 创建配置文件
    yaml_path = create_yaml_config(args.output, args.class_names, splits)
    
    print("\n" + "=" * 60)
    print("数据集准备完成！")
    print(f"数据集目录: {args.output}")
    print(f"配置文件: {yaml_path}")
    print()
    print("目录结构:")
    print(f"  {args.output}/")
    print("  ├── data.yaml")
    print("  ├── images/")
    print("  │   ├── train/")
    print("  │   └── val/")
    print("  └── labels/")
    print("      ├── train/")
    print("      └── val/")
    print()
    print("下一步: 使用以下命令开始训练:")
    print(f"  python scripts/yolo_train.py --data {yaml_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
