#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAM 掩码转 YOLO BBox 标签

功能：从 SAM 分割掩码中提取边界框，转换为 YOLO 格式标签
输入：SAM 输出的 PNG 掩码文件
输出：YOLO 格式的 txt 标签文件

作者：Auto-generated
日期：2026-01-18
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser(
        description="SAM 掩码转 YOLO BBox 标签",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument("--mask-dir", type=str, default="./dataset/pine-v1/sam3_masks",
                        help="SAM3 掩码目录")
    parser.add_argument("--image-dir", type=str, default="./dataset/pine-v1/image",
                        help="原始图像目录（用于获取图像尺寸）")
    parser.add_argument("--output", type=str, default="./dataset/pine-v1/labels_from_sam",
                        help="YOLO 标签输出目录")
    parser.add_argument("--class-id", type=int, default=0,
                        help="类别 ID（松果 = 0）")
    parser.add_argument("--min-area", type=int, default=100,
                        help="最小掩码面积（像素），过滤噪声")
    parser.add_argument("--use-minrect", action="store_true",
                        help="使用最小外接矩形（旋转框）而非轴对齐框")
    parser.add_argument("--visualize", action="store_true",
                        help="可视化转换结果")
    parser.add_argument("--vis-output", type=str, default="./runs/sam_to_bbox_vis",
                        help="可视化输出目录")
    
    return parser.parse_args()


def mask_to_bbox(mask, min_area=100):
    """
    从二值掩码提取边界框
    
    Args:
        mask: 二值掩码 (H, W)，非零区域为目标
        min_area: 最小面积阈值
    
    Returns:
        list of (x1, y1, x2, y2) 边界框列表
    """
    bboxes = []
    
    # 查找连通区域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    
    # 跳过背景（label=0）
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        
        if area < min_area:
            continue
        
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        
        bboxes.append((x, y, x + w, y + h))
    
    return bboxes


def mask_to_bbox_contour(mask, min_area=100, use_minrect=False):
    """
    使用轮廓方法从掩码提取边界框（更精确）
    
    Args:
        mask: 二值掩码
        min_area: 最小面积
        use_minrect: 是否使用最小外接矩形
    
    Returns:
        list of bbox
    """
    bboxes = []
    
    # 查找轮廓
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        if area < min_area:
            continue
        
        if use_minrect:
            # 最小外接矩形（可能旋转）
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            x_min, y_min = box.min(axis=0)
            x_max, y_max = box.max(axis=0)
        else:
            # 轴对齐边界框
            x, y, w, h = cv2.boundingRect(contour)
            x_min, y_min = x, y
            x_max, y_max = x + w, y + h
        
        bboxes.append((x_min, y_min, x_max, y_max))
    
    return bboxes


def bbox_to_yolo(bbox, img_width, img_height):
    """
    将 (x1, y1, x2, y2) 转换为 YOLO 格式 (x_center, y_center, width, height)
    所有值归一化到 [0, 1]
    """
    x1, y1, x2, y2 = bbox
    
    x_center = (x1 + x2) / 2 / img_width
    y_center = (y1 + y2) / 2 / img_height
    width = (x2 - x1) / img_width
    height = (y2 - y1) / img_height
    
    # 裁剪到 [0, 1]
    x_center = np.clip(x_center, 0, 1)
    y_center = np.clip(y_center, 0, 1)
    width = np.clip(width, 0, 1)
    height = np.clip(height, 0, 1)
    
    return x_center, y_center, width, height


def process_combined_mask(mask_path, img_size, class_id, min_area):
    """处理合并掩码文件（多个实例用不同像素值标记）"""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    
    img_h, img_w = img_size
    labels = []
    
    # 获取所有唯一的实例 ID
    unique_ids = np.unique(mask)
    unique_ids = unique_ids[unique_ids > 0]  # 排除背景
    
    for inst_id in unique_ids:
        inst_mask = (mask == inst_id).astype(np.uint8) * 255
        bboxes = mask_to_bbox_contour(inst_mask, min_area=min_area)
        
        for bbox in bboxes:
            yolo_bbox = bbox_to_yolo(bbox, img_w, img_h)
            labels.append((class_id, *yolo_bbox))
    
    return labels


def process_single_mask(mask_path, img_size, class_id, min_area):
    """处理单个二值掩码文件"""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    
    img_h, img_w = img_size
    labels = []
    
    # 二值化
    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    bboxes = mask_to_bbox_contour(binary_mask, min_area=min_area)
    
    for bbox in bboxes:
        yolo_bbox = bbox_to_yolo(bbox, img_w, img_h)
        labels.append((class_id, *yolo_bbox))
    
    return labels


def get_image_size(image_dir, image_name):
    """获取图像尺寸"""
    image_dir = Path(image_dir)
    
    # 尝试不同扩展名
    for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.PNG']:
        img_path = image_dir / f"{image_name}{ext}"
        if img_path.exists():
            img = cv2.imread(str(img_path))
            if img is not None:
                return img.shape[:2]  # (height, width)
    
    return None


def visualize_result(image_path, labels, output_path, image_name):
    """可视化检测结果"""
    img = cv2.imread(str(image_path))
    if img is None:
        return
    
    h, w = img.shape[:2]
    
    for label in labels:
        class_id, x_center, y_center, width, height = label
        
        # 转回像素坐标
        x1 = int((x_center - width / 2) * w)
        y1 = int((y_center - height / 2) * h)
        x2 = int((x_center + width / 2) * w)
        y2 = int((y_center + height / 2) * h)
        
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"pinecone", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path / f"{image_name}_bbox.jpg"), img)


def main():
    args = parse_args()
    
    print("=" * 60)
    print("SAM 掩码转 YOLO BBox 标签")
    print("=" * 60)
    print(f"掩码目录: {args.mask_dir}")
    print(f"图像目录: {args.image_dir}")
    print(f"输出目录: {args.output}")
    print(f"类别 ID: {args.class_id}")
    print(f"最小面积: {args.min_area}")
    print("=" * 60)
    
    mask_dir = Path(args.mask_dir)
    image_dir = Path(args.image_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 收集掩码文件（按图像名分组）
    mask_files = list(mask_dir.glob("*.png"))
    print(f"\n找到 {len(mask_files)} 个掩码文件")
    
    # 按图像名分组
    image_masks = defaultdict(list)
    for mask_path in mask_files:
        # 解析文件名，提取原始图像名
        # 格式: {image_name}_mask.png 或 {image_name}_mask_001.png 或 {image_name}_masks_combined.png
        name = mask_path.stem
        if "_masks_combined" in name:
            img_name = name.replace("_masks_combined", "")
            image_masks[img_name].append(("combined", mask_path))
        elif "_mask_" in name:
            # 单个实例掩码
            img_name = name.rsplit("_mask_", 1)[0]
            image_masks[img_name].append(("single", mask_path))
        elif "_mask" in name:
            img_name = name.replace("_mask", "")
            image_masks[img_name].append(("single", mask_path))
    
    print(f"共 {len(image_masks)} 张图像有掩码")
    
    total_labels = 0
    
    for img_name, masks in sorted(image_masks.items()):
        print(f"\n处理: {img_name}")
        
        # 获取图像尺寸
        img_size = get_image_size(image_dir, img_name)
        if img_size is None:
            print(f"  警告: 找不到对应图像，跳过")
            continue
        
        all_labels = []
        
        # 优先使用合并掩码
        combined_masks = [m for m in masks if m[0] == "combined"]
        single_masks = [m for m in masks if m[0] == "single"]
        
        if combined_masks:
            # 使用合并掩码
            for _, mask_path in combined_masks:
                labels = process_combined_mask(
                    mask_path, img_size, args.class_id, args.min_area
                )
                all_labels.extend(labels)
        else:
            # 使用单独掩码
            for _, mask_path in single_masks:
                labels = process_single_mask(
                    mask_path, img_size, args.class_id, args.min_area
                )
                all_labels.extend(labels)
        
        # 保存 YOLO 标签
        if all_labels:
            label_path = output_dir / f"{img_name}.txt"
            with open(label_path, 'w') as f:
                for label in all_labels:
                    class_id, x_c, y_c, w, h = label
                    f.write(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")
            
            print(f"  提取 {len(all_labels)} 个边界框 -> {label_path.name}")
            total_labels += len(all_labels)
            
            # 可视化
            if args.visualize:
                for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.PNG']:
                    img_path = image_dir / f"{img_name}{ext}"
                    if img_path.exists():
                        visualize_result(img_path, all_labels, args.vis_output, img_name)
                        break
        else:
            print(f"  无有效边界框")
    
    print("\n" + "=" * 60)
    print("转换完成！")
    print(f"总计提取 {total_labels} 个边界框")
    print(f"标签保存至: {output_dir}")
    if args.visualize:
        print(f"可视化保存至: {args.vis_output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
