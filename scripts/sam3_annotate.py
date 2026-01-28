#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAM3 标注工具 - 支持多文本 Prompt + NMS 自动标注

功能：使用 SAM3 (Segment Anything Model 3) 进行松果图像的自动/交互式标注
特点：
  - SAM3 支持文本 prompt，可以直接用 "pine cone" 进行分割
  - 支持多个 prompt 同时检测，最后用 NMS 合并结果
  - 提高召回率

参考：https://github.com/facebookresearch/sam3

作者：Auto-generated
日期：2026-01-18

安装：
  conda create -n sam3 python=3.12
  conda activate sam3
  pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
  git clone https://github.com/facebookresearch/sam3.git
  cd sam3 && pip install -e .
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


# 默认松果相关的多个 prompt
DEFAULT_PROMPTS = [
    "pine cone",
    "pinecone",
    "conifer cone",
    "brown cone on tree",
    "seed cone",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="SAM3 标注工具 - 支持多文本 Prompt + NMS",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument("--source", type=str, default="./dataset/pine-v1/image",
                        help="输入图像目录")
    parser.add_argument("--output", type=str, default="./dataset/pine-v1/sam3_masks",
                        help="SAM3 掩码输出目录")
    parser.add_argument("--prompts", type=str, nargs="+", 
                        default=DEFAULT_PROMPTS,
                        help="文本 prompts 列表（多个 prompt 检测后 NMS 合并）")
    parser.add_argument("--conf", type=float, default=0.3,
                        help="置信度阈值")
    parser.add_argument("--nms-iou", type=float, default=0.5,
                        help="NMS IoU 阈值（用于合并多个 prompt 的结果）")
    parser.add_argument("--save-vis", action="store_true",
                        help="保存可视化结果")
    parser.add_argument("--vis-output", type=str, default="./runs/sam3_vis",
                        help="可视化输出目录")
    parser.add_argument("--interactive", action="store_true",
                        help="启用交互式标注模式（点击添加/删除点）")
    
    return parser.parse_args()


def compute_iou(box1, box2):
    """计算两个边界框的 IoU"""
    x1_1, y1_1, x2_1, y2_1 = box1[:4]
    x1_2, y1_2, x2_2, y2_2 = box2[:4]
    
    # 计算交集
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    inter_area = (x2_i - x1_i) * (y2_i - y1_i)
    
    # 计算并集
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def compute_mask_iou(mask1, mask2):
    """计算两个掩码的 IoU"""
    mask1_np = mask1.cpu().numpy() if hasattr(mask1, 'cpu') else mask1
    mask2_np = mask2.cpu().numpy() if hasattr(mask2, 'cpu') else mask2
    
    if mask1_np.ndim > 2:
        mask1_np = mask1_np.squeeze()
    if mask2_np.ndim > 2:
        mask2_np = mask2_np.squeeze()
    
    mask1_bool = mask1_np > 0.5
    mask2_bool = mask2_np > 0.5
    
    intersection = np.logical_and(mask1_bool, mask2_bool).sum()
    union = np.logical_or(mask1_bool, mask2_bool).sum()
    
    return intersection / union if union > 0 else 0.0


def nms_with_masks(masks, boxes, scores, iou_threshold=0.5):
    """
    对检测结果进行 NMS（基于掩码 IoU）
    
    Args:
        masks: 掩码列表
        boxes: 边界框列表
        scores: 置信度列表
        iou_threshold: IoU 阈值
    
    Returns:
        过滤后的 masks, boxes, scores
    """
    if len(masks) == 0:
        return [], [], []
    
    # 转换为 numpy
    scores_np = np.array([
        float(s.cpu() if hasattr(s, 'cpu') else s) for s in scores
    ])
    
    # 按置信度排序（降序）
    indices = np.argsort(scores_np)[::-1]
    
    keep = []
    
    while len(indices) > 0:
        # 保留当前最高置信度的检测
        current = indices[0]
        keep.append(current)
        
        if len(indices) == 1:
            break
        
        # 计算与其他检测的 IoU
        remaining = indices[1:]
        remove_indices = []
        
        for i, idx in enumerate(remaining):
            iou = compute_mask_iou(masks[current], masks[idx])
            if iou > iou_threshold:
                remove_indices.append(i)
        
        # 移除重叠的检测
        indices = np.delete(remaining, remove_indices)
    
    # 返回保留的检测
    kept_masks = [masks[i] for i in keep]
    kept_boxes = [boxes[i] for i in keep]
    kept_scores = [scores[i] for i in keep]
    
    return kept_masks, kept_boxes, kept_scores


class SAM3Annotator:
    """SAM3 标注器"""
    
    def __init__(self):
        """初始化 SAM3 模型"""
        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            
            print("正在加载 SAM3 模型...")
            self.model = build_sam3_image_model()
            self.processor = Sam3Processor(self.model)
            print("SAM3 模型加载完成")
            
        except ImportError:
            print("=" * 60)
            print("错误: 未安装 SAM3")
            print()
            print("请按以下步骤安装:")
            print()
            print("  # 1. 创建 conda 环境")
            print("  conda create -n sam3 python=3.12")
            print("  conda activate sam3")
            print()
            print("  # 2. 安装 PyTorch")
            print("  pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126")
            print()
            print("  # 3. 克隆并安装 SAM3")
            print("  git clone https://github.com/facebookresearch/sam3.git")
            print("  cd sam3 && pip install -e .")
            print()
            print("  # 4. 登录 HuggingFace 下载模型权重")
            print("  huggingface-cli login")
            print("=" * 60)
            raise
        
        self.inference_state = None
    
    def set_image(self, image_path):
        """设置当前图像"""
        image = Image.open(image_path)
        self.inference_state = self.processor.set_image(image)
        self.current_image = cv2.imread(str(image_path))
        return image
    
    def predict_with_text(self, prompt, conf_threshold=0.3):
        """使用单个文本 prompt 进行预测"""
        if self.inference_state is None:
            raise ValueError("请先调用 set_image() 设置图像")
        
        output = self.processor.set_text_prompt(
            state=self.inference_state,
            prompt=prompt
        )
        
        masks = output["masks"]
        boxes = output["boxes"]
        scores = output["scores"]
        
        # 过滤低置信度结果
        valid_indices = scores >= conf_threshold
        
        filtered_masks = masks[valid_indices] if len(masks) > 0 else []
        filtered_boxes = boxes[valid_indices] if len(boxes) > 0 else []
        filtered_scores = scores[valid_indices] if len(scores) > 0 else []
        
        return filtered_masks, filtered_boxes, filtered_scores
    
    def predict_with_multi_prompts(self, prompts, conf_threshold=0.3, nms_iou=0.5):
        """
        使用多个文本 prompt 进行预测，最后用 NMS 合并
        
        Args:
            prompts: 文本 prompt 列表
            conf_threshold: 置信度阈值
            nms_iou: NMS IoU 阈值
        
        Returns:
            合并后的 masks, boxes, scores
        """
        all_masks = []
        all_boxes = []
        all_scores = []
        
        # 对每个 prompt 进行预测
        for prompt in prompts:
            masks, boxes, scores = self.predict_with_text(prompt, conf_threshold)
            
            if len(masks) > 0:
                all_masks.extend(masks)
                all_boxes.extend(boxes)
                all_scores.extend(scores)
        
        if len(all_masks) == 0:
            return [], [], []
        
        # NMS 合并
        merged_masks, merged_boxes, merged_scores = nms_with_masks(
            all_masks, all_boxes, all_scores, iou_threshold=nms_iou
        )
        
        return merged_masks, merged_boxes, merged_scores
    
    def predict_with_points(self, points, labels):
        """使用点 prompt 进行预测（交互式）"""
        if self.inference_state is None:
            raise ValueError("请先调用 set_image() 设置图像")
        
        output = self.processor.set_point_prompt(
            state=self.inference_state,
            points=points,
            labels=labels
        )
        
        return output["masks"], output["boxes"], output["scores"]
    
    def save_masks(self, masks, output_dir, image_name):
        """保存掩码"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        saved_paths = []
        
        # 保存每个实例的掩码
        for i, mask in enumerate(masks):
            if isinstance(mask, np.ndarray):
                mask_np = mask
            else:
                mask_np = mask.cpu().numpy()
            
            # 确保是 2D
            if mask_np.ndim > 2:
                mask_np = mask_np.squeeze()
            
            mask_uint8 = (mask_np * 255).astype(np.uint8)
            mask_path = output_dir / f"{image_name}_mask_{i:03d}.png"
            cv2.imwrite(str(mask_path), mask_uint8)
            saved_paths.append(mask_path)
        
        # 保存合并掩码（用于可视化）
        if len(masks) > 0:
            # 获取第一个 mask 的形状来初始化 combined
            first_mask = masks[0].cpu().numpy() if hasattr(masks[0], 'cpu') else masks[0]
            if first_mask.ndim > 2:
                first_mask = np.squeeze(first_mask)
            
            combined = np.zeros(first_mask.shape, dtype=np.uint8)
            
            for i, mask in enumerate(masks):
                mask_np = mask.cpu().numpy() if hasattr(mask, 'cpu') else mask
                if mask_np.ndim > 2:
                    mask_np = np.squeeze(mask_np)
                
                # 确保维度匹配
                if mask_np.shape == combined.shape:
                    combined[mask_np > 0.5] = i + 1
            
            combined_path = output_dir / f"{image_name}_masks_combined.png"
            cv2.imwrite(str(combined_path), combined)
            saved_paths.append(combined_path)
        
        return saved_paths
    
    def visualize(self, masks, boxes, scores, output_dir, image_name):
        """可视化结果"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        vis_image = self.current_image.copy()
        
        # 绘制掩码和边界框
        colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
        
        for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
            color = colors[i % len(colors)]
            
            # 掩码覆盖
            mask_np = mask.cpu().numpy() if hasattr(mask, 'cpu') else mask
            if mask_np.ndim > 2:
                mask_np = np.squeeze(mask_np)
            
            # 确保 mask 是 2D 且尺寸与图像匹配
            if mask_np.ndim != 2:
                continue
            
            overlay = vis_image.copy()
            # 确保 mask 尺寸与图像匹配
            if mask_np.shape[:2] != vis_image.shape[:2]:
                mask_np = cv2.resize(mask_np.astype(np.float32), 
                                     (vis_image.shape[1], vis_image.shape[0])) > 0.5
            
            overlay[mask_np > 0.5] = color
            vis_image = cv2.addWeighted(vis_image, 0.7, overlay, 0.3, 0)
            
            # 边界框
            box_np = box.cpu().numpy() if hasattr(box, 'cpu') else box
            x1, y1, x2, y2 = map(int, box_np[:4])
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            # 置信度标签
            score_val = float(score.cpu() if hasattr(score, 'cpu') else score)
            label = f"pinecone {score_val:.2f}"
            cv2.putText(vis_image, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # 保存
        vis_path = output_dir / f"{image_name}_vis.jpg"
        cv2.imwrite(str(vis_path), vis_image)
        
        return vis_path


def get_image_files(source_path):
    """获取所有图像文件"""
    source = Path(source_path)
    extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    files = []
    for ext in extensions:
        files.extend(source.glob(f"*{ext}"))
        files.extend(source.glob(f"*{ext.upper()}"))
    
    return sorted(files)


def run_auto_annotate(args):
    """自动标注模式 - 支持多 prompt + NMS"""
    
    print("=" * 60)
    print("SAM3 自动标注工具 (多 Prompt + NMS)")
    print("=" * 60)
    print(f"图像目录: {args.source}")
    print(f"输出目录: {args.output}")
    print(f"文本 Prompts ({len(args.prompts)} 个):")
    for p in args.prompts:
        print(f"  - {p}")
    print(f"置信度阈值: {args.conf}")
    print(f"NMS IoU 阈值: {args.nms_iou}")
    print("=" * 60)
    
    # 初始化标注器
    annotator = SAM3Annotator()
    
    # 获取图像列表
    image_files = get_image_files(args.source)
    print(f"\n找到 {len(image_files)} 张图像")
    
    total_masks = 0
    
    for i, img_path in enumerate(image_files):
        print(f"\n[{i+1}/{len(image_files)}] 处理: {img_path.name}")
        
        # 设置图像
        annotator.set_image(img_path)
        
        # 使用多个 prompt 预测 + NMS 合并
        masks, boxes, scores = annotator.predict_with_multi_prompts(
            args.prompts, 
            conf_threshold=args.conf,
            nms_iou=args.nms_iou
        )
        
        num_masks = len(masks)
        total_masks += num_masks
        print(f"   检测到 {num_masks} 个目标 (NMS 合并后)")
        
        if num_masks > 0:
            # 保存掩码
            saved = annotator.save_masks(masks, args.output, img_path.stem)
            print(f"   已保存 {len(saved)} 个掩码文件")
            
            # 可视化
            if args.save_vis:
                vis_path = annotator.visualize(masks, boxes, scores, args.vis_output, img_path.stem)
                print(f"   可视化: {vis_path}")
    
    print("\n" + "=" * 60)
    print("标注完成！")
    print(f"处理图像: {len(image_files)}")
    print(f"总计检测: {total_masks} 个目标")
    print(f"掩码保存至: {args.output}")
    if args.save_vis:
        print(f"可视化保存至: {args.vis_output}")
    print("=" * 60)


def run_interactive_annotate(args):
    """交互式标注模式"""
    
    print("=" * 60)
    print("SAM3 交互式标注工具")
    print("=" * 60)
    print("操作说明:")
    print("  - 左键点击: 添加正样本点（目标区域）")
    print("  - 右键点击: 添加负样本点（背景区域）")
    print("  - T: 使用文本 prompt 预测")
    print("  - S: 保存当前掩码")
    print("  - C: 清除当前标注")
    print("  - N: 下一张图像")
    print("  - Q/ESC: 退出")
    print("=" * 60)
    
    annotator = SAM3Annotator()
    image_files = get_image_files(args.source)
    
    print(f"\n找到 {len(image_files)} 张图像")
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for i, img_path in enumerate(image_files):
        print(f"\n[{i+1}/{len(image_files)}] 标注: {img_path.name}")
        
        annotator.set_image(img_path)
        
        window_name = f"SAM3 - {img_path.name}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        positive_points = []
        negative_points = []
        current_masks = []
        saved_masks = []
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal current_masks
            
            if event == cv2.EVENT_LBUTTONDOWN:
                positive_points.append([x, y])
                print(f"   添加正样本点: ({x}, {y})")
                update_display()
                
            elif event == cv2.EVENT_RBUTTONDOWN:
                negative_points.append([x, y])
                print(f"   添加负样本点: ({x}, {y})")
                update_display()
        
        def update_display():
            nonlocal current_masks
            
            display = annotator.current_image.copy()
            
            # 绘制已保存的掩码
            for mask in saved_masks:
                mask_np = mask.cpu().numpy() if hasattr(mask, 'cpu') else mask
                if mask_np.ndim > 2:
                    mask_np = mask_np.squeeze()
                overlay = display.copy()
                overlay[mask_np > 0.5] = [0, 255, 255]
                display = cv2.addWeighted(display, 0.7, overlay, 0.3, 0)
            
            # 绘制当前掩码
            for mask in current_masks:
                mask_np = mask.cpu().numpy() if hasattr(mask, 'cpu') else mask
                if mask_np.ndim > 2:
                    mask_np = mask_np.squeeze()
                overlay = display.copy()
                overlay[mask_np > 0.5] = [0, 255, 0]
                display = cv2.addWeighted(display, 0.6, overlay, 0.4, 0)
            
            # 绘制点
            for px, py in positive_points:
                cv2.circle(display, (px, py), 5, (0, 255, 0), -1)
                cv2.circle(display, (px, py), 5, (255, 255, 255), 2)
            for px, py in negative_points:
                cv2.circle(display, (px, py), 5, (0, 0, 255), -1)
                cv2.circle(display, (px, py), 5, (255, 255, 255), 2)
            
            # 说明
            cv2.putText(display, "L:+point R:-point T:text S:save C:clear N:next Q:quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow(window_name, display)
        
        cv2.setMouseCallback(window_name, mouse_callback)
        update_display()
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('t') or key == ord('T'):
                # 多文本 prompt 预测 + NMS
                masks, boxes, scores = annotator.predict_with_multi_prompts(
                    args.prompts, args.conf, args.nms_iou
                )
                current_masks = list(masks)
                print(f"   文本预测 ({len(args.prompts)} prompts): {len(current_masks)} 个目标 (NMS 后)")
                update_display()
            
            elif key == ord('s') or key == ord('S'):
                # 保存当前掩码
                saved_masks.extend(current_masks)
                print(f"   已保存 {len(current_masks)} 个掩码，总计 {len(saved_masks)}")
                current_masks = []
                positive_points = []
                negative_points = []
                update_display()
            
            elif key == ord('c') or key == ord('C'):
                # 清除
                current_masks = []
                positive_points = []
                negative_points = []
                update_display()
                print("   已清除当前标注")
            
            elif key == ord('n') or key == ord('N'):
                # 保存并下一张
                if saved_masks:
                    annotator.save_masks(saved_masks, args.output, img_path.stem)
                    print(f"   已保存 {len(saved_masks)} 个掩码")
                cv2.destroyWindow(window_name)
                break
            
            elif key == ord('q') or key == ord('Q') or key == 27:
                if saved_masks:
                    annotator.save_masks(saved_masks, args.output, img_path.stem)
                cv2.destroyAllWindows()
                return
    
    print("\n标注完成！")


def main():
    args = parse_args()
    
    if args.interactive:
        run_interactive_annotate(args)
    else:
        run_auto_annotate(args)


if __name__ == "__main__":
    main()
