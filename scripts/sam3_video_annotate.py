#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAM3 视频标注工具 - 支持视频目标跟踪与标注

功能：
1. 在第一帧使用文本/框选标注目标
2. SAM3 自动跟踪后续所有帧
3. 输出带标注的视频和 YOLO 格式标签

使用方法：
  # 文本提示标注视频
  python scripts/sam3_video_annotate.py \
    --video ./videos/test.mp4 \
    --prompts "pine cone" \
    --output ./output

  # 交互式框选（在第一帧选择目标）
  python scripts/sam3_video_annotate.py \
    --video ./videos/test.mp4 \
    --interactive \
    --output ./output

作者: Auto-generated
日期: 2026-01-27
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import json


def parse_args():
    parser = argparse.ArgumentParser(
        description="SAM3 视频标注工具",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument("--video", type=str, required=True,
                        help="输入视频路径")
    parser.add_argument("--output", type=str, default="./runs/video_annotate",
                        help="输出目录")
    parser.add_argument("--prompts", type=str, nargs="+", default=["pine cone"],
                        help="文本提示词")
    parser.add_argument("--interactive", action="store_true",
                        help="交互式模式（在第一帧框选目标）")
    parser.add_argument("--conf", type=float, default=0.3,
                        help="置信度阈值")
    parser.add_argument("--save-video", action="store_true", default=True,
                        help="保存标注视频")
    parser.add_argument("--save-frames", action="store_true",
                        help="保存每帧图像和标签")
    parser.add_argument("--fps", type=int, default=None,
                        help="输出视频帧率（默认与原视频相同）")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="最大处理帧数（用于测试）")
    
    return parser.parse_args()


class SAM3VideoAnnotator:
    """SAM3 视频标注器"""
    
    def __init__(self):
        """初始化 SAM3 模型"""
        self.video_predictor = None
        self.image_processor = None
        self.use_video_model = False
        
        # 尝试加载视频模型
        try:
            from sam3.model_builder import build_sam3_video_predictor
            
            print("正在加载 SAM3 视频模型...")
            self.video_predictor = build_sam3_video_predictor()
            self.use_video_model = True
            print("SAM3 视频模型加载完成")
            
        except (ImportError, Exception) as e:
            print(f"SAM3 视频模型加载失败: {e}")
            print("尝试使用图像模型逐帧处理...")
            
            try:
                from sam3.model_builder import build_sam3_image_model
                from sam3.model.sam3_image_processor import Sam3Processor
                
                model = build_sam3_image_model()
                self.image_processor = Sam3Processor(model)
                self.use_video_model = False
                print("SAM3 图像模型加载完成（逐帧模式）")
                
            except ImportError:
                print("=" * 60)
                print("错误: 未安装 SAM3")
                print()
                print("请按以下步骤安装:")
                print("  conda create -n sam3 python=3.12")
                print("  conda activate sam3")
                print("  pip install torch==2.7.0 torchvision --index-url https://download.pytorch.org/whl/cu126")
                print("  git clone https://github.com/facebookresearch/sam3.git")
                print("  cd sam3 && pip install -e .")
                print("=" * 60)
                raise
    
    def process_video_with_text(self, video_path, prompts, conf_threshold=0.3, 
                                 max_frames=None, callback=None):
        """
        使用文本提示处理视频
        
        Args:
            video_path: 视频路径
            prompts: 文本提示列表
            conf_threshold: 置信度阈值
            max_frames: 最大帧数
            callback: 每帧处理后的回调函数 callback(frame_idx, frame, masks, boxes)
        
        Returns:
            results: 每帧的检测结果列表
        """
        video_path = str(video_path)
        
        # 获取视频信息
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
        print(f"视频信息: {width}x{height}, {fps:.1f} FPS, {total_frames} 帧")
        
        if max_frames:
            total_frames = min(total_frames, max_frames)
        
        # 使用视频模型
        if self.use_video_model and self.video_predictor:
            return self._process_video_native(video_path, prompts, conf_threshold, 
                                              max_frames, callback, fps, (width, height))
        else:
            # 逐帧处理
            return self._process_video_frame_by_frame(video_path, prompts, conf_threshold,
                                                       max_frames, callback, fps, (width, height))
    
    def _process_video_native(self, video_path, prompts, conf_threshold, 
                               max_frames, callback, fps, size):
        """使用 SAM3 原生视频模型处理"""
        width, height = size
        
        print("使用 SAM3 原生视频模型处理...")
        
        # 启动会话
        response = self.video_predictor.handle_request(
            request=dict(
                type="start_session",
                resource_path=video_path,
            )
        )
        session_id = response["session_id"]
        print(f"  会话已启动: {session_id}")
        
        results = []
        
        # 对每个提示词添加 prompt
        for prompt in prompts:
            print(f"  添加文本提示: {prompt}")
            try:
                response = self.video_predictor.handle_request(
                    request=dict(
                        type="add_prompt",
                        session_id=session_id,
                        frame_index=0,  # 在第一帧添加提示
                        text=prompt,
                    )
                )
                
                # 获取输出
                outputs = response.get("outputs", {})
                
                # 处理每帧的输出
                for frame_idx, frame_output in outputs.items():
                    if max_frames and int(frame_idx) >= max_frames:
                        continue
                    
                    masks = frame_output.get("masks", [])
                    boxes = frame_output.get("boxes", [])
                    scores = frame_output.get("scores", [])
                    
                    # 过滤低置信度
                    filtered_masks = []
                    filtered_boxes = []
                    filtered_scores = []
                    
                    for m, b, s in zip(masks, boxes, scores):
                        score_val = s.item() if hasattr(s, 'item') else float(s)
                        if score_val >= conf_threshold:
                            filtered_masks.append(m)
                            filtered_boxes.append(b)
                            filtered_scores.append(s)
                    
                    result = {
                        "frame_idx": int(frame_idx),
                        "masks": filtered_masks,
                        "boxes": filtered_boxes,
                        "scores": filtered_scores,
                        "width": width,
                        "height": height
                    }
                    
                    # 查找或更新结果
                    existing = next((r for r in results if r["frame_idx"] == int(frame_idx)), None)
                    if existing:
                        existing["masks"].extend(filtered_masks)
                        existing["boxes"].extend(filtered_boxes)
                        existing["scores"].extend(filtered_scores)
                    else:
                        results.append(result)
                        
            except Exception as e:
                print(f"  提示 '{prompt}' 处理失败: {e}")
        
        # 结束会话
        try:
            self.video_predictor.handle_request(
                request=dict(
                    type="end_session",
                    session_id=session_id,
                )
            )
        except:
            pass
        
        # 按帧索引排序
        results.sort(key=lambda x: x["frame_idx"])
        
        print(f"处理完成: {len(results)} 帧")
        return results, fps, size
    
    def _process_video_frame_by_frame(self, video_path, prompts, conf_threshold,
                                       max_frames, callback, fps, size):
        """逐帧处理（使用图像模型）"""
        width, height = size
        
        print("使用逐帧处理模式...")
        
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if max_frames:
            total_frames = min(total_frames, max_frames)
        
        results = []
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret or (max_frames and frame_idx >= max_frames):
                break
            
            # 转换为 PIL Image
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # 使用文本提示检测
            masks, boxes, scores = self._detect_with_prompts(pil_image, prompts, conf_threshold)
            
            result = {
                "frame_idx": frame_idx,
                "masks": masks,
                "boxes": boxes,
                "scores": scores,
                "width": width,
                "height": height
            }
            results.append(result)
            
            if callback:
                callback(frame_idx, frame, masks, boxes, scores)
            
            frame_idx += 1
            if frame_idx % 10 == 0:
                print(f"  处理进度: {frame_idx}/{total_frames} ({frame_idx/total_frames*100:.1f}%)")
        
        cap.release()
        print(f"处理完成: {len(results)} 帧")
        
        return results, fps, size
    
    def _detect_with_prompts(self, pil_image, prompts, conf_threshold):
        """使用多个文本提示检测（图像模型逐帧模式）"""
        if self.image_processor is None:
            return [], [], []
        
        all_masks = []
        all_boxes = []
        all_scores = []
        
        # 设置图像
        state = self.image_processor.set_image(pil_image)
        
        for prompt in prompts:
            try:
                output = self.image_processor.set_text_prompt(
                    state=state,
                    prompt=prompt
                )
                
                masks = output.get("masks", [])
                boxes = output.get("boxes", [])
                scores = output.get("scores", [])
                
                if len(masks) > 0:
                    # 过滤低置信度
                    for i, score in enumerate(scores):
                        score_val = score.item() if hasattr(score, 'item') else float(score)
                        if score_val >= conf_threshold:
                            all_masks.append(masks[i])
                            all_boxes.append(boxes[i])
                            all_scores.append(scores[i])
            except Exception as e:
                pass  # 静默失败，避免大量日志
        
        # 简单 NMS
        if len(all_boxes) > 1:
            all_masks, all_boxes, all_scores = self._simple_nms(
                all_masks, all_boxes, all_scores, iou_threshold=0.5
            )
        
        return all_masks, all_boxes, all_scores
    
    def _simple_nms(self, masks, boxes, scores, iou_threshold=0.5):
        """简单的 NMS 实现"""
        if len(boxes) == 0:
            return [], [], []
        
        # 转换为 numpy
        boxes_np = []
        for box in boxes:
            if hasattr(box, 'cpu'):
                box = box.cpu().numpy()
            boxes_np.append(np.array(box).flatten()[:4])
        
        boxes_np = np.array(boxes_np)
        scores_np = np.array([s.item() if hasattr(s, 'item') else float(s) for s in scores])
        
        # 按分数排序
        indices = np.argsort(scores_np)[::-1]
        
        keep = []
        while len(indices) > 0:
            i = indices[0]
            keep.append(i)
            
            if len(indices) == 1:
                break
            
            # 计算 IoU
            ious = self._compute_iou_batch(boxes_np[i], boxes_np[indices[1:]])
            
            # 保留 IoU 小于阈值的
            mask = ious < iou_threshold
            indices = indices[1:][mask]
        
        return (
            [masks[i] for i in keep],
            [boxes[i] for i in keep],
            [scores[i] for i in keep]
        )
    
    def _compute_iou_batch(self, box, boxes):
        """计算一个框与多个框的 IoU"""
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])
        
        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        
        area1 = (box[2] - box[0]) * (box[3] - box[1])
        area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        
        union = area1 + area2 - inter
        
        return inter / (union + 1e-8)
    
    def process_video_interactive(self, video_path, max_frames=None, callback=None):
        """
        交互式模式：在第一帧框选目标，然后跟踪
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")
        
        # 读取第一帧
        ret, first_frame = cap.read()
        if not ret:
            raise ValueError("无法读取视频第一帧")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"视频信息: {width}x{height}, {fps:.1f} FPS, {total_frames} 帧")
        
        # 交互式选择目标
        print("\n请在弹出窗口中框选目标，按 Enter 确认，按 c 继续添加，按 q 完成选择")
        
        selected_boxes = []
        while True:
            roi = cv2.selectROI("选择目标 (Enter确认, c继续添加, q完成)", 
                               first_frame, fromCenter=False, showCrosshair=True)
            
            if roi[2] > 0 and roi[3] > 0:  # 有效选择
                x, y, w, h = roi
                box = [x, y, x + w, y + h]
                selected_boxes.append(box)
                print(f"  已选择目标 {len(selected_boxes)}: {box}")
                
                # 在图像上绘制已选框
                cv2.rectangle(first_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            key = cv2.waitKey(0) & 0xFF
            if key == ord('q') or key == 27:  # q 或 ESC
                break
            elif key == ord('c'):
                continue
            else:
                break
        
        cv2.destroyAllWindows()
        
        if not selected_boxes:
            print("未选择任何目标")
            cap.release()
            return [], fps, (width, height)
        
        print(f"共选择 {len(selected_boxes)} 个目标")
        
        # 处理所有帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        if max_frames:
            total_frames = min(total_frames, max_frames)
        
        results = []
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret or (max_frames and frame_idx >= max_frames):
                break
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # 使用框提示检测
            masks, boxes, scores = self._detect_with_boxes(pil_image, selected_boxes)
            
            result = {
                "frame_idx": frame_idx,
                "masks": masks,
                "boxes": boxes,
                "scores": scores,
                "width": width,
                "height": height
            }
            results.append(result)
            
            if callback:
                callback(frame_idx, frame, masks, boxes, scores)
            
            frame_idx += 1
            if frame_idx % 10 == 0:
                print(f"  处理进度: {frame_idx}/{total_frames}")
        
        cap.release()
        return results, fps, (width, height)
    
    def _detect_with_boxes(self, pil_image, boxes):
        """使用框提示检测（图像模型）"""
        if self.image_processor is None:
            return [], [], []
        
        all_masks = []
        all_boxes = []
        all_scores = []
        
        state = self.image_processor.set_image(pil_image)
        
        for box in boxes:
            try:
                output = self.image_processor.add_geometric_prompt(
                    box=box,
                    label=True,
                    state=state
                )
                
                masks = output.get("masks", [])
                result_boxes = output.get("boxes", [])
                scores = output.get("scores", [])
                
                if len(masks) > 0:
                    all_masks.append(masks[0])
                    all_boxes.append(result_boxes[0] if len(result_boxes) > 0 else box)
                    all_scores.append(scores[0] if len(scores) > 0 else 1.0)
                    
            except Exception as e:
                print(f"  框检测失败: {e}")
        
        return all_masks, all_boxes, all_scores


def draw_annotations(frame, masks, boxes, scores):
    """在帧上绘制标注"""
    result = frame.copy()
    
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    
    for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
        color = colors[i % len(colors)]
        
        # 绘制掩码
        if mask is not None:
            mask_np = mask.cpu().numpy() if hasattr(mask, 'cpu') else np.array(mask)
            if mask_np.ndim > 2:
                mask_np = np.squeeze(mask_np)
            
            if mask_np.shape[:2] == result.shape[:2]:
                overlay = result.copy()
                overlay[mask_np > 0.5] = color
                result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)
        
        # 绘制边界框
        if box is not None:
            box_np = box.cpu().numpy() if hasattr(box, 'cpu') else np.array(box)
            box_np = box_np.flatten()[:4].astype(int)
            x1, y1, x2, y2 = box_np
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
            
            # 标签
            score_val = score.item() if hasattr(score, 'item') else float(score)
            label = f"#{i+1} {score_val:.2f}"
            cv2.putText(result, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return result


def bbox_to_yolo(box, img_width, img_height, class_id=0):
    """转换为 YOLO 格式"""
    box_np = box.cpu().numpy() if hasattr(box, 'cpu') else np.array(box)
    box_np = box_np.flatten()[:4]
    x1, y1, x2, y2 = box_np
    
    x_center = (x1 + x2) / 2.0 / img_width
    y_center = (y1 + y2) / 2.0 / img_height
    width = (x2 - x1) / img_width
    height = (y2 - y1) / img_height
    
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def save_results(results, output_dir, fps, size, save_video=True, save_frames=False, 
                 video_path=None):
    """保存结果"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    width, height = size
    
    # 保存标注视频
    if save_video and video_path:
        video_out_path = output_dir / "annotated_video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(str(video_out_path), fourcc, fps, (width, height))
        
        cap = cv2.VideoCapture(str(video_path))
        
        for result in results:
            ret, frame = cap.read()
            if not ret:
                break
            
            annotated = draw_annotations(
                frame, 
                result["masks"], 
                result["boxes"], 
                result["scores"]
            )
            video_writer.write(annotated)
        
        cap.release()
        video_writer.release()
        print(f"标注视频已保存: {video_out_path}")
    
    # 保存每帧图像和标签
    if save_frames:
        frames_dir = output_dir / "frames"
        labels_dir = output_dir / "labels"
        frames_dir.mkdir(exist_ok=True)
        labels_dir.mkdir(exist_ok=True)
        
        cap = cv2.VideoCapture(str(video_path))
        
        for result in results:
            frame_idx = result["frame_idx"]
            ret, frame = cap.read()
            if not ret:
                break
            
            # 保存帧图像
            frame_path = frames_dir / f"frame_{frame_idx:06d}.jpg"
            cv2.imwrite(str(frame_path), frame)
            
            # 保存 YOLO 标签
            label_path = labels_dir / f"frame_{frame_idx:06d}.txt"
            labels = []
            for box in result["boxes"]:
                label = bbox_to_yolo(box, width, height)
                labels.append(label)
            
            with open(label_path, 'w') as f:
                f.write("\n".join(labels))
        
        cap.release()
        print(f"帧图像已保存: {frames_dir}")
        print(f"标签已保存: {labels_dir}")
    
    # 保存统计信息
    stats = {
        "total_frames": len(results),
        "fps": fps,
        "size": list(size),
        "detections_per_frame": [len(r["boxes"]) for r in results],
        "total_detections": sum(len(r["boxes"]) for r in results),
        "avg_detections": sum(len(r["boxes"]) for r in results) / len(results) if results else 0
    }
    
    stats_path = output_dir / "statistics.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"统计信息已保存: {stats_path}")
    print(f"  - 总帧数: {stats['total_frames']}")
    print(f"  - 总检测数: {stats['total_detections']}")
    print(f"  - 平均每帧: {stats['avg_detections']:.1f}")


def main():
    args = parse_args()
    
    # 初始化标注器
    annotator = SAM3VideoAnnotator()
    
    # 处理视频
    if args.interactive:
        results, fps, size = annotator.process_video_interactive(
            args.video,
            max_frames=args.max_frames
        )
    else:
        results, fps, size = annotator.process_video_with_text(
            args.video,
            args.prompts,
            conf_threshold=args.conf,
            max_frames=args.max_frames
        )
    
    # 保存结果
    if args.fps:
        fps = args.fps
    
    save_results(
        results,
        args.output,
        fps,
        size,
        save_video=args.save_video,
        save_frames=args.save_frames,
        video_path=args.video
    )
    
    print("\n视频标注完成！")


if __name__ == "__main__":
    main()
