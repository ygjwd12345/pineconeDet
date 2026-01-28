#!/usr/bin/env python3
"""
T-Rex 自动检测模块

提供 TRexDetector 类，可作为模块导入使用，也可作为命令行工具运行。

模块使用:
    from scripts.trex_auto_detect import TRexDetector
    
    # 创建检测器（使用默认模板）
    detector = TRexDetector()
    
    # 或指定模板
    detector = TRexDetector(template_name="pine_v1")
    
    # 检测单张图片（PIL Image）
    result = detector.detect(image)
    print(f"检测到 {result['count']} 个目标")
    
    # 检测图片文件
    result = detector.detect_file("image.jpg")
    
    # 批量检测目录
    results = detector.detect_directory("./images/", output_dir="./results/")
    
    # 检测视频
    stats = detector.detect_video("video.mp4", output_dir="./results/")

命令行用法:
    # 检测单张图片
    python scripts/trex_auto_detect.py --input image.jpg
    
    # 检测目录下所有图片
    python scripts/trex_auto_detect.py --input ./images/
    
    # 检测视频
    python scripts/trex_auto_detect.py --input video.mp4
    
    # 指定模板
    python scripts/trex_auto_detect.py --input image.jpg --template my_template
"""

import argparse
import base64
import json
import time
import sys
from pathlib import Path
from io import BytesIO
from typing import Optional, Tuple, List, Dict, Union

import cv2
import numpy as np
import requests
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


# ==================== 配置 ====================

DEFAULT_API_KEY = "7814689718b4552bd7bf7f3ce8a1939c"
API_CREATE_URL = "https://api.deepdataspace.com/v2/task/trex/detection"
API_STATUS_URL = "https://api.deepdataspace.com/v2/task_status/{}"

DEFAULT_TEMPLATE_DIR = Path("./templates")
DEFAULT_TEMPLATE_FILE = DEFAULT_TEMPLATE_DIR / "default_template.json"

SUPPORTED_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
SUPPORTED_VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}


# ==================== TRexDetector 类 ====================

class TRexDetector:
    """
    T-Rex 目标检测器
    
    使用 T-Rex 2.0 API 进行基于视觉提示的目标检测。
    
    Attributes:
        template: 模板数据（包含参考图和框选区域）
        conf_threshold: 置信度阈值
        api_key: API 密钥
    
    Examples:
        # 使用默认模板
        detector = TRexDetector()
        result = detector.detect(image)
        
        # 指定模板
        detector = TRexDetector(template_name="my_template")
        
        # 自定义模板（不从文件加载）
        detector = TRexDetector(
            template_image=ref_image,
            template_bbox=[100, 100, 200, 200]
        )
    """
    
    def __init__(
        self,
        template_name: Optional[str] = None,
        template_image: Optional[Image.Image] = None,
        template_bbox: Optional[List[int]] = None,
        conf_threshold: float = 0.3,
        api_key: Optional[str] = None,
        template_dir: Optional[Path] = None
    ):
        """
        初始化检测器
        
        Args:
            template_name: 模板名称（从模板目录加载）
            template_image: 模板参考图像（直接提供，优先级高于 template_name）
            template_bbox: 模板框选区域 [x1, y1, x2, y2]
            conf_threshold: 置信度阈值，默认 0.3
            api_key: API 密钥，默认使用内置密钥
            template_dir: 模板目录，默认 ./templates
        """
        self.conf_threshold = conf_threshold
        self.api_key = api_key or DEFAULT_API_KEY
        self.template_dir = Path(template_dir) if template_dir else DEFAULT_TEMPLATE_DIR
        
        # 加载模板
        if template_image is not None and template_bbox is not None:
            # 直接使用提供的模板
            self.template = {
                "name": "custom",
                "image": template_image,
                "bbox": template_bbox
            }
        else:
            # 从文件加载模板
            name = template_name or self._get_default_template_name()
            if not name:
                raise ValueError("没有找到默认模板，请指定 template_name 或提供 template_image 和 template_bbox")
            
            self.template = self._load_template(name)
            if not self.template:
                raise ValueError(f"无法加载模板: {name}")
        
        # 预计算模板图像的 base64
        self._template_b64 = self._image_to_base64(self.template["image"])
    
    def _get_default_template_name(self) -> str:
        """获取默认模板名称"""
        default_file = self.template_dir / "default_template.json"
        try:
            if default_file.exists():
                with open(default_file, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                return config.get("default_template", "")
        except:
            pass
        return ""
    
    def _load_template(self, name: str) -> Optional[Dict]:
        """加载模板"""
        try:
            template_path = self.template_dir / f"{name}.json"
            
            if not template_path.exists():
                return None
            
            with open(template_path, 'r', encoding='utf-8') as f:
                template_data = json.load(f)
            
            image_path = Path(template_data["image_path"])
            if image_path.exists():
                image = Image.open(image_path).convert("RGB")
            else:
                return None
            
            return {
                "name": template_data["name"],
                "description": template_data.get("description", ""),
                "image": image,
                "bbox": template_data["bbox"],
                "image_size": template_data.get("image_size", list(image.size)),
            }
        except Exception as e:
            print(f"加载模板失败: {e}")
            return None
    
    @staticmethod
    def _image_to_base64(image: Image.Image, format: str = "PNG") -> str:
        """将 PIL Image 转换为 Base64 字符串"""
        buffer = BytesIO()
        image.save(buffer, format=format)
        img_bytes = buffer.getvalue()
        b64_string = base64.b64encode(img_bytes).decode('utf-8')
        return f"data:image/{format.lower()};base64,{b64_string}"
    
    def _create_task(self, image_b64: str) -> dict:
        """创建检测任务"""
        payload = {
            "model": "T-Rex-2.0",
            "image": image_b64,
            "targets": ["bbox"],
            "prompt": {
                "type": "visual_images",
                "visual_images": [
                    {
                        "image": self._template_b64,
                        "interactions": [
                            {
                                "type": "rect",
                                "rect": self.template["bbox"]
                            }
                        ]
                    }
                ]
            }
        }
        
        headers = {
            "Token": self.api_key,
            "Content-Type": "application/json"
        }
        
        try:
            response = requests.post(API_CREATE_URL, json=payload, headers=headers, timeout=60)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
            return {"code": -1, "message": f"HTTP 错误: {e}"}
        except Exception as e:
            return {"code": -1, "message": f"请求错误: {e}"}
    
    def _poll_status(self, uuid: str, max_retries: int = 120, interval: float = 1.0) -> dict:
        """轮询任务状态"""
        headers = {"Token": self.api_key}
        url = API_STATUS_URL.format(uuid)
        
        for _ in range(max_retries):
            try:
                response = requests.get(url, headers=headers, timeout=10)
                result = response.json()
                
                if result.get("code") == 0:
                    data = result.get("data", {})
                    status = data.get("status", "")
                    
                    if status == "success":
                        return {"success": True, "data": data}
                    elif status == "failed":
                        return {"success": False, "error": "任务失败"}
                
                time.sleep(interval)
            except Exception:
                time.sleep(interval)
        
        return {"success": False, "error": "轮询超时"}
    
    def detect(self, image: Union[Image.Image, np.ndarray, str, Path]) -> Dict:
        """
        检测图像中的目标
        
        Args:
            image: 输入图像，支持以下类型：
                - PIL.Image.Image
                - numpy.ndarray (BGR 或 RGB)
                - str 或 Path (图片文件路径)
        
        Returns:
            dict: 检测结果
                - success: bool, 是否成功
                - count: int, 检测到的目标数量
                - bboxes: List[Dict], 边界框列表，每个包含 'bbox' 和 'score'
                - error: str, 错误信息（如果失败）
        
        Examples:
            result = detector.detect(image)
            if result['success']:
                print(f"检测到 {result['count']} 个目标")
                for item in result['bboxes']:
                    print(f"  bbox: {item['bbox']}, score: {item['score']:.2f}")
        """
        # 统一转换为 PIL Image
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 3:
                # 假设是 BGR，转换为 RGB
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
        
        # 转换为 base64
        image_b64 = self._image_to_base64(image)
        
        # 创建任务
        create_response = self._create_task(image_b64)
        
        if create_response.get("code") != 0:
            return {"success": False, "error": create_response.get("message", "创建任务失败")}
        
        uuid = create_response.get("data", {}).get("task_uuid")
        if not uuid:
            uuid = create_response.get("data", {}).get("uuid")
        if not uuid:
            return {"success": False, "error": "未获取到任务 UUID"}
        
        # 轮询结果
        result = self._poll_status(uuid)
        
        if not result["success"]:
            return result
        
        # 解析检测结果
        result_content = result["data"].get("result", {})
        objects = result_content.get("objects", [])
        
        # 过滤置信度
        filtered_objects = [obj for obj in objects if obj.get("score", 0) >= self.conf_threshold]
        
        # 提取边界框
        bboxes = []
        for obj in filtered_objects:
            bbox_data = obj.get("bbox", [])
            if len(bbox_data) >= 4:
                bboxes.append({
                    "bbox": [int(bbox_data[0]), int(bbox_data[1]), int(bbox_data[2]), int(bbox_data[3])],
                    "score": obj.get("score", 0)
                })
        
        return {
            "success": True,
            "count": len(bboxes),
            "bboxes": bboxes,
            "objects": filtered_objects
        }
    
    def detect_file(
        self,
        image_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        save_vis: bool = True,
        save_labels: bool = True
    ) -> Dict:
        """
        检测图片文件并可选保存结果
        
        Args:
            image_path: 图片文件路径
            output_dir: 输出目录（可选）
            save_vis: 是否保存可视化结果
            save_labels: 是否保存 YOLO 格式标注
        
        Returns:
            dict: 检测结果（同 detect 方法）
        """
        image_path = Path(image_path)
        
        # 加载图片
        image = Image.open(image_path).convert("RGB")
        image_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # 检测
        result = self.detect(image)
        
        # 保存结果
        if result["success"] and output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            h, w = image_np.shape[:2]
            stem = image_path.stem
            
            if save_vis:
                vis_image = self.draw_detections(image_np, result["bboxes"])
                vis_path = output_dir / "images" / f"{stem}.jpg"
                vis_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(vis_path), vis_image)
            
            if save_labels:
                labels_path = output_dir / "labels" / f"{stem}.txt"
                labels_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(labels_path, 'w') as f:
                    for item in result["bboxes"]:
                        line = self.bbox_to_yolo(item["bbox"], w, h)
                        f.write(line + "\n")
        
        return result
    
    def detect_directory(
        self,
        input_dir: Union[str, Path],
        output_dir: Union[str, Path] = "./runs/auto_detect",
        save_vis: bool = True,
        save_labels: bool = True,
        verbose: bool = True
    ) -> Dict:
        """
        批量检测目录下的所有图片
        
        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            save_vis: 是否保存可视化结果
            save_labels: 是否保存 YOLO 格式标注
            verbose: 是否输出详细信息
        
        Returns:
            dict: 批量检测结果统计
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取所有图片
        image_files = []
        for ext in SUPPORTED_IMAGE_EXTS:
            image_files.extend(input_dir.glob(f"*{ext}"))
            image_files.extend(input_dir.glob(f"*{ext.upper()}"))
        
        if not image_files:
            return {"success": False, "error": f"目录 {input_dir} 下没有找到图片"}
        
        if verbose:
            print(f"找到 {len(image_files)} 张图片")
        
        # 处理
        results = []
        total_count = 0
        success_count = 0
        
        for img_path in tqdm(sorted(image_files), desc="处理图片", disable=not verbose):
            result = self.detect_file(img_path, output_dir, save_vis, save_labels)
            results.append({"file": img_path.name, **result})
            
            if result["success"]:
                success_count += 1
                total_count += result.get("count", 0)
        
        # 保存汇总
        summary_path = output_dir / "summary.csv"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("filename,count,success\n")
            for r in results:
                count = r.get("count", 0) if r.get("success") else -1
                f.write(f"{r['file']},{count},{r.get('success', False)}\n")
        
        # 保存 classes.txt
        classes_path = output_dir / "classes.txt"
        with open(classes_path, 'w') as f:
            f.write("object\n")
        
        if verbose:
            print(f"\n处理完成:")
            print(f"  - 成功: {success_count}/{len(image_files)}")
            print(f"  - 总检测数: {total_count}")
            print(f"  - 结果目录: {output_dir}")
        
        return {
            "success": True,
            "total": len(image_files),
            "success_count": success_count,
            "total_detections": total_count,
            "results": results
        }
    
    def detect_video(
        self,
        video_path: Union[str, Path],
        output_dir: Union[str, Path] = "./runs/auto_detect",
        frame_interval: int = 1,
        save_video: bool = True,
        save_frames: bool = True,
        verbose: bool = True
    ) -> Dict:
        """
        检测视频中的目标
        
        Args:
            video_path: 视频文件路径
            output_dir: 输出目录
            frame_interval: 帧间隔（每隔多少帧处理一次）
            save_video: 是否保存标注后的视频
            save_frames: 是否保存关键帧
            verbose: 是否输出详细信息
        
        Returns:
            dict: 视频处理统计
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            return {"success": False, "error": "无法打开视频"}
        
        # 获取视频信息
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        if verbose:
            print(f"视频信息: {width}x{height}, {fps:.1f}fps, {total_frames} 帧")
        
        # 创建输出
        frames_dir = output_dir / "frames"
        if save_frames:
            frames_dir.mkdir(parents=True, exist_ok=True)
        
        out_video = None
        if save_video:
            out_video_path = output_dir / f"{video_path.stem}_detected.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_video = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))
        
        # 统计
        stats = {
            "total_frames": 0,
            "processed_frames": 0,
            "total_detections": 0,
            "frame_counts": []
        }
        
        frame_idx = 0
        pbar = tqdm(total=total_frames, desc="处理视频", disable=not verbose)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            stats["total_frames"] += 1
            
            if frame_idx % frame_interval == 0:
                # 转换为 PIL Image
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame_rgb)
                
                # 检测
                result = self.detect(image)
                
                if result["success"]:
                    stats["processed_frames"] += 1
                    count = result["count"]
                    stats["total_detections"] += count
                    stats["frame_counts"].append(count)
                    
                    # 绘制检测结果
                    annotated = self.draw_detections(frame, result["bboxes"])
                    
                    # 保存关键帧
                    if save_frames and count > 0:
                        frame_path = frames_dir / f"frame_{frame_idx:06d}.jpg"
                        cv2.imwrite(str(frame_path), annotated)
                        
                        label_path = frames_dir / f"frame_{frame_idx:06d}.txt"
                        with open(label_path, 'w') as f:
                            for item in result["bboxes"]:
                                line = self.bbox_to_yolo(item["bbox"], width, height)
                                f.write(line + "\n")
                else:
                    annotated = frame
                    stats["frame_counts"].append(0)
                
                if out_video:
                    out_video.write(annotated)
            else:
                if out_video:
                    out_video.write(frame)
            
            frame_idx += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        if out_video:
            out_video.release()
        
        # 保存统计信息
        stats_path = output_dir / "statistics.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump({
                "video": video_path.name,
                "total_frames": stats["total_frames"],
                "processed_frames": stats["processed_frames"],
                "total_detections": stats["total_detections"],
                "avg_per_frame": stats["total_detections"] / max(stats["processed_frames"], 1),
                "frame_interval": frame_interval
            }, f, indent=2, ensure_ascii=False)
        
        if verbose:
            print(f"\n视频处理完成:")
            print(f"  - 总帧数: {stats['total_frames']}")
            print(f"  - 处理帧数: {stats['processed_frames']}")
            print(f"  - 总检测数: {stats['total_detections']}")
            print(f"  - 平均每帧: {stats['total_detections'] / max(stats['processed_frames'], 1):.2f}")
        
        return {"success": True, "stats": stats}
    
    @staticmethod
    def draw_detections(
        image: np.ndarray,
        bboxes: List[Dict],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        """
        在图像上绘制检测结果
        
        Args:
            image: 输入图像 (BGR)
            bboxes: 边界框列表
            color: 绘制颜色 (BGR)
            thickness: 线条粗细
        
        Returns:
            绘制后的图像
        """
        result = image.copy()
        
        for item in bboxes:
            bbox = item["bbox"]
            score = item.get("score", 0)
            
            x1, y1, x2, y2 = bbox
            cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
            
            # 绘制标签
            label = f"{score:.2f}"
            font_scale = 0.5
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.rectangle(result, (x1, y1 - th - 4), (x1 + tw + 4, y1), color, -1)
            cv2.putText(result, label, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1)
        
        # 绘制计数
        count_text = f"Count: {len(bboxes)}"
        cv2.putText(result, count_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return result
    
    @staticmethod
    def bbox_to_yolo(bbox: List[int], img_width: int, img_height: int, class_id: int = 0) -> str:
        """将 bbox 转换为 YOLO 格式"""
        x1, y1, x2, y2 = bbox
        x_center = (x1 + x2) / 2 / img_width
        y_center = (y1 + y2) / 2 / img_height
        width = (x2 - x1) / img_width
        height = (y2 - y1) / img_height
        return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


# ==================== 便捷函数 ====================

def get_default_detector(**kwargs) -> TRexDetector:
    """
    获取使用默认模板的检测器
    
    Returns:
        TRexDetector 实例
    """
    return TRexDetector(**kwargs)


def detect_image(
    image: Union[Image.Image, np.ndarray, str, Path],
    template_name: Optional[str] = None,
    conf_threshold: float = 0.3
) -> Dict:
    """
    便捷函数：检测单张图片
    
    Args:
        image: 输入图像
        template_name: 模板名称（可选，默认使用默认模板）
        conf_threshold: 置信度阈值
    
    Returns:
        检测结果
    """
    detector = TRexDetector(template_name=template_name, conf_threshold=conf_threshold)
    return detector.detect(image)


def detect_batch(
    input_path: Union[str, Path],
    output_dir: Union[str, Path] = "./runs/auto_detect",
    template_name: Optional[str] = None,
    conf_threshold: float = 0.3,
    frame_interval: int = 1,
    verbose: bool = True
) -> Dict:
    """
    便捷函数：批量检测（自动识别图片目录或视频）
    
    Args:
        input_path: 输入路径（图片/目录/视频）
        output_dir: 输出目录
        template_name: 模板名称
        conf_threshold: 置信度阈值
        frame_interval: 视频帧间隔
        verbose: 是否输出详细信息
    
    Returns:
        检测结果
    """
    detector = TRexDetector(template_name=template_name, conf_threshold=conf_threshold)
    
    input_path = Path(input_path)
    
    if input_path.is_dir():
        return detector.detect_directory(input_path, output_dir, verbose=verbose)
    elif input_path.suffix.lower() in SUPPORTED_VIDEO_EXTS:
        return detector.detect_video(input_path, output_dir, frame_interval, verbose=verbose)
    elif input_path.suffix.lower() in SUPPORTED_IMAGE_EXTS:
        return detector.detect_file(input_path, output_dir)
    else:
        return {"success": False, "error": f"不支持的文件格式: {input_path.suffix}"}


def list_templates(template_dir: Optional[Path] = None) -> List[str]:
    """列出所有可用模板"""
    template_dir = template_dir or DEFAULT_TEMPLATE_DIR
    templates = []
    if template_dir.exists():
        for f in template_dir.glob("*.json"):
            if f.name != "default_template.json":
                templates.append(f.stem)
    return sorted(templates)


# ==================== 命令行入口 ====================

def main():
    parser = argparse.ArgumentParser(description="T-Rex 自动检测脚本")
    parser.add_argument("--input", "-i", help="输入图片/视频/目录路径")
    parser.add_argument("--output", "-o", default="./runs/auto_detect", help="输出目录")
    parser.add_argument("--template", "-t", default=None, help="模板名称（默认使用默认模板）")
    parser.add_argument("--conf", "-c", type=float, default=0.3, help="置信度阈值")
    parser.add_argument("--frame-interval", type=int, default=1, help="视频帧间隔")
    parser.add_argument("--list-templates", action="store_true", help="列出所有模板")
    parser.add_argument("--quiet", "-q", action="store_true", help="静默模式")
    
    args = parser.parse_args()
    
    # 列出模板
    if args.list_templates:
        templates = list_templates()
        try:
            default = TRexDetector(conf_threshold=0.3).template.get("name", "")
        except:
            default = ""
        
        print("可用模板:")
        for t in templates:
            mark = " (默认)" if t == default else ""
            print(f"  - {t}{mark}")
        return
    
    # 检查输入
    if not args.input:
        parser.print_help()
        return
    
    # 执行检测
    verbose = not args.quiet
    
    try:
        result = detect_batch(
            args.input,
            args.output,
            args.template,
            args.conf,
            args.frame_interval,
            verbose
        )
        
        if not result["success"]:
            print(f"错误: {result.get('error')}")
            sys.exit(1)
    except ValueError as e:
        print(f"错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
