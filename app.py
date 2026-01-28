#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
T-Rex 2.0 Interactive Counter - 基于视觉提示的目标检测与计数

支持功能：
1. 单图检测 - 在图像上绘制框检测相似目标
2. 批量检测 - 在参考图上标记，批量检测多张图片
3. 模板管理 - 保存/加载参考图和框选区域

作者: Auto-generated
日期: 2026-01-27
"""

import streamlit as st
import requests
import base64
import time
import json
import cv2
import numpy as np
import zipfile
import io
import os
from PIL import Image
from io import BytesIO
from streamlit_drawable_canvas import st_canvas
from pathlib import Path

# ==================== 全局配置 ====================
API_KEY = "7814689718b4552bd7bf7f3ce8a1939c"
API_CREATE_URL = "https://api.deepdataspace.com/v2/task/trex/detection"
API_STATUS_URL = "https://api.deepdataspace.com/v2/task_status/{}"

# 模板配置目录
TEMPLATE_DIR = Path("./templates")
TEMPLATE_DIR.mkdir(exist_ok=True)
DEFAULT_TEMPLATE_FILE = TEMPLATE_DIR / "default_template.json"

# ==================== 页面配置 ====================
st.set_page_config(
    page_title="T-Rex 2.0 Batch Counter",
    page_icon="🦖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== 样式 ====================
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: bold;
        color: #FF6B6B;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .count-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 15px;
        text-align: center;
        color: white;
        margin: 10px 0;
    }
    .count-number {
        font-size: 2.5rem;
        font-weight: bold;
    }
    .result-card {
        border: 1px solid #ddd;
        border-radius: 10px;
        padding: 10px;
        margin: 10px 0;
        background: #f9f9f9;
    }
    .stButton>button {
        background: linear-gradient(135deg, #FF6B6B 0%, #FF8E53 100%);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ==================== 辅助函数 ====================

def image_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """将 PIL Image 转换为 Base64 字符串"""
    buffer = BytesIO()
    image.save(buffer, format=format)
    img_bytes = buffer.getvalue()
    b64_string = base64.b64encode(img_bytes).decode('utf-8')
    return f"data:image/{format.lower()};base64,{b64_string}"


# ==================== 模板管理函数 ====================

def get_template_list() -> list:
    """获取所有模板列表"""
    templates = []
    if TEMPLATE_DIR.exists():
        for f in TEMPLATE_DIR.glob("*.json"):
            templates.append(f.stem)
    return sorted(templates)


def save_template(name: str, image: Image.Image, bbox: list, description: str = "") -> bool:
    """
    保存模板
    
    Args:
        name: 模板名称
        image: 参考图像
        bbox: 框选区域 [x1, y1, x2, y2]
        description: 模板描述
    
    Returns:
        是否保存成功
    """
    try:
        template_path = TEMPLATE_DIR / f"{name}.json"
        image_path = TEMPLATE_DIR / f"{name}.png"
        
        # 保存参考图像
        image.save(image_path, "PNG")
        
        # 保存模板配置
        template_data = {
            "name": name,
            "description": description,
            "bbox": bbox,
            "image_path": str(image_path),
            "image_size": list(image.size),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open(template_path, 'w', encoding='utf-8') as f:
            json.dump(template_data, f, indent=2, ensure_ascii=False)
        
        return True
    except Exception as e:
        print(f"保存模板失败: {e}")
        return False


def load_template(name: str) -> dict:
    """
    加载模板
    
    Args:
        name: 模板名称
    
    Returns:
        模板数据 {"image": PIL.Image, "bbox": list, "description": str}
    """
    try:
        template_path = TEMPLATE_DIR / f"{name}.json"
        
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
            "created_at": template_data.get("created_at", "")
        }
    except Exception as e:
        print(f"加载模板失败: {e}")
        return None


def delete_template(name: str) -> bool:
    """删除模板"""
    try:
        template_path = TEMPLATE_DIR / f"{name}.json"
        image_path = TEMPLATE_DIR / f"{name}.png"
        
        if template_path.exists():
            template_path.unlink()
        if image_path.exists():
            image_path.unlink()
        
        return True
    except Exception as e:
        print(f"删除模板失败: {e}")
        return False


def set_default_template(name: str) -> bool:
    """设置默认模板"""
    try:
        config = {"default_template": name}
        with open(DEFAULT_TEMPLATE_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f)
        return True
    except:
        return False


def get_default_template() -> str:
    """获取默认模板名称"""
    try:
        if DEFAULT_TEMPLATE_FILE.exists():
            with open(DEFAULT_TEMPLATE_FILE, 'r', encoding='utf-8') as f:
                config = json.load(f)
            return config.get("default_template", "")
    except:
        pass
    return ""


def create_detection_task(image_b64: str, prompt_image_b64: str, bbox: list, model: str = "T-Rex-2.0") -> dict:
    """
    创建 T-Rex 检测任务
    
    Args:
        image_b64: 待检测图像的 Base64 编码
        prompt_image_b64: 视觉提示来源图像的 Base64 编码
        bbox: 边界框 [xmin, ymin, xmax, ymax]
        model: 模型名称
    
    Returns:
        API 响应
    """
    payload = {
        "model": model,
        "image": image_b64,
        "targets": ["bbox"],
        "prompt": {
            "type": "visual_images",
            "visual_images": [
                {
                    "image": prompt_image_b64,
                    "interactions": [
                        {
                            "type": "rect",
                            "rect": bbox
                        }
                    ]
                }
            ]
        }
    }
    
    headers = {
        "Token": API_KEY,
        "Content-Type": "application/json"
    }
    
    try:
        response = requests.post(API_CREATE_URL, json=payload, headers=headers, timeout=60)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as e:
        return {"code": -1, "message": f"HTTP 错误: {e}", "response": response.text}
    except Exception as e:
        return {"code": -1, "message": f"请求错误: {e}"}


def poll_task_status(uuid: str, max_retries: int = 120, interval: float = 1.0) -> dict:
    """轮询任务状态"""
    headers = {"Token": API_KEY}
    url = API_STATUS_URL.format(uuid)
    
    for i in range(max_retries):
        try:
            response = requests.get(url, headers=headers, timeout=10)
            result = response.json()
            
            if result.get("code") == 0:
                data = result.get("data", {})
                status = data.get("status")
                
                if status == "success":
                    return {"success": True, "data": data}
                elif status == "failed":
                    return {"success": False, "error": "任务处理失败"}
            
            time.sleep(interval)
        except Exception as e:
            time.sleep(interval)
    
    return {"success": False, "error": "任务超时"}


def draw_detections(image: np.ndarray, objects: list, conf_threshold: float = 0.3) -> tuple:
    """在图像上绘制检测结果，返回标注图、计数和过滤后的bbox列表"""
    result = image.copy()
    count = 0
    filtered_bboxes = []  # 存储过滤后的 bbox
    
    for obj in objects:
        score = obj.get("score", 0)
        if score < conf_threshold:
            continue
        
        bbox = obj.get("bbox", [])
        if len(bbox) != 4:
            continue
        
        x1, y1, x2, y2 = map(int, bbox)
        count += 1
        filtered_bboxes.append({
            "bbox": [x1, y1, x2, y2],
            "score": score
        })
        
        color = (0, 0, 255)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        
        label = f"#{count} {score:.2f}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(result, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        cv2.putText(result, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    return result, count, filtered_bboxes


def bbox_to_yolo(bbox: list, img_width: int, img_height: int, class_id: int = 0) -> str:
    """
    将 [x1, y1, x2, y2] 转换为 YOLO 格式
    YOLO 格式: class_id x_center y_center width height (归一化)
    """
    x1, y1, x2, y2 = bbox
    
    x_center = (x1 + x2) / 2.0 / img_width
    y_center = (y1 + y2) / 2.0 / img_height
    width = (x2 - x1) / img_width
    height = (y2 - y1) / img_height
    
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def generate_yolo_labels(bboxes: list, img_width: int, img_height: int, class_id: int = 0) -> str:
    """生成 YOLO 格式的标签文件内容"""
    lines = []
    for item in bboxes:
        bbox = item["bbox"]
        line = bbox_to_yolo(bbox, img_width, img_height, class_id)
        lines.append(line)
    return "\n".join(lines)


def extract_rect_from_canvas(canvas_result, scale_x: float, scale_y: float) -> list:
    """从 canvas 结果中提取矩形坐标"""
    if canvas_result.json_data is None:
        return None
    
    objects = canvas_result.json_data.get("objects", [])
    
    for obj in reversed(objects):
        if obj.get("type") == "rect":
            left = obj.get("left", 0)
            top = obj.get("top", 0)
            width = obj.get("width", 0)
            height = obj.get("height", 0)
            
            xmin = int(left * scale_x)
            ymin = int(top * scale_y)
            xmax = int((left + width) * scale_x)
            ymax = int((top + height) * scale_y)
            
            return [xmin, ymin, xmax, ymax]
    
    return None


def process_single_image(image: Image.Image, prompt_image_b64: str, bbox: list, 
                         conf_threshold: float, model: str) -> dict:
    """处理单张图片"""
    image_b64 = image_to_base64(image, "PNG")
    img_width, img_height = image.size
    
    # 创建任务
    create_response = create_detection_task(image_b64, prompt_image_b64, bbox, model)
    
    if create_response.get("code") != 0:
        return {"success": False, "error": create_response.get("message", "创建任务失败")}
    
    uuid = create_response.get("data", {}).get("task_uuid")
    if not uuid:
        uuid = create_response.get("data", {}).get("uuid")
    if not uuid:
        return {"success": False, "error": "未获取到任务 UUID"}
    
    # 轮询结果
    result = poll_task_status(uuid)
    
    if not result["success"]:
        return result
    
    # 获取检测结果
    result_content = result["data"].get("result", {})
    objects = result_content.get("objects", [])
    
    # 绘制检测结果
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    annotated_img, count, filtered_bboxes = draw_detections(img_cv, objects, conf_threshold)
    annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    
    # 生成 YOLO 格式标注
    yolo_labels = generate_yolo_labels(filtered_bboxes, img_width, img_height)
    
    return {
        "success": True,
        "count": count,
        "objects": objects,
        "bboxes": filtered_bboxes,
        "annotated_image": annotated_rgb,
        "yolo_labels": yolo_labels,
        "img_width": img_width,
        "img_height": img_height
    }


# ==================== 主应用 ====================

def main():
    # 标题
    st.markdown('<p class="main-title">🦖 T-Rex 2.0 Batch Counter</p>', 
                unsafe_allow_html=True)
    st.markdown('<p class="sub-title">在参考图上标记一个目标，批量检测所有图片中的相似目标</p>', 
                unsafe_allow_html=True)
    
    # 侧边栏配置
    with st.sidebar:
        st.header("⚙️ 配置")
        
        mode = st.radio(
            "检测模式",
            ["单图检测", "批量检测"],
            help="单图：上传一张图并在上面标记；批量：在参考图上标记，应用到多张图"
        )
        
        st.markdown("---")
        
        conf_threshold = st.slider(
            "置信度阈值",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05
        )
        
        model_choice = st.selectbox(
            "模型选择",
            ["T-Rex-2.0"]
        )
        
        max_canvas_width = st.slider(
            "最大画布宽度",
            min_value=400,
            max_value=1200,
            value=700,
            step=50,
            help="画布会根据图像自适应，但不超过此宽度"
        )
        
        stroke_width = st.slider("画笔粗细", 1, 10, 3)
        stroke_color = st.color_picker("画笔颜色", "#00FF00")
        
        st.markdown("---")
        
        # 模板管理
        st.markdown("### 📋 模板管理")
        
        template_list = get_template_list()
        default_template = get_default_template()
        
        # 应用启动时自动加载默认模板
        if "template_initialized" not in st.session_state:
            st.session_state["template_initialized"] = True
            if default_template and default_template in template_list:
                template_data = load_template(default_template)
                if template_data:
                    st.session_state["loaded_template"] = template_data
                    st.session_state["selected_template_name"] = default_template
        
        # 当前加载状态
        loaded = st.session_state.get("loaded_template")
        current_name = st.session_state.get("selected_template_name", "手动标注")
        
        if template_list:
            # 构建选项列表，默认模板加星标
            options = ["✋ 手动标注"]
            for tpl in template_list:
                if tpl == default_template:
                    options.append(f"⭐ {tpl}")
                else:
                    options.append(tpl)
            
            # 确定当前选中项
            if loaded and current_name in template_list:
                if current_name == default_template:
                    current_idx = options.index(f"⭐ {current_name}")
                else:
                    current_idx = options.index(current_name)
            else:
                current_idx = 0
            
            selected = st.selectbox(
                "选择模板",
                options,
                index=current_idx,
                key="tpl_select"
            )
            
            # 解析选择
            if selected == "✋ 手动标注":
                selected_name = None
            elif selected.startswith("⭐ "):
                selected_name = selected[2:]
            else:
                selected_name = selected
            
            # 处理选择变化
            if selected_name:
                # 选择了模板
                if selected_name != current_name or not loaded:
                    template_data = load_template(selected_name)
                    if template_data:
                        st.session_state["loaded_template"] = template_data
                        st.session_state["selected_template_name"] = selected_name
                        if selected_name != current_name:
                            st.rerun()
            else:
                # 选择手动标注
                if loaded:
                    if "loaded_template" in st.session_state:
                        del st.session_state["loaded_template"]
                    st.session_state["selected_template_name"] = "手动标注"
                    st.rerun()
            
            # 显示当前模板信息
            if loaded:
                st.caption(f"📐 区域: {loaded['bbox']}")
                
                # 预览（使用 expander 兼容旧版本 Streamlit）
                with st.expander("👁️ 预览模板"):
                    st.image(loaded["image"], caption=current_name, use_column_width=True)
                    if loaded.get("description"):
                        st.caption(loaded["description"])
                
                # 设为默认按钮
                if current_name != default_template:
                    if st.button("⭐ 设为默认", use_container_width=True):
                        set_default_template(current_name)
                        st.rerun()
            
            # 删除管理（折叠）
            with st.expander("🗑️ 管理模板"):
                del_target = st.selectbox(
                    "选择要删除的模板",
                    [""] + template_list,
                    format_func=lambda x: "选择..." if x == "" else x,
                    key="del_select"
                )
                
                if del_target:
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.caption(f"将删除: {del_target}")
                    with col2:
                        if st.button("🗑️", key="del_btn", help="删除此模板"):
                            delete_template(del_target)
                            if current_name == del_target:
                                if "loaded_template" in st.session_state:
                                    del st.session_state["loaded_template"]
                                st.session_state["selected_template_name"] = "手动标注"
                            st.success(f"已删除 {del_target}")
                            st.rerun()
                
                st.markdown("---")
                if st.button("🗑️ 删除全部模板", use_container_width=True, type="secondary"):
                    st.session_state["confirm_delete_all"] = True
                
                if st.session_state.get("confirm_delete_all"):
                    st.warning("确定删除所有模板？")
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("✅ 确认", use_container_width=True):
                            for tpl in template_list:
                                delete_template(tpl)
                            if "loaded_template" in st.session_state:
                                del st.session_state["loaded_template"]
                            st.session_state["selected_template_name"] = "手动标注"
                            st.session_state["confirm_delete_all"] = False
                            st.rerun()
                    with c2:
                        if st.button("❌ 取消", use_container_width=True):
                            st.session_state["confirm_delete_all"] = False
                            st.rerun()
        else:
            st.info("暂无模板，请先保存一个模板")
        
        st.markdown("---")
        
        # 清空按钮
        st.markdown("### 🗑️ 清空检测结果")
        if st.button("清空检测结果", use_container_width=True, type="secondary"):
            # 只清空检测结果，保留模板配置
            keys_to_clear = ["single_result", "batch_results"]
            for key in keys_to_clear:
                if key in st.session_state:
                    del st.session_state[key]
            st.success("✅ 已清空检测结果")
            st.rerun()
        
        st.caption("💡 清空检测结果不会影响已加载的模板")
        
        st.markdown("---")
        st.markdown("### 📖 使用说明")
        
        if mode == "单图检测":
            st.markdown("""
            1. 上传一张图片
            2. 绘制矩形框标记目标
            3. 点击**开始检测**
            """)
        else:
            st.markdown("""
            1. 上传**参考图**并绘制矩形框
            2. 上传**待检测图片**（支持多选）
            3. 点击**批量检测**
            4. 查看结果并下载
            """)
        
        st.markdown("---")
        st.markdown("### 📦 下载内容说明")
        st.markdown("""
        下载包含：
        - `images/` 可视化结果图
        - `labels/` YOLO 格式标注
        - `summary.csv` 统计汇总
        - `classes.txt` 类别文件
        """)
    
    # ==================== 单图检测模式 ====================
    if mode == "单图检测":
        # 检查是否有加载的模板
        loaded_template = st.session_state.get("loaded_template")
        
        st.subheader("📤 上传图片")
        
        uploaded_file = st.file_uploader(
            "选择图片",
            type=["jpg", "jpeg", "png"],
            key="single_upload"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            orig_width, orig_height = image.size
            
            # 横向并排：左边标记，右边结果
            col1, col2 = st.columns([1, 1])
            
            with col1:
                # 如果有加载的模板，使用模板的参考图和框
                if loaded_template:
                    st.info(f"📋 使用模板: **{loaded_template['name']}**")
                    
                    ref_image = loaded_template["image"]
                    bbox = loaded_template["bbox"]
                    ref_w, ref_h = ref_image.size
                    
                    # 保存到 session state（与批量模式一致）
                    st.session_state["ref_bbox"] = bbox
                    st.session_state["ref_image"] = ref_image
                    st.session_state["ref_image_b64"] = image_to_base64(ref_image, "PNG")
                    
                    # 显示模板参考图（带框）
                    ref_display = ref_image.copy()
                    ref_np = np.array(ref_display)
                    x1, y1, x2, y2 = bbox
                    cv2.rectangle(ref_np, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    
                    st.markdown(f"**📋 模板参考图** ({ref_w}×{ref_h})")
                    st.image(ref_np, width=350)
                    st.success(f"✅ 目标区域: [{x1}, {y1}, {x2}, {y2}]")
                    
                    st.markdown("---")
                    
                    # 显示待检测图像
                    st.markdown(f"**🖼️ 待检测图像** ({orig_width}×{orig_height})")
                    st.image(image, use_column_width=True)
                    
                    if st.button("🚀 开始检测", key="single_detect_template", use_container_width=True):
                        ref_bbox = st.session_state.get("ref_bbox")
                        ref_image_b64 = st.session_state.get("ref_image_b64")
                        
                        if not ref_bbox or not ref_image_b64:
                            st.error("❌ 模板数据异常，请重新选择模板")
                        else:
                            with st.spinner("检测中..."):
                                result = process_single_image(
                                    image, ref_image_b64, ref_bbox, conf_threshold, model_choice
                                )
                                
                                if result["success"]:
                                    st.session_state["single_result"] = result
                                else:
                                    st.error(f"❌ {result.get('error', '检测失败')}")
                else:
                    # 手动框选模式（与批量检测一致的显示方式）
                    st.markdown(f"**🖼️ 标记区域**")
                    
                    # 自适应画布尺寸
                    if orig_width > max_canvas_width:
                        display_width = max_canvas_width
                    else:
                        display_width = orig_width
                    
                    aspect_ratio = orig_height / orig_width
                    display_height = int(display_width * aspect_ratio)
                    
                    # 限制最大高度
                    max_height = 700
                    if display_height > max_height:
                        display_height = max_height
                        display_width = int(display_height / aspect_ratio)
                    
                    scale_x = orig_width / display_width
                    scale_y = orig_height / display_height
                    
                    display_image = image.resize((display_width, display_height))
                    display_image_np = np.array(display_image)
                    
                    st.caption(f"原始尺寸: {orig_width}×{orig_height}")
                    
                    canvas_result = st_canvas(
                        fill_color="rgba(0, 255, 0, 0.1)",
                        stroke_width=stroke_width,
                        stroke_color=stroke_color,
                        background_image=Image.fromarray(display_image_np),
                        drawing_mode="rect",
                        height=display_height,
                        width=display_width,
                        key="single_canvas",
                        update_streamlit=True,
                    )
                    
                    bbox = extract_rect_from_canvas(canvas_result, scale_x, scale_y)
                    
                    if bbox:
                        st.success(f"✅ 目标区域: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]")
                        
                        # 保存模板功能
                        st.markdown("---")
                        st.markdown("**💾 保存为模板**")
                        
                        template_name = st.text_input("模板名称", value="", placeholder="例如: pinecone_v1", key="single_tpl_name")
                        template_desc = st.text_input("描述（可选）", value="", placeholder="例如: 棕色松果", key="single_tpl_desc")
                        
                        if st.button("保存模板", key="single_save_tpl", use_container_width=True):
                            if template_name:
                                if save_template(template_name, image, bbox, template_desc):
                                    st.success(f"✅ 模板已保存: {template_name}")
                                    st.rerun()
                                else:
                                    st.error("❌ 保存失败")
                            else:
                                st.warning("请输入模板名称")
                    else:
                        st.info("💡 请在图片上绘制矩形框标记目标")
                    
                    if st.button("🚀 开始检测", key="single_detect", use_container_width=True):
                        if bbox is None:
                            st.error("❌ 请先绘制矩形框！")
                        else:
                            with st.spinner("检测中..."):
                                image_b64 = image_to_base64(image, "PNG")
                                result = process_single_image(
                                    image, image_b64, bbox, conf_threshold, model_choice
                                )
                                
                                if result["success"]:
                                    st.session_state["single_result"] = result
                                else:
                                    st.error(f"❌ {result.get('error', '检测失败')}")
            
            with col2:
                st.markdown("**📊 检测结果**")
                
                if "single_result" in st.session_state:
                    result = st.session_state["single_result"]
                    
                    st.markdown(f"""
                    <div class="count-box">
                        <div>检测到 <span class="count-number">{result['count']}</span> 个目标</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.image(result["annotated_image"], caption="检测结果", use_column_width=True)
                    
                    # 显示 YOLO 标注预览
                    with st.expander("📋 YOLO 标注预览"):
                        st.code(result.get("yolo_labels", ""), language="text")
                    
                    # 下载按钮（ZIP 包含图片 + 标注）
                    col_dl1, col_dl2 = st.columns(2)
                    
                    with col_dl1:
                        # 仅下载图片
                        result_pil = Image.fromarray(result["annotated_image"])
                        buffer = BytesIO()
                        result_pil.save(buffer, format="PNG")
                        st.download_button(
                            "📥 下载图片",
                            data=buffer.getvalue(),
                            file_name="detection_result.png",
                            mime="image/png",
                            use_container_width=True
                        )
                    
                    with col_dl2:
                        # 下载完整包（图片 + YOLO标注 + 汇总）
                        zip_buffer = BytesIO()
                        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
                            # 添加可视化图片
                            img_buffer = BytesIO()
                            result_pil.save(img_buffer, format="PNG")
                            zf.writestr("images/result.png", img_buffer.getvalue())
                            
                            # 添加 YOLO 标注
                            zf.writestr("labels/result.txt", result.get("yolo_labels", ""))
                            
                            # 添加类别文件
                            zf.writestr("classes.txt", "pinecone")
                            
                            # 添加汇总
                            summary = f"文件名,检测数量,图像宽度,图像高度\nresult.png,{result['count']},{result.get('img_width', 0)},{result.get('img_height', 0)}"
                            zf.writestr("summary.csv", summary)
                        
                        st.download_button(
                            "📦 下载完整包",
                            data=zip_buffer.getvalue(),
                            file_name="detection_package.zip",
                            mime="application/zip",
                            use_container_width=True
                        )
                else:
                    st.info("👈 在左侧图片上绘制框后点击检测")
        else:
            st.info("👆 请先上传一张图片")
    
    # ==================== 批量检测模式 ====================
    else:
        # 检查是否有加载的模板
        loaded_template = st.session_state.get("loaded_template")
        
        # 第一行：参考图和待检测图上传
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("🎯 Step 1: 参考图标记")
            
            # 如果有加载的模板，显示模板信息
            if loaded_template:
                st.info(f"📋 使用模板: **{loaded_template['name']}**")
                
                ref_image = loaded_template["image"]
                bbox = loaded_template["bbox"]
                orig_width, orig_height = ref_image.size
                
                # 显示参考图和框
                display_img = ref_image.copy()
                display_np = np.array(display_img)
                x1, y1, x2, y2 = bbox
                cv2.rectangle(display_np, (x1, y1), (x2, y2), (0, 255, 0), 3)
                
                st.image(display_np, caption=f"模板参考图 ({orig_width}×{orig_height})")
                st.success(f"✅ 目标区域: [{x1}, {y1}, {x2}, {y2}]")
                
                # 保存到 session state
                st.session_state["ref_bbox"] = bbox
                st.session_state["ref_image"] = ref_image
                st.session_state["ref_image_b64"] = image_to_base64(ref_image, "PNG")
            else:
                # 手动上传模式
                ref_file = st.file_uploader(
                    "上传参考图（用于标记目标范例）",
                    type=["jpg", "jpeg", "png"],
                    key="ref_upload"
                )
                
                if ref_file is not None:
                    ref_image = Image.open(ref_file).convert("RGB")
                    orig_width, orig_height = ref_image.size
                    
                    # 自适应画布尺寸
                    if orig_width > max_canvas_width:
                        display_width = max_canvas_width
                    else:
                        display_width = orig_width
                    
                    aspect_ratio = orig_height / orig_width
                    display_height = int(display_width * aspect_ratio)
                    
                    # 限制最大高度
                    max_height = 700
                    if display_height > max_height:
                        display_height = max_height
                        display_width = int(display_height / aspect_ratio)
                    
                    scale_x = orig_width / display_width
                    scale_y = orig_height / display_height
                    
                    display_ref = ref_image.resize((display_width, display_height))
                    
                    st.caption(f"原始尺寸: {orig_width}×{orig_height}")
                    
                    canvas_result = st_canvas(
                        fill_color="rgba(0, 255, 0, 0.1)",
                        stroke_width=stroke_width,
                        stroke_color=stroke_color,
                        background_image=Image.fromarray(np.array(display_ref)),
                        drawing_mode="rect",
                        height=display_height,
                        width=display_width,
                        key="ref_canvas",
                        update_streamlit=True,
                    )
                    
                    bbox = extract_rect_from_canvas(canvas_result, scale_x, scale_y)
                    
                    if bbox:
                        st.success(f"✅ 目标区域: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]")
                        st.session_state["ref_bbox"] = bbox
                        st.session_state["ref_image"] = ref_image
                        st.session_state["ref_image_b64"] = image_to_base64(ref_image, "PNG")
                        
                        # 保存模板功能
                        st.markdown("---")
                        st.markdown("**💾 保存为模板**")
                        
                        template_name = st.text_input("模板名称", value="", placeholder="例如: pinecone_v1")
                        template_desc = st.text_input("描述（可选）", value="", placeholder="例如: 棕色松果")
                        
                        if st.button("保存模板", use_container_width=True):
                            if template_name:
                                if save_template(template_name, ref_image, bbox, template_desc):
                                    st.success(f"✅ 模板已保存: {template_name}")
                                    st.rerun()
                                else:
                                    st.error("❌ 保存失败")
                            else:
                                st.warning("请输入模板名称")
                    else:
                        st.info("💡 请在参考图上绘制矩形框标记目标")
                else:
                    st.info("👆 请上传参考图（或在侧边栏选择已保存的模板）")
        
        with col2:
            st.subheader("📁 Step 2: 上传待检测图片")
            
            batch_files = st.file_uploader(
                "选择待检测图片（可多选）",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key="batch_upload"
            )
            
            if batch_files:
                st.success(f"✅ 已选择 {len(batch_files)} 张图片")
                
                # 预览缩略图（更多列）
                num_preview = min(6, len(batch_files))
                preview_cols = st.columns(num_preview)
                for i, (col, f) in enumerate(zip(preview_cols, batch_files[:num_preview])):
                    with col:
                        img = Image.open(f)
                        st.image(img, caption=f.name[:12], use_column_width=True)
                
                if len(batch_files) > num_preview:
                    st.caption(f"... 还有 {len(batch_files) - num_preview} 张图片")
            else:
                st.info("👆 请上传待检测图片（支持多选）")
        
        st.markdown("---")
        
        # 批量检测按钮
        col_btn, col_status = st.columns([1, 2])
        
        with col_btn:
            start_batch = st.button("🚀 开始批量检测", use_container_width=True)
        
        if start_batch:
            if "ref_bbox" not in st.session_state:
                st.error("❌ 请先在参考图上标记目标！")
            elif not batch_files:
                st.error("❌ 请上传待检测图片！")
            else:
                bbox = st.session_state["ref_bbox"]
                ref_image_b64 = st.session_state["ref_image_b64"]
                
                results = []
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                total = len(batch_files)
                
                for i, file in enumerate(batch_files):
                    status_text.text(f"处理中: {file.name} ({i+1}/{total})")
                    
                    try:
                        img = Image.open(file).convert("RGB")
                        result = process_single_image(
                            img, ref_image_b64, bbox, conf_threshold, model_choice
                        )
                        result["filename"] = file.name
                        results.append(result)
                    except Exception as e:
                        results.append({
                            "success": False,
                            "filename": file.name,
                            "error": str(e)
                        })
                    
                    progress_bar.progress((i + 1) / total)
                
                status_text.text("✅ 批量检测完成！")
                st.session_state["batch_results"] = results
        
        # 显示批量结果
        if "batch_results" in st.session_state:
            results = st.session_state["batch_results"]
            
            st.markdown("---")
            st.subheader("📊 批量检测结果")
            
            # 统计信息
            success_count = sum(1 for r in results if r.get("success"))
            total_objects = sum(r.get("count", 0) for r in results if r.get("success"))
            
            stat_cols = st.columns(3)
            with stat_cols[0]:
                st.metric("成功检测", f"{success_count}/{len(results)}")
            with stat_cols[1]:
                st.metric("总目标数", total_objects)
            with stat_cols[2]:
                avg = total_objects / success_count if success_count > 0 else 0
                st.metric("平均每张", f"{avg:.1f}")
            
            # 结果展示：每行显示2张图片
            st.markdown("### 详细结果")
            
            # 每行2个结果
            success_results = [r for r in results if r.get("success")]
            failed_results = [r for r in results if not r.get("success")]
            
            # 显示成功的结果（每行2个）
            for i in range(0, len(success_results), 2):
                cols = st.columns(2)
                for j, col in enumerate(cols):
                    idx = i + j
                    if idx < len(success_results):
                        result = success_results[idx]
                        with col:
                            st.markdown(f"**📷 {result['filename']}** - ✅ {result['count']} 个目标")
                            st.image(result["annotated_image"], use_column_width=True)
                            
                            # 下载按钮
                            result_pil = Image.fromarray(result["annotated_image"])
                            buffer = BytesIO()
                            result_pil.save(buffer, format="PNG")
                            st.download_button(
                                "📥 下载",
                                data=buffer.getvalue(),
                                file_name=f"result_{result['filename']}",
                                mime="image/png",
                                key=f"download_{idx}"
                            )
                            st.markdown("---")
            
            # 显示失败的结果
            if failed_results:
                st.markdown("### ❌ 失败的图片")
                for result in failed_results:
                    st.error(f"{result['filename']}: {result.get('error', '未知错误')}")
            
            # 批量下载所有结果
            st.markdown("---")
            st.markdown("### 📦 下载所有结果")
            
            if st.button("生成下载包", use_container_width=True, type="primary"):
                with st.spinner("正在打包..."):
                    zip_buffer = BytesIO()
                    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                        # 添加检测结果图片
                        for result in results:
                            if result.get("success"):
                                # 获取不带扩展名的文件名
                                base_name = Path(result['filename']).stem
                                
                                # 添加可视化图片
                                img_buffer = BytesIO()
                                Image.fromarray(result["annotated_image"]).save(img_buffer, format="PNG")
                                zip_file.writestr(f"images/{base_name}.png", img_buffer.getvalue())
                                
                                # 添加 YOLO 标注
                                yolo_labels = result.get("yolo_labels", "")
                                zip_file.writestr(f"labels/{base_name}.txt", yolo_labels)
                        
                        # 添加类别文件
                        zip_file.writestr("classes.txt", "pinecone")
                        
                        # 添加详细统计 CSV
                        csv_header = "filename,count,width,height,success,error\n"
                        csv_rows = []
                        for result in results:
                            filename = result.get('filename', '')
                            count = result.get('count', 0)
                            width = result.get('img_width', 0)
                            height = result.get('img_height', 0)
                            success = result.get('success', False)
                            error = result.get('error', '').replace(',', ';')
                            csv_rows.append(f"{filename},{count},{width},{height},{success},{error}")
                        
                        csv_content = csv_header + "\n".join(csv_rows)
                        zip_file.writestr("summary.csv", csv_content)
                        
                        # 添加汇总报告
                        report = f"""T-Rex 2.0 批量检测报告
========================================
检测时间: {time.strftime('%Y-%m-%d %H:%M:%S')}
置信度阈值: {conf_threshold}
模型: {model_choice}

统计信息:
- 总图片数: {len(results)}
- 成功检测: {success_count}
- 失败数量: {len(results) - success_count}
- 检测目标总数: {total_objects}
- 平均每张: {avg:.2f}

文件结构:
- images/     可视化结果图片
- labels/     YOLO 格式标注文件
- classes.txt 类别定义
- summary.csv 详细统计表

YOLO 标注格式说明:
- 每行: class_id x_center y_center width height
- 坐标为归一化值 (0-1)
- class_id: 0 = pinecone
"""
                        zip_file.writestr("README.txt", report)
                    
                    st.session_state["download_zip"] = zip_buffer.getvalue()
                    st.success("✅ 打包完成！")
            
            # 显示下载按钮
            if "download_zip" in st.session_state:
                st.download_button(
                    "📥 下载 ZIP 包",
                    data=st.session_state["download_zip"],
                    file_name=f"trex_detection_{time.strftime('%Y%m%d_%H%M%S')}.zip",
                    mime="application/zip",
                    use_container_width=True
                )


if __name__ == "__main__":
    main()
