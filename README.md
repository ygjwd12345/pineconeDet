# PineconeDet - 松果检测项目

基于深度学习的松果检测与标注工具，支持两种 Pipeline：

| Pipeline | 特点 | 使用场景 |
|----------|------|----------|
| **SAM3 Pipeline** | 文本提示自动标注 | 大批量图像/视频标注 |
| **T-Rex Pipeline** | 视觉提示交互检测 | 交互式检测、在线标注、自动化处理 |

---

## 项目结构

```
pineconeDet/
├── app.py                        # T-Rex Streamlit Web 应用
├── requirements.txt              # 依赖列表
├── scripts/
│   ├── trex_auto_detect.py       # T-Rex 自动检测模块（可命令行/模块调用）
│   ├── sam3_annotate.py          # SAM3 图像标注
│   ├── sam3_video_annotate.py    # SAM3 视频标注
│   ├── sam_mask_to_bbox.py       # Mask 转 YOLO 格式
│   ├── prepare_dataset.py        # 数据集准备
│   └── yolo_train.py             # YOLO 训练
├── templates/                    # 模板存储目录（gitignore）
├── dataset/                      # 数据集目录（gitignore）
└── runs/                         # 输出目录（gitignore）
```

---

## 快速开始

### 环境安装

```bash
# 创建 conda 环境
conda create -n pinedet python=3.10
conda activate pinedet

# 安装依赖
pip install -r requirements.txt
```

### T-Rex Web 应用（推荐）

```bash
streamlit run app.py
```

浏览器访问 `http://localhost:8501`，支持：
- 单图检测 + 批量检测
- 模板保存/加载
- YOLO 格式标注导出

### T-Rex 命令行自动检测

```bash
# 检测单张图片
python scripts/trex_auto_detect.py -i image.jpg

# 检测目录下所有图片
python scripts/trex_auto_detect.py -i ./images/

# 检测视频
python scripts/trex_auto_detect.py -i video.mp4

# 列出所有模板
python scripts/trex_auto_detect.py --list-templates
```

---

## Pipeline 1: T-Rex 交互检测

### 1.1 Web 应用

```bash
streamlit run app.py
```

**功能：**
- 单图/批量检测
- 模板管理（保存、加载、设为默认）
- 可视化结果 + YOLO 标注导出

### 1.2 自动检测脚本

```bash
# 使用默认模板检测
python scripts/trex_auto_detect.py -i ./images/ -o ./results/

# 指定模板
python scripts/trex_auto_detect.py -i ./images/ --template my_template

# 视频检测（每5帧处理一次）
python scripts/trex_auto_detect.py -i video.mp4 --frame-interval 5

# 调整置信度
python scripts/trex_auto_detect.py -i image.jpg --conf 0.5
```

### 1.3 模块调用

```python
from scripts.trex_auto_detect import TRexDetector, detect_image, detect_batch

# 方式1: 使用类
detector = TRexDetector()  # 使用默认模板
result = detector.detect("image.jpg")
print(f"检测到 {result['count']} 个目标")

# 方式2: 便捷函数
result = detect_image("image.jpg")

# 方式3: 批量检测
results = detect_batch("./images/", output_dir="./results/")

# 方式4: 自定义模板
from PIL import Image
ref_image = Image.open("reference.jpg")
detector = TRexDetector(
    template_image=ref_image,
    template_bbox=[100, 100, 200, 200],
    conf_threshold=0.5
)
```

**返回结果格式：**
```python
{
    "success": True,
    "count": 5,
    "bboxes": [
        {"bbox": [x1, y1, x2, y2], "score": 0.95},
        ...
    ]
}
```

### 1.4 输出格式

```
results/
├── images/           # 可视化结果图
├── labels/           # YOLO 格式标注
│   └── image.txt     # class_id x_center y_center width height
├── classes.txt       # 类别定义
└── summary.csv       # 统计汇总
```

---

## Pipeline 2: SAM3 自动标注

> 需要单独的 SAM3 环境（Python 3.12）

### 2.1 环境安装

```bash
# 创建 SAM3 专用环境
conda create -n sam3 python=3.12
conda activate sam3

# 安装 PyTorch (CUDA 12.6)
pip install torch==2.7.0 torchvision --index-url https://download.pytorch.org/whl/cu126

# 克隆并安装 SAM3
git clone https://github.com/facebookresearch/sam3.git
cd sam3 && pip install -e .

# 登录 HuggingFace（模型需要授权）
huggingface-cli login
```

### 2.2 图像标注

```bash
conda activate sam3

# 多提示词标注（推荐）
python scripts/sam3_annotate.py \
  --source ./dataset/images \
  --output ./dataset/sam3_masks \
  --prompts "pine cone" "pinecone" "conifer cone" \
  --conf 0.3 \
  --save-vis
```

### 2.3 视频标注

```bash
python scripts/sam3_video_annotate.py \
  --video ./videos/test.mp4 \
  --prompts "pine cone" \
  --output ./runs/video_annotate
```

### 2.4 Mask 转 YOLO 格式

```bash
python scripts/sam_mask_to_bbox.py \
  --mask-dir ./dataset/sam3_masks \
  --output ./dataset/labels
```

### 2.5 准备数据集 & YOLO 训练

```bash
# 准备数据集
python scripts/prepare_dataset.py \
  --image-dir ./dataset/images \
  --label-dir ./dataset/labels \
  --output-dir ./dataset/yolo_dataset

# 训练 YOLO
conda activate pinedet
python scripts/yolo_train.py \
  --data ./dataset/yolo_dataset/data.yaml \
  --model yolo11n.pt \
  --epochs 100 \
  --small-object
```

---

## 完整工作流程

### 快速标注流程（推荐）

```bash
# 1. 启动 Web 应用，创建并保存模板
streamlit run app.py
# → 上传参考图 → 框选目标 → 保存为模板 → 设为默认

# 2. 命令行批量检测
python scripts/trex_auto_detect.py -i ./raw_images/ -o ./labeled/

# 3. 使用标注结果训练 YOLO
python scripts/yolo_train.py --data ./labeled/data.yaml
```

### SAM3 全自动流程

```bash
# 1. SAM3 自动标注
conda activate sam3
python scripts/sam3_annotate.py --source ./images --output ./masks --save-vis

# 2. 转换格式
python scripts/sam_mask_to_bbox.py --mask-dir ./masks --output ./labels

# 3. 准备数据集
python scripts/prepare_dataset.py --image-dir ./images --label-dir ./labels --output-dir ./dataset

# 4. 训练模型
conda activate pinedet
python scripts/yolo_train.py --data ./dataset/data.yaml
```

---

## API 参考

### TRexDetector 类

| 方法 | 说明 |
|------|------|
| `detect(image)` | 检测单张图片，返回结果字典 |
| `detect_file(path, output_dir)` | 检测文件并保存结果 |
| `detect_directory(input_dir, output_dir)` | 批量检测目录 |
| `detect_video(video_path, output_dir)` | 检测视频 |
| `draw_detections(image, bboxes)` | 绘制检测框 |
| `bbox_to_yolo(bbox, w, h)` | 转换为 YOLO 格式 |

### 便捷函数

| 函数 | 说明 |
|------|------|
| `detect_image(image)` | 快速检测单张图片 |
| `detect_batch(path)` | 批量检测（自动识别类型） |
| `list_templates()` | 列出所有可用模板 |
| `get_default_detector()` | 获取默认检测器 |

---

## 常见问题

### T-Rex API 超时

```python
# 增加超时时间
detector = TRexDetector()
# API 默认超时 60 秒，轮询最多 120 次
```

### SAM3 模型下载失败

```bash
# 确保已登录 HuggingFace 并获得模型访问权限
huggingface-cli login
# 访问 https://huggingface.co/facebook/sam3 申请权限
```

### Streamlit canvas 报错

```bash
pip install streamlit-drawable-canvas --upgrade
# 或
pip install streamlit==1.28.0
```

---

## License

MIT License
