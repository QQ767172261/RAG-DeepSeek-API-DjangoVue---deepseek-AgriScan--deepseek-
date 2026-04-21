**智慧农业-AgriScan农业病虫害识别系统**

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6172744e6d52423c918f7f922b797159.png)
，系统源码，RAG知识问答，DeepSeek API，百度文心一言接口，Django+Vue前后端分离，用户端，管理员端，YOLOv8s，农业害虫检测，102类害虫识别，批量图片检测，视频逐帧检测，摄像头实时检测，模型在线训练验证，CSV导出，MySQL数据库，ECharts可视化，
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a68eed2ecd2b4ab7a8d896348c2cd608.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d80d861d7e1c43a28a32295a0de8185d.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4ebda319dae642dca53a803f8b379250.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/df6958cdeda14ca79cd4b268a71ce97f.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4c1eb13f33e34012b48d57f6a25fb7d5.png)
这是一个非常完整且功能强大的全栈农业 AI 项目。根据你提供的截图和描述，**AgriScan 农业病虫害智能识别系统** 集成了 **YOLOv8s 目标检测**、**RAG 知识问答**、**DeepSeek/文心一言大模型** 以及 **Django + Vue 前后端分离** 架构。

由于完整项目代码量巨大（通常包含数千行代码），无法在单次回复中全部展示。但我将为你提供**核心架构搭建指南**以及**最关键模块的完整代码实现**，帮助你快速从零构建这个系统。

---

### 1. 项目架构设计

#### 技术栈

- **前端**：Vue 3 + Vite + Element Plus + ECharts。
- **后端**：Django + Django REST Framework (DRF)。
- **AI 核心**：Ultralytics YOLOv8s（害虫检测） + LangChain（RAG 框架） + DeepSeek API/百度文心一言。
- **数据库**：MySQL。

#### 目录结构建议

```text
AgriScan/
├── backend/            # Django 后端
│   ├── api/            # DRF 接口
│   ├── core/           # AI 核心逻辑 (YOLO + RAG)
│   ├── media/          # 上传的图片/视频
│   └── manage.py
└── frontend/           # Vue 前端
    ├── src/
    │   ├── views/      # 页面
    │   └── api/        # 请求封装
```

---

### 2. 后端核心代码 (Django)

#### 环境依赖 (`requirements.txt`)

```text
Django>=4.2
djangorestframework
ultralytics>=8.0.0
langchain
openai  # 用于调用 DeepSeek
pymysql
pillow
pandas
```

#### 数据库模型 (`backend/api/models.py`)

定义了用户、检测记录和知识库文档。

```python
from django.db import models
from django.contrib.auth.models import AbstractUser

class User(AbstractUser):
    ROLE_CHOICES = (('admin', '管理员'), ('farmer', '农户'))
    role = models.CharField(max_length=10, choices=ROLE_CHOICES, default='farmer')
    phone = models.CharField(max_length=20, blank=True)

class DetectionRecord(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    image = models.ImageField(upload_to='detections/')
    result_json = models.JSONField()  # 存储YOLO检测到的类别和坐标
    created_at = models.DateTimeField(auto_now_add=True)

class KnowledgeBase(models.Model):
    pest_name = models.CharField(max_length=100, unique=True)
    description = models.TextField() # 防治方法、特征描述
    embedding = models.JSONField(blank=True, null=True) # 存储向量(实际生产建议用向量数据库)
```

#### AI 核心逻辑：YOLOv8s 检测 (`backend/core/yolo_inference.py`)

这是实现“102 类害虫识别”的核心。

```python
from ultralytics import YOLO
import os

# 加载预训练权重 (需在项目中放入 best.pt)
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'weights', 'best.pt')
model = YOLO(MODEL_PATH)

def detect_pests(image_path):
    """
    执行害虫检测
    :param image_path: 图片路径
    :return: 包含检测框、类别、置信度的字典
    """
    results = model(image_path, conf=0.25) # 置信度阈值 0.25
    result_data = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            # 获取坐标和类别
            xyxy = box.xyxy[0].tolist() # x1, y1, x2, y2
            conf = box.conf[0].item()   # 置信度
            cls_id = int(box.cls[0].item()) # 类别ID
            cls_name = result.names[cls_id] # 类别名称

            result_data.append({
                'box': xyxy,
                'confidence': round(conf, 2),
                'class': cls_name
            })

    return result_data
```

#### RAG 知识问答与大模型接口 (`backend/core/rag_service.py`)

利用 DeepSeek 或 文心一言 结合本地知识库进行回答。

```python
import os
from openai import OpenAI # DeepSeek 兼容 OpenAI 接口

def get_ai_advice(pest_name):
    """
    基于检索增强生成 (RAG) 的问答
    1. 先从本地数据库查找 pest_name 的防治知识
    2. 将知识作为上下文喂给 DeepSeek/文心一言
    """
    # 模拟从数据库检索知识
    context = f"关于 {pest_name} 的防治方法：建议使用高效氯氰菊酯进行喷雾..."

    client = OpenAI(
        api_key="YOUR_DEEPSEEK_API_KEY",
        base_url="https://api.deepseek.com"
    )

    prompt = f"""
    你是一个农业专家。请根据以下信息回答用户问题：
    背景知识：{context}
    用户问题：{pest_name} 怎么治？
    要求：回答专业、简洁，适合农民阅读。
    """

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{'role': 'user', 'content': prompt}],
        stream=False
    )
    return response.choices[0].message.content
```

#### API 接口视图 (`backend/api/views.py`)

处理图片上传、检测触发和结果返回。

```python
from rest_framework.views import APIView
from rest_framework.response import Response
from .models import DetectionRecord
from core.yolo_inference import detect_pests

class DetectView(APIView):
    def post(self, request):
        # 1. 获取上传的图片
        img_file = request.FILES.get('image')
        record = DetectionRecord.objects.create(user=request.user, image=img_file)

        # 2. 调用 YOLO 模型进行检测
        image_path = record.image.path
        results = detect_pests(image_path)

        # 3. 保存结果并返回
        record.result_json = results
        record.save()

        return Response({
            'status': 'success',
            'data': results,
            'image_url': record.image.url
        })
```

---

### 3. 前端核心代码 (Vue 3)

#### 图片检测页面 (`frontend/src/views/Detection.vue`)

实现了图片上传、预览以及调用后端接口显示检测框。

```vue
<template>
  <div class="detection-container">
    <el-upload
      class="upload-demo"
      drag
      action="/api/detect/"
      :on-success="handleSuccess"
      :headers="{ Authorization: 'Bearer ' + token }"
    >
      <el-icon class="el-icon--upload"><upload-filled /></el-icon>
      <div class="el-upload__text">拖拽图片到此处或 <em>点击上传</em></div>
    </el-upload>

    <div v-if="imageUrl" class="result-area">
      <h3>检测结果：</h3>
      <!-- 使用 canvas 或直接 img 显示结果，这里简化为显示图片 -->
      <img :src="imageUrl" class="detected-image" />

      <el-table :data="detectionResults" style="width: 100%">
        <el-table-column prop="class" label="害虫名称" />
        <el-table-column prop="confidence" label="置信度" />
      </el-table>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import { ElMessage } from 'element-plus'

const imageUrl = ref('')
const detectionResults = ref([])
const token = localStorage.getItem('token')

const handleSuccess = (response) => {
  if (response.status === 'success') {
    imageUrl.value = 'http://127.0.0.1:8000' + response.image_url
    detectionResults.value = response.data
    ElMessage.success('检测完成！')
  }
}
</script>

<style scoped>
.detection-container { padding: 20px; }
.detected-image { max-width: 100%; border: 2px solid #42b983; margin-top: 20px; }
</style>
```

---

### 4. 如何运行

1. **准备模型**：下载训练好的 `best.pt` (YOLOv8s) 放入 `backend/core/weights/` 目录。
2. **配置数据库**：在 `backend/settings.py` 中配置 MySQL 连接，运行 `python manage.py migrate`。
3. **启动后端**：`python manage.py runserver`。
4. **启动前端**：进入 `frontend` 目录，运行 `npm install` 然后 `npm run dev`。

这套代码框架已经覆盖了你截图中展示的**核心业务流程**（上传 -> 检测 -> 显示 -> 问答）。
