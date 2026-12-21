# 智慧医疗照明系统

Windows 本地科研原型。人体动作、表情、语音和声音事件用于观察与演示。融合状态和照明目标均待实验校准，不能作为诊断或临床处方。敏感语义提示需要人工核查。

## 启动与操作

双击 `start_dashboard.bat`。脚本使用当前工程的 `.venv`，启动 FastAPI 并打开 [本机 Dashboard](http://127.0.0.1:8000)。按 Ctrl+C 退出。只启动一个进程，避免重复打开摄像头或占用显存。首次加载 CUDA 模型需要一些时间。状态、视频与事件日志可在页面查看。

- 实时模式优先选择 C920，DirectShow 请求 MJPG 1920×1080、30 FPS。WASAPI 采集同名麦克风，按设备能力重采样到单声道 16 kHz。设备失败时检查 Windows 相机与麦克风权限、占用情况和页面错误。
- 视频模式上传 MP4、MOV、AVI 等文件。可暂停、继续、拖动进度、停止或重播。点击“开启声音”播放原声。浏览器解码能力决定原声能否播放，后端通过本地 FFmpeg 提取音轨，不读取麦克风。无音轨时保留视觉分析。按帧序号与 FPS 估算视频时间，可变帧率素材可能存在偏差。音轨一次性解码到内存，长视频载入较慢。
- 图片模式支持 JPG、PNG、WebP 等。只处理一次，MAE-DFER 重复单帧做静态测试。可手动预览虚拟照度，不累计连续运动与状态确认。
- 切换素材、重播、停止或跳转会重建时序缓存，回到模拟自动模式。暂停冻结媒体时钟并停止自动下发。上传内容保存在 `.temp/uploads`，正常切换或退出时删除。请只使用获准分析的素材。

## 灯光

默认模拟自动，仅更新虚拟目标。手动模式下，仿真照度滑块用于预览。实体电源、亮度和冷暖滑块单独控制设备，调节实体亮度或色温会开灯并切换白光模式。操作提交后以实体回读为准。

实体自动需要主动选择，且只在状态已确认、至少两个模态有有效贡献、设备在线时发送。当前死区 3 个百分点，单次最多调整 5 个百分点，发送间隔至少 1.5 秒。该模式可能开关实体灯。照度 lux 和色温 K 是理论值，设备亮度与冷暖百分比未标定。

局域网使用 TinyTuya 3.5 协议。私有文件 `private/devices.json` 仅存目标设备的一条本地配网记录，保留原有 id 和 key 字段，禁止提交或公开。网络地址、协议、DP 20–23 在 `src/lighting/lamp_controller.py`。缺少配置或设备离线时，可继续使用模拟模式。

## 模型与环境

当前使用 Python 3.11、PyTorch 2.9.1+cu128、TorchVision 0.24.1+cu128、timm 0.4.12、einops 0.6.1、SciPy 1.15.3、TinyTuya 1.21.2。沿用 MediaPipe 1.2.3、NumPy 2.4.6、OpenCV contrib 5.1、Sherpa-ONNX 2.0.3 和 SoundDevice 0.5.6。两个 PyTorch 分类器需要支持 CUDA 的 NVIDIA GPU。当前机器已安装，无需另启其他工程。

在 PowerShell 使用现有环境检查依赖或运行短时自检。自检会打开摄像头和麦克风，只读取灯具状态，报告各模块可用性后退出。

```powershell
.\.venv\Scripts\python.exe -m pip check
.\start_dashboard.bat --smoke
```

依赖清单见 `requirements.txt`。本机补装用的 wheel 保存在忽略目录 `.cache/wheels`。模型不纳入 Git，迁移时需单独准备以下文件，并只加载可信来源的权重。

| 位置 | 用途 |
| --- | --- |
| `models/pose/pose_landmarker_full.task` | MediaPipe 33 点，转换到 COCO 17 点 |
| `models/stgcnpp/stgcnpp_ntu120_xsub_hrnet_joint.pth` | ST-GCN++ NTU120，3 秒窗口，5 Hz 分类 |
| `models/face/face_landmarker.task` | 独立检测和双眼对齐 |
| `models/mafw/fold03.pth` | MAE-DFER MAFW 11 类，7.5 Hz 采样，16 帧 160×160，5 Hz 推理 |
| `models/audio/` | silero_vad.onnx、yamnet.tflite、sensevoice/model.int8.onnx 与 tokens.txt |
| `.tools/ffmpeg/bin/ffmpeg.exe` | 可替换为 PATH 中的 FFmpeg |

## 配置与实现

- `config/system_config.py` 管理采集、视觉处理、WebSocket、MJPEG 频率和有效期。共享最新帧，视觉线程分开处理。切换源复用分类权重，重建 MediaPipe 跟踪器。
- `config/settings.toml`、`actions.tsv`、`action_rules.toml` 管理人体可见性、活动强度、标签顺序、白名单与几何拒识。动作标签仅记录和展示，可见区域强度参与唤醒度估计。不可见区域留空。
- `config/live_config.py` 管理人脸采样、ROI 和概率平滑。检测中断、框位置或尺度突变时清缓存。此机制不做身份识别，同一位置无缝换人仍可能混入短时历史。模型类别顺序在 `src/face/model_factory.py` 中核验。
- `config/audio_config.py` 管理麦克风、语音片段、YAMNet 窗口和声音事件阈值。
- `config/fusion_config.py` 管理 Russell 映射及语义规则。人体、表情、内容、语音情感及韵律的基础权重依次为 35%、25%、20%、20%。环境声音仅辅助。按维度归一化，缺少任一坐标不绘制当前点。5 Hz 融合，确认 3 秒，最短保持 5 秒。
- `config/lighting_config.py` 管理目标、相对映射、变化率和限频。接口包括 `/api/status`、`/ws/monitor`、`/api/source/control`、`/api/lighting/mode`、`/api/lighting/manual` 和 `/api/lighting/device`。服务仅面向本机，不要暴露到公网。

人体代码与权重来自 HumanActionTest，表情代码与权重来自 FacialExpressionTest，灯具通信适配自 TuyaTest。相关许可见 `src/pose/LICENSE-PYSKL` 与 `src/face/LICENSE-MAE-DFER`。第一轮分析器保留供原有离线演示和测试使用。
