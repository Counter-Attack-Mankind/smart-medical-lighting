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

实体自动需要主动选择，设备在线后才发送。标准配置要求 Russell 状态已确认且至少两个模态有有效贡献。标准配置死区 3 个百分点，单次最多调整 5 个百分点，发送间隔至少 1.5 秒。该模式可能开关实体灯。照度 lux 和色温 K 是理论值，设备亮度与冷暖百分比未标定。

局域网使用 TinyTuya 3.5 协议。私有文件 `private/devices.json` 仅存目标设备的一条本地配网记录，保留原有 id 和 key 字段，禁止提交或公开。网络地址、协议、DP 20–23 在 `src/lighting/lamp_controller.py`。缺少配置或设备离线时，可继续使用模拟模式。

### 录制演示

1. 若旧服务仍在运行，在原终端按 Ctrl+C 退出后重新启动。保持双肩、肘和手腕在画面内，先静止约 3 秒，检查人脸序列达到 16/16，人体显示上半身。
2. 先选演示配置和模拟自动。观察人体分区动作和人脸稳定标签。点头或摇头时沿一个方向连续往复两三次，避免斜向晃动。抱头时双手靠近耳侧或头顶，肘部弯曲并向外展开。
3. 按下表演示。表情稳定至少 0.7 秒，双手抱头保持至少 0.5 秒。动作和已确认表情相差不超过 2 秒，先后均可。中性与静止需同时持续 3 秒。页面显示“已锁定”后可以结束动作。
4. 确认灯具在线后切换实体自动，核对目标、指令和设备回读。模拟自动与实体自动之间保留匹配。手动接管、切换灯光配置或素材、停止运行、人物连续离开 2.5 秒会清除匹配历史。暂停视频会暂停自动下发。结束演示后使用手动模式调整灯具。

| 稳定表情 | 确认动作 | DEMO 亮度 | 相对色温 |
| --- | --- | --- | --- |
| 中性 | 静止 | 45% | 45% |
| 开心 | 点头 | 100% | 15% |
| 焦虑 | 摇头 | 10% | 0% |
| 惊讶 | 双手抱头 | 90% | 100% |

默认标准配置和模拟自动。STANDARD 保留融合控制、语音照明请求和休息意图优先级。DEMO 继续显示语音和 Russell 结果，仅由上表组合改变灯光目标。未匹配、短暂漏检和相同组合均不重启渐变。真实人物的表情和动作需要识别器分别确认。

DEMO 在 `config/lighting_config.py` 的 `DEMO_TARGETS` 中设置亮度及相对色温。控制器以 10 Hz 更新目标。实体渐变按单调时间计算 Smoothstep，按两项中较大的百分差 D 计划 2 + 0.04 × D 秒，每次最多 4 个百分点，发送间隔至少 0.16 秒。通信延迟和分开发送可延长实际时间。DP22 使用 10–1000，DP23 使用 0–1000，低暖高冷，需用实灯核对。实体自动下虚拟灯泡根据已应答的控制值更新，回读单独显示。

头部动作使用同一个 Face Landmarker 的旋转矩阵。可在 `config/settings.toml` 的 `[upper]` 调整点头、摇头幅度 `nod`、`shake`（度），主方向比例 `head_dominance`，反转次数 `head_turns`，持续低头角度 `down_angle` 和保持秒数 `down_hold`。角度缺失或方向不明确时不确认点头或摇头。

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
- `config/settings.toml`、`actions.tsv`、`action_rules.toml` 管理人体可见性、活动强度、标签顺序、白名单与几何拒识。动作标签仅记录和展示，可见区域强度参与唤醒度估计。不可见区域标为不可见。
- 半身参数位于 `config/settings.toml` 的 `[upper]`。关键点需在画面内，visibility 和 presence 均至少 0.4。双肩宽至少 30 像素且双髋、膝、踝和至少两个肘腕点有效时进入全身模式。双肩可靠且可见任一肘腕或至少两个头部点时可进入半身模式。其余至少两个有效 COCO 点仅做局部分析。连续 3 帧确认模式，少于两个点立即不可用。半身强度按手腕、肘、肩、头、整体位移的 35/25/15/15/10 加权，仅计有效区域。规则仅用几何与时序证据，捂脸由持续靠近面部估计，鼻尖与肩宽用于检查头姿和人体是否空间匹配。
- `config/live_config.py` 管理人脸采样、ROI 和概率平滑。预览直接裁原图，模型输入单独旋转对齐。漏检 0.3 秒内保留预览，至 0.8 秒尝试重定位。期间不采样、不融合旧表情。超时或连续两次确认异常跳变后重建序列。此机制不做身份识别，同一位置无缝换人仍可能混入短时历史。模型类别顺序在 `src/face/model_factory.py` 中核验。
- `config/audio_config.py` 管理麦克风、语音片段、YAMNet 窗口和声音事件阈值。
- `config/fusion_config.py` 管理 Russell 映射及语义规则。人体、表情、内容、语音情感及韵律的基础权重依次为 35%、25%、20%、20%。环境声音仅辅助。按维度归一化，缺少任一坐标不绘制当前点。5 Hz 融合，标准配置确认 3 秒，最短保持 5 秒。
- `config/lighting_config.py` 管理目标、相对映射、变化率和限频。接口包括 `/api/status`、`/ws/monitor`、`/api/source/control`、`/api/lighting/profile`、`/api/lighting/mode`、`/api/lighting/manual` 和 `/api/lighting/device`。服务仅面向本机，不要暴露到公网。

人体代码与权重来自 HumanActionTest，表情代码与权重来自 FacialExpressionTest，灯具通信适配自 TuyaTest。相关许可见 `src/pose/LICENSE-PYSKL` 与 `src/face/LICENSE-MAE-DFER`。第一轮分析器保留供原有离线演示和测试使用。
