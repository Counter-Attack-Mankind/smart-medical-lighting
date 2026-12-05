
import cv2
import sounddevice as sd
import numpy as np
import wave
import time
from pathlib import Path

# ==================== 参数配置 ====================

CAMERA_INDEX = 1
MIC_INDEX = None

WIDTH = 1920
HEIGHT = 1080
FPS = 30

OUTPUT_DIR = Path(__file__).resolve().parent / "test_output"
OUTPUT_DIR.mkdir(exist_ok=True)

audio_level = 0.0
audio_frames = []

# ==================== 麦克风检测 ====================

print("\n========== 音频设备列表 ==========")
print(sd.query_devices())

if MIC_INDEX is None:
    candidates = []

    for i, device in enumerate(sd.query_devices()):
        name = device["name"].lower()

        if device["max_input_channels"] > 0:
            if "c920" in name or "logitech" in name:
                candidates.append(i)

    if not candidates:
        raise RuntimeError(
            "未检测到罗技麦克风，请检查是否已通过 Logi Tune 启用。"
        )

    MIC_INDEX = candidates[0]

mic_info = sd.query_devices(MIC_INDEX, "input")
SAMPLE_RATE = int(mic_info["default_samplerate"])

print("\n当前麦克风：", mic_info["name"])
print("设备索引：", MIC_INDEX)
print("采样率：", SAMPLE_RATE)

# ==================== 音频采集 ====================

def audio_callback(indata, frames, time_info, status):
    global audio_level

    if status:
        print(status)

    audio_level = float(
        np.sqrt(np.mean(indata ** 2))
    )

    audio_frames.append(indata.copy())


# ==================== 视频采集 ====================

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("摄像头打开失败，请检查 CAMERA_INDEX。")

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FPS)

print("\n========== 摄像头参数 ==========")
print("设备索引：", CAMERA_INDEX)
print("采集宽度：", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("采集高度：", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("配置帧率：", cap.get(cv2.CAP_PROP_FPS))

print("\n按 Q 退出测试并保存录音。")

# ==================== 联合采集 ====================

frame_count = 0
actual_fps = 0.0
start_time = time.perf_counter()

try:
    with sd.InputStream(
        device=MIC_INDEX,
        channels=1,
        samplerate=SAMPLE_RATE,
        dtype="float32",
        callback=audio_callback
    ):

        while True:
            ret, frame = cap.read()

            if not ret:
                print("视频帧读取失败")
                break

            frame_count += 1
            elapsed = time.perf_counter() - start_time

            if elapsed >= 1.0:
                actual_fps = frame_count / elapsed
                frame_count = 0
                start_time = time.perf_counter()

            # 缩小显示画面，不改变原始采集分辨率
            display = cv2.resize(frame, (960, 540))

            # 计算相对音量
            db = 20 * np.log10(max(audio_level, 1e-8))
            volume = np.clip((db + 60) / 60, 0, 1)

            # 绘制信息区域
            cv2.rectangle(
                display, (10, 10), (410, 150),
                (30, 30, 30), -1
            )

            cv2.putText(
                display, "Logitech C920 Audio/Video Test",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1
            )

            cv2.putText(
                display, f"FPS: {actual_fps:.1f}",
                (20, 65), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

            cv2.putText(
                display, f"MIC: {db:.1f} dBFS",
                (20, 95), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2
            )

            # 绘制音量条
            cv2.rectangle(
                display, (20, 110), (390, 135),
                (100, 100, 100), 2
            )

            bar_width = int(volume * 366)

            if bar_width > 0:
                cv2.rectangle(
                    display,
                    (22, 112),
                    (22 + bar_width, 133),
                    (0, 255, 0), -1
                )

            cv2.imshow("Logitech Test", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

except KeyboardInterrupt:
    pass

finally:
    cap.release()
    cv2.destroyAllWindows()

    # 保存录音
    if audio_frames:
        audio = np.concatenate(audio_frames, axis=0)

        audio_int16 = (
            np.clip(audio, -1, 1) * 32767
        ).astype(np.int16)

        output_file = OUTPUT_DIR / "microphone_test.wav"

        with wave.open(str(output_file), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_int16.tobytes())

        print("\n录音保存至：", output_file)
        print("录音时长：", len(audio) / SAMPLE_RATE, "秒")

    print("测试结束。")
