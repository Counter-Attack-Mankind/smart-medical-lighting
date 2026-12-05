
import cv2
import time

CAMERA_INDEX = 1
WIDTH = 1920
HEIGHT = 1080
FPS = 30

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("摄像头打开失败")

# ==================== 采集参数配置 ====================

mjpg = cv2.VideoWriter_fourcc(*"MJPG")

cap.set(cv2.CAP_PROP_FOURCC, mjpg)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FPS)

# 关键修改：最后再次设置 MJPG
success = cap.set(cv2.CAP_PROP_FOURCC, mjpg)

print("MJPG 设置返回值:", success)

# ==================== 参数验证 ====================

fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
codec = "".join(
    chr((fourcc >> (8 * i)) & 0xFF)
    for i in range(4)
)

print("采集后端:", cap.getBackendName())
print("视频编码:", repr(codec))
print("实际宽度:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("实际高度:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("配置帧率:", cap.get(cv2.CAP_PROP_FPS))

# ==================== 视频测试 ====================

count = 0
actual_fps = 0.0
start = time.perf_counter()

try:
    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        read_ms = (time.perf_counter() - t0) * 1000

        if not ret:
            print("视频读取失败")
            break

        count += 1
        elapsed = time.perf_counter() - start

        if elapsed >= 1.0:
            actual_fps = count / elapsed
            print(
                f"FPS: {actual_fps:.2f}, "
                f"Read: {read_ms:.1f} ms"
            )
            count = 0
            start = time.perf_counter()

        display = cv2.resize(frame, (960, 540))

        cv2.putText(
            display,
            f"{codec} | FPS: {actual_fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )

        cv2.imshow("Logitech Camera Test", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    pass

finally:
    cap.release()
    cv2.destroyAllWindows()
