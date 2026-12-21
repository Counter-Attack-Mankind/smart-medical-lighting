"""Short local integration check. No device control requests."""
import threading
import time
from urllib.request import urlopen
import json
import uvicorn
from websockets.sync.client import connect


def main():
    server = uvicorn.Server(uvicorn.Config("web.app:app", host="127.0.0.1", port=8000))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        deadline = time.monotonic() + 120
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("Dashboard startup failed")
            time.sleep(.2)
        with urlopen("http://127.0.0.1:8000/", timeout=5) as page:
            assert page.status == 200
        with connect("ws://127.0.0.1:8000/ws/monitor", proxy=None) as ws:
            time.sleep(4)
            for _ in range(35):
                data = json.loads(ws.recv(timeout=5))
            assert data["lighting"]["mode"] == "automatic"
            print("System", data["system"]["status"], data["system"]["errors"])
            print("Performance", data["system"]["performance"])
            print("Lamp connected", data["lighting"]["device"]["connected"])
            for name in ("pose", "face", "audio"):
                print(name, "available", data[name]["available"])
    finally:
        server.should_exit = True
        thread.join()


if __name__ == "__main__":
    main()
