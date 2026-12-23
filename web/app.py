"""Local FastAPI dashboard for the shared perception runtime."""

import asyncio
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool, StrictInt

from config import system_config as cfg
from src.system.perception_system import PerceptionSystem
from src.system.media_source import MediaFileSource


BASE_DIR = Path(__file__).resolve().parent


class ProfileRequest(BaseModel):
    profile: Literal["STANDARD", "DEMO"]


class LightingModeRequest(BaseModel):
    mode: Literal["manual", "automatic", "physical"]


class ManualLightingRequest(BaseModel):
    lux: int = Field(
        ge=cfg.MIN_SIMULATED_LUX,
        le=cfg.MAX_SIMULATED_LUX,
    )


class SourceRequest(BaseModel):
    type: Literal["live"]


class PlaybackRequest(BaseModel):
    action: Literal["play", "pause", "replay", "stop", "seek"]
    seconds: float | None = Field(None, ge=0)


class DeviceRequest(BaseModel):
    key: Literal["power", "brightness", "temperature"]
    value: StrictBool | StrictInt


def create_app(perception_system=None, manage_lifespan=True):
    system = perception_system or PerceptionSystem()

    @asynccontextmanager
    async def lifespan(_app):
        if manage_lifespan:
            # Limit CPU work pools once, before the parallel vision workers start.
            import cv2
            import torch
            cv2.setNumThreads(cfg.VISION_CPU_THREADS)
            torch.set_num_threads(cfg.VISION_CPU_THREADS)
            await asyncio.to_thread(system.start)
        try:
            yield
        finally:
            if manage_lifespan:
                await asyncio.to_thread(system.stop)

    application = FastAPI(
        title="Smart Medical Lighting",
        version="0.6.0",
        lifespan=lifespan,
    )
    application.state.perception_system = system
    application.mount(
        "/static",
        StaticFiles(directory=BASE_DIR / "static"),
        name="static",
    )

    @application.get("/")
    async def index():
        return FileResponse(BASE_DIR / "templates" / "index.html")

    @application.get("/api/status")
    async def status():
        return system.snapshot()

    async def mjpeg_stream(module):
        interval = 1.0 / cfg.MJPEG_TARGET_HZ
        previous = None
        while True:
            jpeg, _version = system.get_jpeg(module)
            if jpeg is previous:
                await asyncio.sleep(interval)
                continue
            previous = jpeg
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Cache-Control: no-cache\r\n"
                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                + jpeg
                + b"\r\n"
            )
            await asyncio.sleep(interval)

    @application.get("/video/pose")
    async def pose_video():
        return StreamingResponse(
            mjpeg_stream("pose"),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @application.get("/video/face")
    async def face_video():
        return StreamingResponse(
            mjpeg_stream("face"),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @application.websocket("/ws/monitor")
    async def monitor(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                await websocket.send_json(system.snapshot())
                await asyncio.sleep(1.0 / cfg.WEBSOCKET_TARGET_HZ)
        except (WebSocketDisconnect, RuntimeError):
            pass

    @application.post("/api/lighting/profile")
    async def set_profile(request: ProfileRequest):
        return {"lighting": system.set_lighting_profile(request.profile)}

    @application.post("/api/lighting/mode")
    async def set_lighting_mode(request: LightingModeRequest):
        try:
            return {"lighting": system.set_lighting_mode(request.mode)}
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @application.post("/api/lighting/manual")
    async def set_manual_lighting(request: ManualLightingRequest):
        try:
            return {"lighting": system.set_manual_lux(request.lux)}
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @application.post("/api/lighting/device")
    def device(request: DeviceRequest):
        key, value = request.key, request.value
        if key == "power":
            valid = type(value) is bool
        else:
            valid = type(value) is int and int(key == "brightness") <= value <= 100
        if not valid:
            raise HTTPException(422, "电源需布尔值，亮度 1–100，色温 0–100")
        try:
            system.lighting_controller.bridge.manual(key, value)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"accepted": True}

    @application.post("/api/source/live")
    async def use_live_source(_request: SourceRequest):
        return {"source": await asyncio.to_thread(system.select_source, "live")}

    @application.post("/api/source/upload")
    async def upload_source(request: Request, kind: Literal["video", "image"], filename: str):
        suffix = Path(filename).suffix.lower()
        allowed = MediaFileSource.VIDEO_EXTENSIONS if kind == "video" else MediaFileSource.IMAGE_EXTENSIONS
        if suffix not in allowed:
            raise HTTPException(status_code=415, detail="unsupported media extension")
        upload_dir = BASE_DIR.parent / ".temp" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        target = upload_dir / f"{uuid.uuid4().hex}{suffix}"
        with target.open("wb") as output:
            async for chunk in request.stream():
                output.write(chunk)
        try:
            source = await asyncio.to_thread(system.select_source, kind, target, True, Path(filename).name)
        except Exception as error:
            target.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(error)) from error
        return {"source": source}

    @application.post("/api/source/control")
    async def control_source(request: PlaybackRequest):
        try:
            return {"source": await asyncio.to_thread(system.control_source, request.action, request.seconds)}
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @application.get("/api/source/audio")
    async def source_audio(revision: int):
        try:
            path = system.playback_media_path(revision)
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    return application


app = create_app()
