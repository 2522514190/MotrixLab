# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Background policy trace, video recording and browser preview on PC2."""

import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

PAGE = b"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>G1 depth preview</title><style>
body{background:#14191e;color:#edf2f7;font:16px system-ui;margin:32px}
img{width:min(100%,1168px);height:auto;display:block;background:#212932}
</style><h1>G1 depth preview</h1><p id="status" role="status">Waiting for camera</p>
<img id="depth" alt="Source depth and actual policy input">
<script>
const image=document.querySelector('#depth'), statusLine=document.querySelector('#status');
async function refresh(){
  try {
    const res=await fetch('/depth.jpg',{cache:'no-store'});
    if(!res.ok)throw Error();
    const current=URL.createObjectURL(await res.blob()), old=image.src;
    image.src=current;
    if(old.startsWith('blob:'))URL.revokeObjectURL(old);
    statusLine.textContent=res.headers.get('X-Depth-Status');
  } catch {statusLine.textContent='Preview unavailable';}
  setTimeout(refresh,200);
}refresh();</script></html>"""


class Record:
    def __init__(self, directory, camera, bind, port):
        self.directory = directory
        self.camera = camera
        self.bind = bind
        self.port = port
        self.queue = queue.Queue(maxsize=256)
        self.done = threading.Event()
        self.phase = "prepare"
        self.preview = None
        self.error = None
        self.used = None

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        cv2.setNumThreads(1)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                snapshot = owner.preview
                if self.path == "/":
                    kind, payload = "text/html; charset=utf-8", PAGE
                elif self.path == "/depth.jpg":
                    if snapshot is None:
                        self.send_error(503)
                        return
                    kind, payload = "image/jpeg", snapshot[0]
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                if self.path == "/depth.jpg":
                    self.send_header("X-Depth-Status", snapshot[1])
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer((self.bind, self.port), Handler)
        self.http_thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.worker = threading.Thread(target=self._record)
        self.http_thread.start()
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.http.shutdown()
        self.http.server_close()
        self.http_thread.join()
        self.worker.join()

    def check(self):
        if self.error is not None:
            raise RuntimeError(f"Recording failed: {self.error}") from self.error

    def tick(self, policy, frame, state, action, target, *, sim_target=None):
        self.check()
        phase = "final_hold" if policy.holding else "playback"
        self.phase = phase
        self.used = frame
        age_s = frame.age_s
        info = dict(
            tick=policy.tick,
            phase=phase,
            ref=policy.ref,
            frame=frame.number,
            camera_ms=frame.camera_ms,
            arrival_ns=frame.arrival_ns,
            tick_ns=time.monotonic_ns(),
            depth_age_ms=None if age_s is None else age_s * 1000,
            depth_source=frame.source,
        )
        if sim_target is not None:
            info["sim_target"] = sim_target.tolist()
        try:
            self.queue.put_nowait((info, frame.model, state, action, target))
        except queue.Full as error:
            raise RuntimeError("Recorder fell behind; policy trace queue is full") from error

    def _record(self):
        try:
            self._write()
        except Exception as error:
            self.error = error

    def _write(self):
        video = cv2.VideoWriter(str(self.directory / "depth.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 5, (1168, 512))
        try:
            if not video.isOpened():
                raise RuntimeError("OpenCV could not open MJPG video writer")
            next_image = time.monotonic()
            with (
                (self.directory / "ticks.jsonl").open("w", buffering=1) as log,
                (self.directory / "depth.f32").open("wb") as depths,
            ):
                while not self.done.is_set() or not self.queue.empty():
                    try:
                        info, depth, state, action, target = self.queue.get(timeout=0.02)
                    except queue.Empty:
                        pass
                    else:
                        depths.write(depth.astype("<f4", copy=False).tobytes())
                        info.update(state=state.tolist(), action=action.tolist(), target=target.tolist())
                        log.write(json.dumps(info, separators=(",", ":")) + "\n")
                    now = time.monotonic()
                    if now >= next_image:
                        next_image = now + 0.2
                        frame = self.used if self.phase in {"playback", "final_hold"} else self.camera.latest
                        if frame is not None:
                            image, status = self._image(frame)
                            video.write(image)
                            success, jpeg = cv2.imencode(".jpg", image)
                            if success:
                                self.preview = jpeg.tobytes(), status
        finally:
            video.release()

    def _image(self, frame):
        lens = self.camera.lens

        def color(meters, valid):
            values = ((1.0 - np.clip(meters / lens["far"], 0, 1)) * 255).astype(np.uint8)
            colored = cv2.applyColorMap(values, cv2.COLORMAP_TURBO)
            colored[~valid] = 0
            return colored

        valid_raw = frame.raw < lens["far"] if frame.source == "mujoco" else frame.raw > 0
        raw = color(frame.raw.astype(np.float32) * frame.scale, valid_raw)
        if frame.source == "mujoco":
            raw = cv2.resize(raw, (640, 480), interpolation=cv2.INTER_NEAREST)
        model = color(frame.model[0, 0] * lens["far"], frame.model[0, 0] < 1)
        model = cv2.resize(model, (320, 240), interpolation=cv2.INTER_NEAREST)
        canvas = np.zeros((512, 1168, 3), np.uint8)
        canvas[32:, : raw.shape[1]] = raw
        canvas[32:272, 848:] = model
        source_label = "MuJoCo depth before noise (64 x 48)" if frame.source == "mujoco" else "Raw depth 848 x 480"
        for x, text in [(10, source_label), (858, "Policy input 64 x 48")]:
            cv2.putText(canvas, text, (x, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        age_s = frame.age_s
        status = f"{self.phase} | {frame.source} depth #{frame.number}"
        if age_s is not None:
            status += f" | age {age_s * 1000:.0f} ms"
        cv2.putText(canvas, self.phase, (858, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        return canvas, status
