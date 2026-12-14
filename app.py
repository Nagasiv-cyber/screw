import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time
import cv2
import numpy as np

from detector import ROI_X1, ROI_X2, ROI_Y1, ROI_Y2, ScrewONNXDetector, ScrewTracker

PORT = int(os.environ.get("PORT", "7860"))
MODEL_PATH = os.environ.get("MODEL_PATH", "best_seg_v6.onnx" if os.path.exists("best_seg_v6.onnx") else "best_v5.onnx")

DETECTOR = ScrewONNXDetector(MODEL_PATH, imgsz=640)
TRACKERS = {}
TRACKER_LOCK = threading.Lock()


def get_tracker(session_id):
    with TRACKER_LOCK:
        if session_id not in TRACKERS:
            TRACKERS[session_id] = ScrewTracker(confirm_hits=3, max_missed=12)
        return TRACKERS[session_id]


def decode_image(data_url):
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


class CloudHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, data, code=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
            with open(html_path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/health":
            self._send_json({"status": "ok", "model": os.path.basename(MODEL_PATH)})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/detect_frame":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json({"error": "Invalid JSON"}, 400)
            return

        sid = str(payload.get("session_id", "default"))
        tracker = get_tracker(sid)
        if payload.get("reset_tracker"):
            tracker.reset()

        img_b64 = payload.get("image")
        if not img_b64:
            self._send_json({"ok": True, "confirmed_count": int(tracker.confirmed_total)})
            return

        frame = decode_image(img_b64)
        if frame is None:
            self._send_json({"error": "Could not decode image"}, 400)
            return

        t0 = time.time()
        h, w = frame.shape[:2]
        use_roi = bool(payload.get("use_roi", True))
        if use_roi:
            rx1, ry1 = int(w * ROI_X1), int(h * ROI_Y1)
            rx2, ry2 = int(w * ROI_X2), int(h * ROI_Y2)
            roi = frame[ry1:ry2, rx1:rx2]
        else:
            rx1, ry1, rx2, ry2 = 0, 0, w, h
            roi = frame

        conf = float(payload.get("conf", 0.25))
        freeze_on_hand = bool(payload.get("freeze_on_hand", True))
        use_tracker = bool(payload.get("use_tracker", True))

        raw_count, hand_present, items = DETECTOR.process_roi(roi, conf_thresh=conf)

        if use_tracker:
            if hand_present and freeze_on_hand:
                confirmed_count = int(tracker.confirmed_total)
                out_boxes = []
            else:
                tracked = tracker.update(items)
                confirmed_count = int(tracker.confirmed_total)
                out_boxes = []
                for (bx1, by1, bx2, by2, c, sc, tid, confd, poly) in tracked:
                    shifted_poly = [[int(rx1 + px), int(ry1 + py)] for (px, py) in poly] if poly else None
                    out_boxes.append([int(rx1 + bx1), int(ry1 + by1), int(rx1 + bx2), int(ry1 + by2), round(float(c), 2), int(sc), tid, bool(confd), shifted_poly])
        else:
            confirmed_count = int(raw_count)
            out_boxes = []
            for i, (bx1, by1, bx2, by2, c, sc, poly) in enumerate(items):
                shifted_poly = [[int(rx1 + px), int(ry1 + py)] for (px, py) in poly] if poly else None
                out_boxes.append([int(rx1 + bx1), int(ry1 + by1), int(rx1 + bx2), int(ry1 + by2), round(float(c), 2), int(sc), i + 1, True, shifted_poly])

        ms = round((time.time() - t0) * 1000.0, 1)
        self._send_json({
            "confirmed_count": confirmed_count,
            "raw_count": int(raw_count),
            "hand_present": bool(hand_present),
            "roi": [rx1, ry1, rx2, ry2],
            "boxes": out_boxes,
            "ms": ms,
        })


def main():
    server = ThreadingHTTPServer(("0.0.0.0", PORT), CloudHandler)
    print(f"Screw Counter Cloud App listening on http://0.0.0.0:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
