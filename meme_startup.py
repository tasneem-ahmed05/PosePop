"""Background startup and cleanup; separate from the hand-detection lesson."""
import queue
import sys
import threading
import time
import urllib.request
from pathlib import Path
from uuid import uuid4
import cv2

MODEL = Path(__file__).with_name('gesture_recognizer.task')
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/gesture_recognizer/'
             'gesture_recognizer/float16/1/gesture_recognizer.task')


def download_model(stop, report):
    """Download atomically, with bounded network waits and cancellation."""
    if MODEL.exists() and MODEL.stat().st_size:
        return
    temp = MODEL.with_name(f'{MODEL.stem}.{uuid4().hex}.download')
    report('Downloading MediaPipe hand model (first run)...')
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=20) as response, temp.open('wb') as output:
            total = int(response.headers.get('Content-Length', 0))
            received = 0
            started = time.monotonic()
            while True:
                if stop.is_set():
                    raise InterruptedError('Startup cancelled.')
                if time.monotonic() - started > 180:
                    raise TimeoutError('Model download took too long. Check your connection and retry.')
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                received += len(chunk)
                progress = f'{received / total:.0%}' if total else f'{received / 1048576:.1f} MB'
                report(f'Downloading MediaPipe hand model: {progress}')
            if not received or (total and received != total):
                raise RuntimeError('Incomplete model download. Check your connection and retry.')
        if stop.is_set():
            raise InterruptedError('Startup cancelled.')
        temp.replace(MODEL)
    finally:
        temp.unlink(missing_ok=True)



class Startup:
    def begin_startup(self):
        if self.closed or self.ready or (hasattr(self, 'startup_thread') and self.startup_thread.is_alive()):
            return
        self.retry_button.configure(state='disabled')
        self.status.set('Starting camera and hand recognition...')
        self.startup_thread = threading.Thread(target=self.initialize_devices, daemon=True)
        self.startup_thread.start()
        self.root.after(50, self.poll_startup)


    def initialize_devices(self):
        # This worker must never call Tk; only the main thread handles widgets.
        camera = recognizer = None
        report = lambda text: self.startup_messages.put(('status', text))
        try:
            download_model(self.startup_stop, report)
            if self.startup_stop.is_set(): return
            report('Loading hand recognition model...')
            recognizer = self.detector_factory()
            if self.startup_stop.is_set(): return
            report('Opening webcam...')
            camera = cv2.VideoCapture(0, cv2.CAP_DSHOW) if sys.platform == 'win32' else cv2.VideoCapture(0)
            if not camera.isOpened():
                raise RuntimeError('Cannot open webcam. Close other apps using the camera.')
            # Transfer ownership atomically so closing during startup cannot leak devices.
            with self.startup_lock:
                if self.startup_stop.is_set(): return
                self.camera, self.recognizer = camera, recognizer
                camera = recognizer = None
        except Exception as exc:
            self.startup_messages.put(('error', str(exc)))
        finally:
            try:
                if camera is not None: camera.release()
            finally:
                if recognizer is not None: recognizer.close()


    def poll_startup(self):
        if self.closed: return
        # Read completion before draining messages, so the final error is never missed.
        finished = not self.startup_thread.is_alive()
        while True:
            try:
                kind, text = self.startup_messages.get_nowait()
            except queue.Empty:
                break
            self.status.set(f'Startup failed: {text} Click Retry startup.' if kind == 'error' else text)
        if not finished:
            self.root.after(50, self.poll_startup)
        elif self.camera is not None:
            self.ready = True
            for button in self.action_buttons:
                button.configure(state='normal')
            self.status.set('Ready. Add a meme and record your pose.')
            self.root.after(30, self.update)
        else:
            self.retry_button.configure(state='normal')


    def close(self):
        if self.closed: return
        self.closed = True
        with self.startup_lock:
            self.startup_stop.set()
            camera, recognizer = self.camera, self.recognizer
            self.camera = self.recognizer = None
        try:
            try:
                if camera is not None: camera.release()
            finally:
                if recognizer is not None: recognizer.close()
        finally:
            self.root.destroy()
