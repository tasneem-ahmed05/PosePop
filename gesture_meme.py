"""Hand detection and saved-pose matching: MediaPipe Tasks, as in Lab 7."""
import time
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

vision = mp.tasks.vision
MODEL = Path(__file__).with_name('gesture_recognizer.task')
THRESHOLD = 0.34


class HandDetector:
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    def __init__(self):
        options = vision.GestureRecognizerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=.55, min_hand_presence_confidence=.55)
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.hands = vision.GestureRecognizer.create_from_options(options)
        self.face, self.tick, self.timestamp = None, 0, -1

    def process(self, frame):
        height, width = frame.shape[:2]
        self.tick += 1
        if self.tick % 4 == 1 and not self.cascade.empty():
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(55, 55))
            self.face = max(faces, key=lambda f: f[2] * f[3]) if len(faces) else None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.timestamp = max(self.timestamp + 1, time.monotonic_ns() // 1_000_000)
        result = self.hands.recognize_for_video(image, self.timestamp)
        hands = result.hand_landmarks or []
        return hands, extract_features(hands, self.face, width, height), self.face

    def close(self):
        self.hands.close()


def extract_features(hands, face, width, height):
    # Wrist origin + hand size, like the lab; retain position for our saved poses.
    rows = []
    for hand in sorted(hands, key=lambda h: h[0].x):
        points = np.array([(p.x * width, p.y * height) for p in hand], dtype=float)
        scale = max(np.linalg.norm(points[9] - points[0]), np.linalg.norm(points[5] - points[17]), 10.)
        shape = ((points - points[0]) / scale).flatten().tolist()
        center = points[[0, 5, 9, 13, 17]].mean(axis=0)
        position = (center / [width, height]).tolist()
        relative = None
        if face is not None:
            x, y, w, h = face
            relative = ((center - [x + w/2, y + h/2]) / max(w, h, 1)).tolist()
        rows.append({'shape': shape, 'pos': position, 'rel': relative})
    return rows


def distance(current, saved):
    if len(current) != len(saved) or not current:
        return float('inf')
    scores = []
    for a, b in zip(current, saved):
        shape = np.sqrt(np.mean((np.array(a['shape']) - b['shape']) ** 2))
        if a['rel'] is not None and b['rel'] is not None:
            position = np.linalg.norm(np.array(a['rel']) - b['rel'])
            scores.append(.65 * shape + .35 * position)
        else:
            position = np.linalg.norm(np.array(a['pos']) - b['pos'])
            scores.append(.65 * shape + 1.4 * position + .035)
    return float(np.mean(scores))


def best_match(current, entries):
    # Average the three closest samples; reject weak or ambiguous matches.
    ranked = []
    for entry in entries:
        scores = sorted(distance(current, sample) for sample in entry['samples'])
        if scores:
            ranked.append((float(np.mean(scores[:3])), entry['id']))
    ranked.sort()
    if not ranked or ranked[0][0] > THRESHOLD:
        return None, None
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < .045:
        return None, ranked[0][0]
    return ranked[0][1], ranked[0][0]


if __name__ == '__main__':
    from meme_gui import run
    run(HandDetector, best_match)
