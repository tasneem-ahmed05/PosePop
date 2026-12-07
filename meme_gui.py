"""Window, recording, and image library. Run gesture_meme.py to start."""
import json
import queue
import shutil
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog
from uuid import uuid4
import cv2
from PIL import Image, ImageTk, ImageSequence
from meme_layout import build_ui, refresh_library, draw_landmarks
from meme_startup import Startup

LIB = Path(__file__).with_name('meme_library')
DB = LIB / 'poses.json'


class App(Startup):
    def __init__(self, root, detector_factory, matcher):
        self.root, self.detector_factory, self.matcher = root, detector_factory, matcher
        LIB.mkdir(exist_ok=True)
        self.entries = json.loads(DB.read_text(encoding='utf-8')) if DB.exists() else []
        self.camera = self.recognizer = None
        self.closed = self.ready = False
        self.startup_stop = threading.Event()
        self.startup_lock = threading.Lock()
        self.startup_messages = queue.Queue()
        self.record = self.candidate = self.active = None
        self.stable = self.anim_idx = 0
        self.last_seen = self.anim_next = self.preview_until = 0.
        self.frames = []
        build_ui(self)
        self.refresh()
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<Escape>', lambda event: self.cancel())
        root.after(0, self.begin_startup)
        root.after(40, self.animate)

    def refresh(self):
        refresh_library(self, LIB)

    def selected(self):
        selection = self.library.selection()
        return next((entry for entry in self.entries if selection and entry['id'] == selection[0]), None)

    def selection_changed(self):
        state = 'normal' if self.selected() and not self.record else 'disabled'
        self.preview_button.configure(state=state)
        self.delete_button.configure(state=state)

    def animate(self):
        if self.closed: return
        self.render_meme(time.monotonic())
        self.root.after(40, self.animate)

    def save(self):
        temp = DB.with_suffix('.tmp'); temp.write_text(json.dumps(self.entries, ensure_ascii=False, indent=2), encoding='utf-8'); temp.replace(DB)


    def start_record(self):
        if not self.ready or self.record: return
        path = filedialog.askopenfilename(title='Choose meme or sticker', filetypes=[('Images and GIFs', '*.png *.jpg *.jpeg *.webp *.gif *.bmp'), ('All files', '*')])
        if not path: return
        try:
            with Image.open(path) as im: im.verify()
        except Exception as exc:
            messagebox.showerror('Image error', str(exc)); return
        name = simpledialog.askstring('Meme name', 'Name this pose / meme:', initialvalue=Path(path).stem, parent=self.root)
        if not name or not name.strip(): return
        self.record = {'source': path, 'name': name.strip(), 'start': time.monotonic()+3, 'samples': [], 'count': None, 'last_sample': 0.}
        self.preview_until = 0.
        self.selection_changed()
        self.candidate = None; self.stable = 0; self.show(None)


    def record_frame(self, current, now):
        r = self.record
        if now < r['start']:
            self.status.set(f"Get into your pose: {int(r['start']-now)+1} seconds..."); return
        if now > r['start'] + 7:
            self.record = None; self.selection_changed(); self.status.set('Recording failed. Keep all hands visible and try again.'); return
        if current and now-r['last_sample'] >= .085:
            if r['count'] is None: r['count'] = len(current)
            if len(current) == r['count']:
                r['samples'].append(current); r['last_sample'] = now
        self.status.set(f"Hold the same pose: {len(r['samples'])}/18 samples")
        if len(r['samples']) < 18: return
        identifier = uuid4().hex
        target = LIB / (identifier + Path(r['source']).suffix.lower())
        try:
            shutil.copy2(r['source'], target)
            self.entries.append({'id': identifier, 'name': r['name'], 'file': target.name, 'samples': r['samples']})
            self.save(); self.refresh()
        except Exception as exc:
            self.entries = [e for e in self.entries if e['id'] != identifier]
            target.unlink(missing_ok=True)
            self.status.set(f'Save failed: {exc}'); self.record = None; self.selection_changed(); return
        self.record = None; self.selection_changed(); self.status.set('Saved. Repeat the pose to trigger your meme.')
        self.library.selection_set(identifier)
        self.library.see(identifier)
        self.candidate = None; self.stable = 0


    def delete(self):
        entry = self.selected()
        if self.record or not entry: return
        if not messagebox.askyesno('Delete', f"Delete {entry['name']}?", parent=self.root): return
        self.entries.remove(entry); self.save(); (LIB / entry['file']).unlink(missing_ok=True); self.refresh()
        if self.active == entry['id']: self.show(None)


    def preview(self):
        entry = self.selected()
        if entry and not self.record:
            self.show(entry['id'])
            self.preview_until = time.monotonic() + 3
            self.last_seen = self.preview_until
            if self.ready: self.status.set(f"Preview: {entry['name']}")


    def cancel(self):
        self.record = self.candidate = None
        self.stable = self.preview_until = 0
        self.show(None)
        self.selection_changed()
        if self.ready: self.status.set('Ready. Show a saved pose.')


    def show(self, identifier):
        if identifier == self.active: return
        self.active = identifier; self.frames = []; self.anim_idx = 0; self.anim_next = 0.
        self.meme_label.config(image='', text='Show a saved pose\nor preview a meme below'); self.meme_label.image = None
        if identifier is None: return
        entry = next((e for e in self.entries if e['id'] == identifier), None)
        if not entry: return
        try:
            with Image.open(LIB / entry['file']) as im:
                for f in ImageSequence.Iterator(im):
                    image = f.convert('RGBA'); image.thumbnail((900, 900))
                    self.frames.append((image, max(40, f.info.get('duration', 100) or 100)/1000))
        except Exception as exc:
            self.status.set(f'Cannot open meme: {exc}'); self.active = None


    def render_meme(self, now):
        if not self.frames or now < self.anim_next: return
        image, duration = self.frames[self.anim_idx]
        image = image.copy(); image.thumbnail((max(1, self.meme_panel.winfo_width()-12), max(1, self.meme_panel.winfo_height()-12)))
        photo = ImageTk.PhotoImage(image); self.meme_label.config(image=photo, text=''); self.meme_label.image = photo
        self.anim_idx = (self.anim_idx+1) % len(self.frames); self.anim_next = now+duration


    def update(self):
        if self.closed: return
        now = time.monotonic()
        ok, frame = self.camera.read()
        if not ok:
            self.status.set('Camera unavailable.'); self.root.after(250, self.update); return
        frame = cv2.flip(frame, 1); h, w = frame.shape[:2]
        hands, current, face = self.recognizer.process(frame)
        for hand in hands: draw_landmarks(frame, hand, self.recognizer.connections)
        if face is not None:
            x, y, fw, fh = map(int, face)
            cv2.rectangle(frame, (x, y), (x+fw, y+fh), (220, 180, 30), 1)
        cv2.putText(frame, f'Hands: {len(hands)} | Face: {"yes" if face is not None else "no"}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0), 2)
        if self.record:
            self.record_frame(current, now)
        elif now >= self.preview_until:
            match, score = self.matcher(current, self.entries)
            self.stable = self.stable+1 if match and match == self.candidate else (1 if match else 0)
            self.candidate = match
            if match and self.stable >= 5:
                self.last_seen = now
                if self.active != match:
                    self.show(match)
                    name = next(e['name'] for e in self.entries if e['id']==match)
                    self.status.set(f'Matched: {name}')
            elif self.active and now-self.last_seen > .9:
                self.show(None); self.status.set('Ready. Show a saved pose.')
        scale = min(max(1,self.cam_panel.winfo_width())/w, max(1,self.cam_panel.winfo_height())/h)
        frame = cv2.resize(frame,(max(1,int(w*scale)),max(1,int(h*scale))))
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
        self.cam_label.config(image=photo, text=''); self.cam_label.image = photo
        self.root.after(30, self.update)


def run(detector_factory, matcher):
    root = tk.Tk()
    App(root, detector_factory, matcher)
    root.mainloop()
