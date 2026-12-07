"""Dark Tkinter layout and thumbnail list; no detection logic."""
import tkinter as tk
from tkinter import ttk
import cv2
from PIL import Image, ImageTk


def build_ui(app):
    root = app.root
    root.title('Gesture Meme Studio')
    root.geometry('1180x780')
    root.minsize(860, 620)
    root.configure(bg='#09090b')
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('TButton', font=('Segoe UI', 10), padding=(14, 8), background='#27272e', foreground='#f1f1f5', borderwidth=0)
    style.map('TButton', background=[('active', '#383842')], foreground=[('disabled', '#92929f')])
    for name, color, active in [('Accent', '#2563eb', '#1d4ed8'), ('Delete', '#b42337', '#951c2e')]:
        style.configure(f'{name}.TButton', background=color, foreground='white')
        style.map(f'{name}.TButton', background=[('disabled', '#27272e'), ('active', active)], foreground=[('disabled', '#92929f')])
    style.configure('Treeview', font=('Segoe UI', 10), rowheight=58, background='#111114', fieldbackground='#111114', foreground='#f1f1f5', borderwidth=0)
    style.configure('Treeview.Heading', font=('Segoe UI', 10, 'bold'), background='#27272e', foreground='#d4d4df', padding=7)
    style.map('Treeview', background=[('selected', '#254b83')], foreground=[('selected', '#ffffff')])
    style.map('Treeview.Heading', background=[('active', '#383842')])
    style.configure('Vertical.TScrollbar', background='#383842', troughcolor='#111114', arrowcolor='#d4d4df', bordercolor='#303039')
    style.map('Vertical.TScrollbar', background=[('active', '#50505c')])
    header = tk.Frame(root, bg='#09090b')
    header.pack(fill='x', padx=22, pady=(10, 6))
    tk.Label(header, text='Gesture Meme Studio', bg='#09090b', fg='#fafafa', font=('Segoe UI', 21, 'bold')).pack(anchor='w')
    tk.Label(header, text='Save a pose. Show your meme.', bg='#09090b', fg='#b1b1bf', font=('Segoe UI', 10)).pack(anchor='w')
    toolbar = tk.Frame(root, bg='#09090b')
    toolbar.pack(fill='x', padx=22)
    app.add_button = ttk.Button(toolbar, text='+  Add meme & record pose', command=app.start_record, style='Accent.TButton', state='disabled')
    app.add_button.pack(side='left')
    app.clear_button = ttk.Button(toolbar, text='Cancel / clear', command=app.cancel, state='disabled')
    app.clear_button.pack(side='left', padx=8)
    app.retry_button = ttk.Button(toolbar, text='Retry startup', command=app.begin_startup, state='disabled')
    app.retry_button.pack(side='right')
    app.action_buttons = [app.add_button, app.clear_button]
    app.status = tk.StringVar(value='Starting camera and hand recognition...')
    tk.Label(root, textvariable=app.status, bg='#09090b', fg='#93bbff', font=('Segoe UI', 10), anchor='w', wraplength=810).pack(fill='x', padx=24, pady=(6, 8))
    panels = tk.Frame(root, bg='#09090b')
    panels.pack(fill='both', expand=True, padx=18)
    panels.columnconfigure((0, 1), weight=1, uniform='panel')
    panels.rowconfigure(1, weight=1)
    for column, title in enumerate(('LIVE CAMERA', 'MEME PREVIEW')):
        tk.Label(panels, text=title, bg='#09090b', fg='#b1b1bf', font=('Segoe UI', 10, 'bold')).grid(row=0, column=column, sticky='w', padx=6, pady=(0, 6))
    app.cam_panel = tk.Frame(panels, bg='#101014', highlightbackground='#303039', highlightthickness=1)
    app.meme_panel = tk.Frame(panels, bg='#111114', highlightbackground='#303039', highlightthickness=1)
    for column, panel in enumerate((app.cam_panel, app.meme_panel)):
        panel.grid(row=1, column=column, sticky='nsew', padx=5)
    app.cam_label = tk.Label(app.cam_panel, text='Camera starts when setup is ready', bg='#101014', fg='#b1b1bf', font=('Segoe UI', 12))
    app.meme_label = tk.Label(app.meme_panel, text='Show a saved pose\nor preview a meme below', bg='#111114', fg='#b1b1bf', font=('Segoe UI', 15))
    for label in (app.cam_label, app.meme_label):
        label.place(relx=.5, rely=.5, anchor='center')
    library = tk.Frame(root, bg='#111114', highlightbackground='#303039', highlightthickness=1)
    library.pack(fill='x', padx=23, pady=(10, 10))
    actions = tk.Frame(library, bg='#111114')
    actions.pack(fill='x', padx=12, pady=6)
    app.library_title = tk.StringVar(value='Saved memes')
    tk.Label(actions, textvariable=app.library_title, bg='#111114', fg='#fafafa', font=('Segoe UI', 12, 'bold')).pack(side='left')
    app.delete_button = ttk.Button(actions, text='Delete meme', command=app.delete, style='Delete.TButton', state='disabled')
    app.delete_button.pack(side='right')
    app.preview_button = ttk.Button(actions, text='Preview image', command=app.preview, state='disabled')
    app.preview_button.pack(side='right', padx=8)
    table = tk.Frame(library, bg='#111114')
    table.pack(fill='x', padx=12)
    app.library = ttk.Treeview(table, columns=('hands', 'samples'), show='tree headings', height=2, selectmode='browse')
    for column, label, width in [('#0', 'Image / name', 460), ('hands', 'Hands', 90), ('samples', 'Samples', 90)]:
        app.library.heading(column, text=label, anchor='w')
        app.library.column(column, width=width, minwidth=70, stretch=column == '#0')
    scrollbar = ttk.Scrollbar(table, orient='vertical', command=app.library.yview)
    app.library.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side='right', fill='y')
    app.library.pack(side='left', fill='x', expand=True)
    app.library.tag_configure('alternate', background='#19191f')
    app.library.bind('<<TreeviewSelect>>', lambda event: app.selection_changed())
    app.library.bind('<Double-1>', lambda event: app.preview())
    tk.Label(library, text='Select a row to preview or delete. Double-click to preview the image.', bg='#111114', fg='#b1b1bf', font=('Segoe UI', 9)).pack(anchor='w', padx=14, pady=8)


def refresh_library(app, folder):
    selected = app.library.selection()
    app.library.delete(*app.library.get_children())
    app.thumbnails = []
    for index, entry in enumerate(app.entries):
        thumbnail = Image.new('RGB', (46, 46), '#27272e')
        try:
            with Image.open(folder / entry['file']) as source:
                small = source.convert('RGBA')
                small.thumbnail((46, 46))
                thumbnail.paste(small, ((46-small.width)//2, (46-small.height)//2), small)
        except (OSError, ValueError):
            pass
        photo = ImageTk.PhotoImage(thumbnail, master=app.root)
        app.thumbnails.append(photo)
        app.library.insert('', 'end', iid=entry['id'], text='  ' + entry['name'], image=photo,
                           values=(len(entry['samples'][0]), len(entry['samples'])), tags=('alternate',) if index % 2 else ())
    if selected and app.library.exists(selected[0]):
        app.library.selection_set(selected[0])
    app.library_title.set(f'Saved memes ({len(app.entries)})')
    app.selection_changed()


def draw_landmarks(frame, landmarks, connections):
    height, width = frame.shape[:2]
    points = [(int(p.x * width), int(p.y * height)) for p in landmarks]
    for edge in connections:
        cv2.line(frame, points[edge.start], points[edge.end], (25, 200, 90), 2)
    for point in points:
        cv2.circle(frame, point, 3, (255, 255, 255), -1)
