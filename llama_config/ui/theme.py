"""Tkinter 暗色主题与通用控件。"""

from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

COLORS = {
    "bg": "#0b0d12",
    "panel": "#141821",
    "panel2": "#1b202b",
    "panel3": "#10141c",
    "border": "#2a3140",
    "border2": "#3b4658",
    "text": "#e7ecf3",
    "text2": "#c8d1df",
    "muted": "#8b95a7",
    "muted2": "#6f7a8d",
    "accent": "#6ea8fe",
    "accent2": "#4f8ef7",
    "violet": "#8b5cf6",
    "ok": "#34d399",
    "warn": "#fbbf24",
    "danger": "#f87171",
    "ok_bg": "#0f241d",
    "warn_bg": "#251f10",
    "danger_bg": "#251214",
    "accent_bg": "#101a2b",
    "white": "#ffffff",
}

LEVEL_COLORS = {
    "ok": COLORS["ok"],
    "warn": COLORS["warn"],
    "danger": COLORS["danger"],
}


def _pick_font(root: tk.Misc) -> str:
    available = set(tkfont.families(root))
    for name in ("Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC",
                 "Noto Sans CJK SC", "Segoe UI", "Helvetica"):
        if name in available:
            return name
    return "TkDefaultFont"


def setup_theme(root: tk.Tk) -> None:
    family = _pick_font(root)
    root.configure(bg=COLORS["bg"])
    try:
        root.option_add("*Font", (family, 9))
        root.option_add("*TCombobox*Listbox.background", COLORS["panel2"])
        root.option_add("*TCombobox*Listbox.foreground", COLORS["text"])
        root.option_add("*TCombobox*Listbox.selectBackground", COLORS["accent2"])
        root.option_add("*TCombobox*Listbox.selectForeground", COLORS["white"])
        root.option_add("*TCombobox*Listbox.font", (family, 9))
    except tk.TclError:
        pass

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure(
        "TCombobox",
        fieldbackground=COLORS["panel3"],
        background=COLORS["panel3"],
        foreground=COLORS["text"],
        arrowcolor=COLORS["muted"],
        bordercolor=COLORS["border"],
        lightcolor=COLORS["border"],
        darkcolor=COLORS["border"],
        insertcolor=COLORS["text"],
        padding=4,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", COLORS["panel3"])],
        foreground=[("readonly", COLORS["text"])],
        bordercolor=[("focus", COLORS["accent"])],
        selectbackground=[("readonly", COLORS["panel3"])],
        selectforeground=[("readonly", COLORS["text"])],
    )
    style.configure(
        "TScale",
        background=COLORS["panel"],
        troughcolor=COLORS["panel3"],
        bordercolor=COLORS["border"],
        lightcolor=COLORS["accent"],
        darkcolor=COLORS["accent"],
    )
    style.configure(
        "Vertical.TScrollbar",
        background=COLORS["panel2"],
        troughcolor=COLORS["bg"],
        bordercolor=COLORS["bg"],
        arrowcolor=COLORS["muted"],
    )
    style.configure("TPanedwindow", background=COLORS["bg"])

    default = tkfont.nametofont("TkDefaultFont", root=root)
    default.configure(family=family, size=9)
    text_font = tkfont.nametofont("TkTextFont", root=root)
    text_font.configure(family=family, size=9)
    root.option_add("*Font", default)


def label(parent, text="", *, size=9, bold=False, color="text", bg="panel", **kwargs) -> tk.Label:
    f = tkfont.nametofont("TkDefaultFont", root=parent)
    font = (f.actual("family"), size, "bold" if bold else "normal")
    return tk.Label(parent, text=text, font=font, fg=COLORS[color],
                    bg=COLORS[bg], **kwargs)


class Tooltip:
    """轻量悬停提示：用于解释指标含义，不改变布局。"""

    def __init__(self, widget, text: str, *, delay: int = 350, wraplength: int = 320):
        self.widget = widget
        self.text = text
        self.delay = delay
        self.wraplength = wraplength
        self._after_id = None
        self._tip = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    def _schedule(self, _event=None) -> None:
        self._cancel()
        self._after_id = self.widget.after(self.delay, self._show)

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _show(self) -> None:
        self._after_id = None
        if self._tip is not None or not self.text:
            return
        try:
            if not self.widget.winfo_exists():
                return
            x = self.widget.winfo_rootx() + 12
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 8
        except tk.TclError:
            return

        tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        try:
            tip.attributes("-topmost", True)
        except tk.TclError:
            pass
        tip.configure(bg=COLORS["border"])
        body = tk.Frame(tip, bg=COLORS["panel2"], padx=9, pady=6)
        body.pack(padx=1, pady=1)
        label(
            body, self.text, size=8, color="text2", bg="panel2",
            justify="left", wraplength=self.wraplength,
        ).pack()
        tip.update_idletasks()

        width = tip.winfo_reqwidth()
        height = tip.winfo_reqheight()
        screen_w = self.widget.winfo_screenwidth()
        screen_h = self.widget.winfo_screenheight()
        x = min(max(8, x), max(8, screen_w - width - 8))
        if y + height > screen_h - 8:
            y = max(8, self.widget.winfo_rooty() - height - 8)
        tip.wm_geometry(f"+{x}+{y}")
        self._tip = tip

    def _hide(self, _event=None) -> None:
        self._cancel()
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None


def button(parent, text, command=None, *, primary=False, small=False,
           bg="panel2", fg="text") -> tk.Button:
    if primary:
        bg_color, fg_color = COLORS["accent2"], COLORS["white"]
        active_bg = "#5d98f8"
    else:
        bg_color, fg_color = COLORS[bg], COLORS[fg]
        active_bg = "#242c3c"
    return tk.Button(
        parent,
        text=text,
        command=command,
        bg=bg_color,
        fg=fg_color,
        activebackground=active_bg,
        activeforeground=COLORS["white"] if primary else COLORS["text"],
        disabledforeground=COLORS["muted2"],
        relief="flat",
        bd=0,
        highlightthickness=1,
        highlightbackground=COLORS["border"] if not primary else bg_color,
        highlightcolor=COLORS["border"],
        padx=6 if small else 11,
        pady=2 if small else 5,
        cursor="hand2",
    )


def entry(parent, textvariable=None, width=10) -> tk.Entry:
    return tk.Entry(
        parent,
        textvariable=textvariable,
        width=width,
        bg=COLORS["panel3"],
        fg=COLORS["text"],
        insertbackground=COLORS["text"],
        relief="flat",
        bd=0,
        highlightthickness=1,
        highlightbackground=COLORS["border"],
        highlightcolor=COLORS["accent"],
        disabledbackground=COLORS["panel3"],
        disabledforeground=COLORS["muted"],
        font=("Consolas", 9),
    )


def checkbutton(parent, text, variable, *, highlight=False) -> tk.Checkbutton:
    return tk.Checkbutton(
        parent,
        text=text,
        variable=variable,
        bg=COLORS["panel"],
        fg=COLORS["text2"],
        activebackground=COLORS["panel"],
        activeforeground=COLORS["text"],
        selectcolor=COLORS["panel3"],
        highlightthickness=0,
        bd=0,
        anchor="w",
        font=("TkDefaultFont", 9),
    )


class Card(tk.Frame):
    """带标题的卡片。"""

    def __init__(self, parent, title: str, subtitle: str = "", **kwargs):
        super().__init__(
            parent,
            bg=COLORS["panel"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            **kwargs,
        )
        self.grid_columnconfigure(0, weight=1)
        head = tk.Frame(self, bg=COLORS["panel"])
        head.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 4))
        head.grid_columnconfigure(0, weight=1)
        label(head, title, size=10, bold=True).grid(row=0, column=0, sticky="w")
        self.head = head
        self.subtitle = label(head, subtitle, size=8, color="muted")
        if subtitle:
            self.subtitle.grid(row=0, column=1, sticky="e")

        self.body = tk.Frame(self, bg=COLORS["panel"])
        self.body.grid(row=1, column=0, sticky="nsew", padx=12, pady=(2, 11))
        self.body.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)


class Collapsible(tk.Frame):
    """可折叠区块（对应原型的 details）。"""

    def __init__(self, parent, title: str, hint: str = "", *, open_: bool = False):
        super().__init__(parent, bg=COLORS["panel"])
        self.grid_columnconfigure(0, weight=1)
        self._open = open_
        self._title = title
        self.header = tk.Frame(
            self,
            bg=COLORS["panel3"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            cursor="hand2",
        )
        self.header.grid(row=0, column=0, sticky="ew")
        self.header.grid_columnconfigure(0, weight=1)
        self.title_label = label(self.header, "", size=9, color="text2", bg="panel3")
        self.title_label.grid(row=0, column=0, sticky="w", padx=10, pady=7)
        self.hint_label = label(self.header, hint, size=8, color="muted", bg="panel3")
        self.hint_label.grid(row=0, column=1, sticky="e", padx=(0, 8))
        self.arrow = label(self.header, "", size=8, color="muted", bg="panel3")
        self.arrow.grid(row=0, column=2, sticky="e", padx=(0, 10))

        self.body = tk.Frame(self, bg=COLORS["panel"])
        for widget in (self.header, self.title_label, self.hint_label, self.arrow):
            widget.bind("<Button-1>", lambda _e: self.toggle())
        self._render()

    def _render(self) -> None:
        self.title_label.configure(text=self._title)
        self.arrow.configure(text="收起" if self._open else "展开")
        if self._open:
            self.body.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        else:
            self.body.grid_remove()

    def toggle(self) -> None:
        self._open = not self._open
        self._render()


class ScrollFrame(tk.Frame):
    """可滚动容器，内容放在 `.inner`。"""

    def __init__(self, parent, *, bg="bg"):
        super().__init__(parent, bg=COLORS[bg])
        self.canvas = tk.Canvas(
            self, bg=COLORS[bg], highlightthickness=0, bd=0
        )
        self.scroll = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scroll.set)
        self.scroll.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.inner = tk.Frame(self.canvas, bg=COLORS[bg])
        self._window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._on_inner)
        self.canvas.bind("<Configure>", self._on_canvas)
        self._bind_wheel(self)

    def _on_inner(self, _event=None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, event) -> None:
        self.canvas.itemconfigure(self._window, width=event.width)

    def _bind_wheel(self, _widget) -> None:
        self.canvas.bind_all("<MouseWheel>", self._on_wheel, add="+")

    def _on_wheel(self, event):
        try:
            target = self.winfo_containing(event.x_root, event.y_root)
        except (tk.TclError, KeyError):
            return None
        node = target
        while node is not None:
            if node is self:
                self.canvas.yview_scroll(-3 if event.delta > 0 else 3, "units")
                return "break"
            node = getattr(node, "master", None)
        return None


class Meter(tk.Canvas):
    """显存条：支持上限刻线、Ollama ghost 叠加。"""

    def __init__(self, parent, height=10, bg="panel"):
        super().__init__(
            parent, height=height, bg=COLORS[bg], highlightthickness=0, bd=0
        )
        self._height = height
        self.value = 0.0
        self.limit = 0.0
        self.ghost = 0.0
        self.bind("<Configure>", lambda _e: self.redraw())

    def set(self, value: float, limit: float, ghost: float = 0.0) -> None:
        self.value = value
        self.limit = limit
        self.ghost = ghost
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        width = max(self.winfo_width(), 10)
        h = self._height
        self.create_rectangle(0, 0, width, h, fill="#0b0e14", outline=COLORS["border"])
        maximum = max(self.limit, self.value, self.ghost, 0.001)
        if self.ghost:
            gw = min(width, width * self.ghost / maximum)
            self.create_rectangle(0, 0, gw, h, fill="#3a1d22", outline="")
        if self.value:
            vw = min(width, width * self.value / maximum)
            overflow = self.limit and self.value > self.limit
            fill = "#c98a2b" if overflow else COLORS["ok"]
            self.create_rectangle(0, 0, vw, h, fill=fill, outline="")
        if self.limit:
            lx = min(width - 1, width * self.limit / maximum)
            self.create_line(lx, 0, lx, h, fill=COLORS["danger"], dash=(2, 2))


class CompareBar(tk.Canvas):
    """单条对比条，红色虚线标出显存上限。"""

    def __init__(self, parent, height=9, color=None):
        super().__init__(parent, height=height, bg=COLORS["panel"], highlightthickness=0, bd=0)
        self._h = height
        self._color = color or COLORS["ok"]
        self.value = 0.0
        self.limit = 0.0
        self.bind("<Configure>", lambda _e: self.redraw())

    def set(self, value: float, limit: float) -> None:
        self.value = value
        self.limit = limit
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        width = max(self.winfo_width(), 10)
        h = self._h
        maximum = max(self.value, self.limit, 0.001) * 1.08
        self.create_rectangle(0, 0, width, h, fill="#0b0e14", outline=COLORS["border"])
        if self.value:
            w = min(width - 1, width * self.value / maximum)
            self.create_rectangle(0, 0, w, h, fill=self._color, outline="")
        if self.limit:
            x = min(width - 1, width * self.limit / maximum)
            self.create_line(x, 0, x, h, fill=COLORS["danger"], dash=(2, 2))
