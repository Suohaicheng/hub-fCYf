"""
发票报销小助手 —— Tkinter 图形界面（拖拽上传 + 横向缩略图 + 点击放大预览）。

界面 = 窗口 + 输入(底部输入框 / 拖拽区 / 选文件·选文件夹按钮) + 输出(中部对话记录)。
Agent 推理放在后台线程，避免界面卡死。

附件区特性：
  - 拖拽：整个窗口 + 顶部拖拽区都能接收拖入的【文件或文件夹】；
    拖入文件夹时自动递归筛选出其中的 PDF。
  - 附件以【横向缩略图平铺】展示（像网盘预览），可横向滚动 / 鼠标滚轮滚动。
  - 缩略图：装了 pymupdf 就渲染 PDF 首页真实缩略图，否则用 Pillow 画类型图标。
  - 点击缩略图 → 弹出【放大预览】窗口；缩略图右上角 ✕ 可单独移除；
    悬停在下方状态栏显示完整路径与大小。

依赖降级策略（都做了容错，缺谁都不崩）：
  - tkinterdnd2 缺失 → 无拖拽，仅按钮添加；
  - pymupdf 缺失 → 无真实缩略图/预览，用类型图标代替；
  - Pillow 缺失 → 退化为纯文字（emoji）平铺。
"""

import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext

from main import InvoiceAgent, STORAGE_DIR

# --- 可选依赖：拖拽 ---
try:
    from tkinterdnd2 import TkinterDnD, DND_FILES
    DND_AVAILABLE = True
except Exception:  # pragma: no cover
    TkinterDnD = None
    DND_FILES = None
    DND_AVAILABLE = False

# --- 可选依赖：图标/缩略图 ---
try:
    from PIL import Image, ImageDraw, ImageFont, ImageTk
    PIL_AVAILABLE = True
except Exception:  # pragma: no cover
    PIL_AVAILABLE = False

# 缩略图尺寸（平铺用）
TH_W, TH_H = 84, 110
# 放大预览尺寸上限
PREVIEW_MAX_W, PREVIEW_MAX_H = 760, 980


def create_root() -> tk.Tk:
    """支持拖拽时返回 TkinterDnD.Tk()，否则返回普通 Tk()。"""
    if DND_AVAILABLE:
        return TkinterDnD.Tk()
    return tk.Tk()


def _load_mupdf():
    """优先用新包名 pymupdf，回退旧包名 fitz；都没有返回 None。"""
    try:
        import pymupdf
        return pymupdf
    except Exception:
        try:
            import fitz
            return fitz
        except Exception:
            return None


def _fmt_size(num: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024 or unit == "GB":
            return f"{num:.0f}{unit}" if unit == "B" else f"{num:.1f}{unit}"
        num /= 1024
    return f"{num:.1f}GB"


class AssistantGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("发票报销小助手")
        # 初始位置：水平居中、垂直靠上（避免默认位置过低）
        w, h = 860, 680
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x = max(0, (sw - w) // 2)
        y = max(0, int(sh * 0.06))
        self.root.geometry(f"{w}x{h}+{x}+{y}")

        self.bot = InvoiceAgent()
        self.attached_files: list[str] = []        # 待处理文件的绝对路径（去重、保序）
        self._thumb_cache: dict[str, object] = {}   # path -> PhotoImage（必须持有引用，否则被 GC）
        self._ui_queue: "queue.Queue" = queue.Queue()
        self._busy = False

        self._build_widgets()
        self._register_dnd()

        self._append_log("系统", f"已启动。生成的文件保存在：\n{STORAGE_DIR}")
        if DND_AVAILABLE:
            self._append_log("系统", "提示：可把 PDF 或整个文件夹拖进窗口（文件夹自动挑出 PDF），点击缩略图可放大预览，然后描述需求即可。")
        else:
            self._append_log("系统", "提示：当前未安装 tkinterdnd2，拖拽不可用，请用『选择文件』按钮。（pip install tkinterdnd2）")
        self.root.after(100, self._poll_queue)

    # ------------------------------------------------------------------ UI
    def _build_widgets(self):
        # 顶部工具条
        top = tk.Frame(self.root)
        top.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        tk.Button(top, text="选择文件", command=self._choose_files).pack(side=tk.LEFT)
        tk.Button(top, text="选择文件夹", command=self._choose_folder).pack(side=tk.LEFT, padx=6)
        tk.Button(top, text="清空附件", command=self._clear_files).pack(side=tk.LEFT)
        tk.Button(top, text="新对话", command=self._new_chat).pack(side=tk.LEFT, padx=6)
        tk.Button(top, text="打开输出目录", command=self._open_output).pack(side=tk.RIGHT)

        # 拖拽区
        hint = "⬇ 把 PDF 发票 / 文件夹拖到这里 ⬇" if DND_AVAILABLE else "附件区（用『选择文件/文件夹』添加）"
        self.drop_label = tk.Label(
            self.root, text=hint, anchor="center",
            relief=tk.RIDGE, bd=2, fg="#0B57D0", bg="#EEF3FF",
            font=("Microsoft YaHei", 10, "bold"), height=2,
        )
        self.drop_label.pack(side=tk.TOP, fill=tk.X, padx=8)

        # 附件缩略图横向平铺区（Canvas + 内部 Frame + 横向滚动条）
        strip_outer = tk.Frame(self.root, bg="#FFFFFF")
        strip_outer.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(4, 0))

        self.strip_canvas = tk.Canvas(strip_outer, height=TH_H + 52, bg="#FFFFFF",
                                      highlightthickness=0)
        self.hbar = tk.Scrollbar(strip_outer, orient=tk.HORIZONTAL, command=self.strip_canvas.xview)
        self.strip_canvas.config(xscrollcommand=self.hbar.set)
        self.hbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.strip_canvas.pack(side=tk.TOP, fill=tk.X)

        self.strip_frame = tk.Frame(self.strip_canvas, bg="#FFFFFF")
        self.strip_canvas.create_window((0, 0), window=self.strip_frame, anchor="nw")
        self.strip_frame.bind(
            "<Configure>",
            lambda e: self.strip_canvas.configure(scrollregion=self.strip_canvas.bbox("all")),
        )
        self.strip_canvas.bind("<MouseWheel>", self._on_strip_wheel)

        # 附件状态栏（悬停显示完整路径）
        self.attach_status = tk.Label(self.root, text="暂无附件", anchor="w",
                                      fg="#666", bg="#F2F2F2", font=("Microsoft YaHei", 8),
                                      padx=8, pady=2)
        self.attach_status.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(2, 0))
        self.attach_status.bind("<Leave>", lambda e: self._reset_status())

        # 底部输入区（必须先 pack，否则会被后面 expand 的对话区挤没）
        bottom = tk.Frame(self.root)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=6)

        self.entry = tk.Text(bottom, height=3, font=("Microsoft YaHei", 10))
        self.entry.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        # Enter 发送；Ctrl+Enter / Shift+Enter 换行
        self.entry.bind("<Return>", lambda e: (self._on_send(), "break")[1])
        self.entry.bind("<Control-Return>", lambda e: (self.entry.insert(tk.INSERT, "\n"), "break")[1])
        self.entry.bind("<Shift-Return>", lambda e: (self.entry.insert(tk.INSERT, "\n"), "break")[1])

        self.send_btn = tk.Button(bottom, text="发送\n(Enter)", width=12,
                                  command=self._on_send)
        self.send_btn.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0))

        # 中部对话记录（只读，最后 pack 以填充剩余空间）
        self.log = scrolledtext.ScrolledText(
            self.root, wrap=tk.WORD, state=tk.DISABLED,
            font=("Microsoft YaHei", 10), bg="#FBFBFB",
        )
        self.log.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=6)
        self.log.tag_config("user", foreground="#0B57D0")
        self.log.tag_config("bot", foreground="#111111")
        self.log.tag_config("sys", foreground="#888888")
        self.log.tag_config("err", foreground="#C00000")

        self._refresh_file_list()

    def _register_dnd(self):
        """把窗口和拖拽区注册为文件放置目标。"""
        if not DND_AVAILABLE:
            return
        for widget in (self.root, self.drop_label):
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<Drop>>", self._on_drop)
        self.drop_label.dnd_bind("<<DragEnter>>", lambda e: self.drop_label.config(bg="#D6E4FF"))
        self.drop_label.dnd_bind("<<DragLeave>>", lambda e: self.drop_label.config(bg="#EEF3FF"))

    def _on_strip_wheel(self, event):
        """鼠标滚轮在附件区上横向滚动。"""
        self.strip_canvas.xview_scroll(int(-event.delta / 120), "units")
        return "break"

    # -------------------------------------------------------------- 图标/缩略图
    def _get_thumb(self, path: str):
        """返回附件缩略图 PhotoImage（带缓存）；不可用时返回 None。"""
        if not PIL_AVAILABLE:
            return None
        if path in self._thumb_cache:
            return self._thumb_cache[path]
        img = None
        if path.lower().endswith(".pdf"):
            img = self._render_pdf(path, TH_W, TH_H)   # 需 pymupdf，未装则 None
        if img is None:
            img = self._draw_type_icon(os.path.splitext(path)[1].lower())
        if img is not None:
            self._thumb_cache[path] = img
        return img

    def _render_pdf(self, path: str, max_w: int, max_h: int, page: int = 0):
        """用 pymupdf 渲染 PDF 指定页到框内，返回 PhotoImage；失败返回 None。"""
        mupdf = _load_mupdf()
        if mupdf is None:
            return None
        try:
            doc = mupdf.open(path)
            pg = doc.load_page(min(page, doc.page_count - 1))
            zoom = min(max_w / pg.rect.width, max_h / pg.rect.height)
            pix = pg.get_pixmap(matrix=mupdf.Matrix(zoom, zoom))
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            doc.close()
            return ImageTk.PhotoImage(img)
        except Exception:
            return None

    def _pdf_page_count(self, path: str) -> int:
        """返回 PDF 页数；不可用返回 0。"""
        mupdf = _load_mupdf()
        if mupdf is None:
            return 0
        try:
            doc = mupdf.open(path)
            n = doc.page_count
            doc.close()
            return n
        except Exception:
            return 0

    def _draw_type_icon(self, ext: str):
        """用 Pillow 画一个文件类型图标（PDF 红、其它蓝）。"""
        try:
            img = Image.new("RGBA", (TH_W, TH_H), (255, 255, 255, 0))
            d = ImageDraw.Draw(img)
            fold = 18
            d.polygon([(6, 2), (TH_W - 7 - fold, 2), (TH_W - 7, 2 + fold),
                       (TH_W - 7, TH_H - 2), (6, TH_H - 2)],
                      fill="white", outline="#9AA0A6")
            d.polygon([(TH_W - 7 - fold, 2), (TH_W - 7 - fold, 2 + fold),
                       (TH_W - 7, 2 + fold)], fill="#E8EAED", outline="#9AA0A6")
            color = "#D93025" if ext == ".pdf" else "#4472C4"
            label = (ext.lstrip(".") or "file").upper()[:4]
            d.rectangle([(6, TH_H - 26), (TH_W - 7, TH_H - 2)], fill=color)
            try:
                font = ImageFont.truetype("arial.ttf", 14)
            except Exception:
                font = ImageFont.load_default()
            bbox = d.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            d.text(((TH_W - tw) / 2 - 0.5, TH_H - 25), label, fill="white", font=font)
            return ImageTk.PhotoImage(img)
        except Exception:
            return None

    # -------------------------------------------------------------- 附件平铺
    def _refresh_file_list(self):
        """按 attached_files 重建横向缩略图平铺。"""
        for w in self.strip_frame.winfo_children():
            w.destroy()

        if not self.attached_files:
            tk.Label(self.strip_frame, text="（暂无附件，把 PDF 或文件夹拖到上方）",
                     fg="#999", bg="#FFFFFF", font=("Microsoft YaHei", 9)).pack(
                side=tk.LEFT, padx=12, pady=TH_H // 2)
            self._reset_status()
            return

        for path in self.attached_files:
            self._make_tile(path)
        self._reset_status()

    def _make_tile(self, path: str):
        tile = tk.Frame(self.strip_frame, bg="#FFFFFF", bd=1, relief=tk.SOLID)
        tile.pack(side=tk.LEFT, padx=6, pady=6)

        thumb = self._get_thumb(path)
        img_label = tk.Label(tile, bg="#FFFFFF", cursor="hand2")
        if thumb is not None:
            img_label.config(image=thumb)
            img_label.image = thumb  # 持有引用
        else:
            img_label.config(text="📄", font=("Microsoft YaHei", 30))
        img_label.pack(padx=4, pady=(4, 0))

        name = os.path.basename(path)
        short = name if len(name) <= 15 else name[:12] + "..."
        name_label = tk.Label(tile, text=short, bg="#FFFFFF", width=15,
                              font=("Microsoft YaHei", 8), cursor="hand2")
        name_label.pack(padx=2, pady=(2, 3))

        # 右上角移除按钮
        rm = tk.Button(tile, text="✕", command=lambda p=path: self._remove_file(p),
                       bg="#FFFFFF", fg="#C00000", bd=0, activebackground="#FFFFFF",
                       font=("Microsoft YaHei", 8, "bold"), cursor="hand2")
        rm.place(relx=1.0, x=-3, y=1, anchor="ne")

        # 点击缩略图/文件名 → 放大预览；悬停 → 状态栏显示完整路径
        for w in (img_label, name_label):
            w.bind("<Button-1>", lambda e, p=path: self._preview(p))
            w.bind("<Enter>", lambda e, p=path: self._show_status(p))
            w.bind("<MouseWheel>", self._on_strip_wheel)
        tile.bind("<Enter>", lambda e, p=path: self._show_status(p))
        tile.bind("<MouseWheel>", self._on_strip_wheel)

    def _show_status(self, path: str):
        try:
            size = _fmt_size(os.path.getsize(path))
        except OSError:
            size = "未知大小"
        self.attach_status.config(text=f"{path}　·　{size}")

    def _reset_status(self):
        n = len(self.attached_files)
        self.attach_status.config(
            text=f"共 {n} 个附件 · 悬停查看完整路径，点击缩略图放大预览" if n else "暂无附件")

    def _remove_file(self, path: str):
        if path in self.attached_files:
            self.attached_files.remove(path)
        self._thumb_cache.pop(path, None)
        self._refresh_file_list()

    # -------------------------------------------------------------- 放大预览
    def _preview(self, path: str):
        is_pdf = path.lower().endswith(".pdf")
        total = self._pdf_page_count(path) if is_pdf else 0

        win = tk.Toplevel(self.root)
        win.title(f"预览 - {os.path.basename(path)}")
        win.configure(bg="#3C3C3C")
        # 预览窗同样靠上居中，避免过低
        pw, ph = min(PREVIEW_MAX_W + 60, 940), min(PREVIEW_MAX_H + 120, 860)
        sx = max(0, (self.root.winfo_screenwidth() - pw) // 2)
        sy = max(0, int(self.root.winfo_screenheight() * 0.05))
        win.geometry(f"{pw}x{ph}+{sx}+{sy}")

        if total == 0:
            msg = "无法预览：非 PDF 文件" if not is_pdf \
                else "无法预览：未安装 pymupdf（pip install pymupdf）"
            tk.Label(win, text=msg, fg="#EEE", bg="#3C3C3C",
                     font=("Microsoft YaHei", 11)).pack(padx=30, pady=40)
            tk.Button(win, text="关闭", command=win.destroy).pack(pady=8)
            return

        state = {"idx": 0, "img": None}

        # 底部导航条（先 pack，避免被画布挤没）
        nav = tk.Frame(win, bg="#3C3C3C")
        nav.pack(side=tk.BOTTOM, fill=tk.X, pady=8)
        prev_btn = tk.Button(nav, text="← 上一张", width=10)
        prev_btn.pack(side=tk.LEFT, padx=(16, 4))
        page_lbl = tk.Label(nav, text="", fg="#EEE", bg="#3C3C3C",
                            font=("Microsoft YaHei", 10))
        page_lbl.pack(side=tk.LEFT, padx=8)
        next_btn = tk.Button(nav, text="下一张 →", width=10)
        next_btn.pack(side=tk.LEFT, padx=4)
        tk.Button(nav, text="关闭", command=win.destroy).pack(side=tk.RIGHT, padx=16)

        # 可滚动画布
        cv = tk.Canvas(win, bg="#3C3C3C", highlightthickness=0)
        vsb = tk.Scrollbar(win, orient=tk.VERTICAL, command=cv.yview)
        cv.config(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        cv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=(10, 0))
        lbl = tk.Label(cv, bg="#3C3C3C")
        cv.create_window((0, 0), window=lbl, anchor="nw")
        lbl.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))

        def show(idx: int):
            idx = max(0, min(total - 1, idx))
            state["idx"] = idx
            img = self._render_pdf(path, PREVIEW_MAX_W, PREVIEW_MAX_H, page=idx)
            if img is None:
                return
            state["img"] = img
            lbl.config(image=img)
            page_lbl.config(text=f"第 {idx + 1} / {total} 页")
            prev_btn.config(state=tk.NORMAL if idx > 0 else tk.DISABLED)
            next_btn.config(state=tk.NORMAL if idx < total - 1 else tk.DISABLED)

        prev_btn.config(command=lambda: show(state["idx"] - 1))
        next_btn.config(command=lambda: show(state["idx"] + 1))
        show(0)

    # -------------------------------------------------------------- 附件添加
    def _on_drop(self, event):
        try:
            paths = self.root.tk.splitlist(event.data)
        except Exception:
            paths = [event.data]
        self._add_files(paths)
        if DND_AVAILABLE:
            self.drop_label.config(bg="#EEF3FF")

    def _choose_files(self):
        paths = filedialog.askopenfilenames(
            title="选择文件",
            filetypes=[("PDF 文件", "*.pdf"), ("所有文件", "*.*")],
        )
        if paths:
            self._add_files(paths)

    def _choose_folder(self):
        folder = filedialog.askdirectory(title="选择文件夹（自动筛选其中的 PDF）")
        if folder:
            self._add_files([folder])

    def _expand_paths(self, paths) -> tuple[list[str], int]:
        """展开文件夹为其中的 PDF；返回 (文件路径列表, 来自文件夹的PDF数)。"""
        files: list[str] = []
        from_folder = 0
        for p in paths:
            if os.path.isdir(p):
                for root_dir, _, names in os.walk(p):
                    for name in names:
                        if name.lower().endswith(".pdf"):
                            files.append(os.path.join(root_dir, name))
                            from_folder += 1
            else:
                files.append(p)
        return files, from_folder

    def _add_files(self, paths):
        files, from_folder = self._expand_paths(paths)
        added = 0
        for p in files:
            p = os.path.abspath(p)
            if os.path.isfile(p) and p not in self.attached_files:
                self.attached_files.append(p)
                added += 1
        self._refresh_file_list()
        if added:
            extra = f"（其中 {from_folder} 个来自文件夹）" if from_folder else ""
            self._append_log("系统", f"已添加 {added} 个文件{extra}，共 {len(self.attached_files)} 个附件。")
        elif from_folder and added == 0:
            self._append_log("系统", "该文件夹里没有找到 PDF。")

    def _clear_files(self):
        self.attached_files = []
        self._thumb_cache.clear()
        self._refresh_file_list()

    # -------------------------------------------------------------- 事件处理
    def _new_chat(self):
        self.bot.clear()
        self.log.config(state=tk.NORMAL)
        self.log.delete("1.0", tk.END)
        self.log.config(state=tk.DISABLED)
        self._append_log("系统", "已开始新对话。")

    def _open_output(self):
        try:
            os.startfile(STORAGE_DIR)  # Windows
        except Exception as e:
            messagebox.showerror("打开失败", str(e))

    def _on_send(self):
        if self._busy:
            return
        text = self.entry.get("1.0", tk.END).strip()
        if not text and not self.attached_files:
            return

        message = text
        if self.attached_files:
            files_block = "\n".join(self.attached_files)
            message = f"{text}\n[用户已提供以下本地文件，涉及文件的工具请直接用这些路径]\n{files_block}".strip()

        shown = text or "(仅发送文件)"
        if self.attached_files:
            names = "、".join(os.path.basename(p) for p in self.attached_files)
            shown += f"\n　📎 {names}"
        self._append_log("你", shown)
        self.entry.delete("1.0", tk.END)

        self._busy = True
        self.send_btn.config(state=tk.DISABLED)
        self._append_log("助手", "正在思考…")

        threading.Thread(target=self._run_agent, args=(message,), daemon=True).start()

    def _run_agent(self, message: str):
        try:
            reply = self.bot.send(message)
            self._ui_queue.put(("bot", reply))
        except Exception as e:
            self._ui_queue.put(("err", f"[出错] {e}"))
        finally:
            self._ui_queue.put(("done", ""))

    # -------------------------------------------------------------- 输出渲染
    def _poll_queue(self):
        try:
            while True:
                kind, content = self._ui_queue.get_nowait()
                if kind == "done":
                    self._busy = False
                    self.send_btn.config(state=tk.NORMAL)
                elif kind == "err":
                    self._append_log("错误", content)
                else:
                    self._append_log("助手", content)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _append_log(self, who: str, content: str):
        tag = {"你": "user", "助手": "bot", "错误": "err"}.get(who, "sys")
        self.log.config(state=tk.NORMAL)
        self.log.insert(tk.END, f"{who}：{content}\n\n", tag)
        self.log.config(state=tk.DISABLED)
        self.log.see(tk.END)


def main():
    root = create_root()
    AssistantGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
