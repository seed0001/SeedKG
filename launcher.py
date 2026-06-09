#!/usr/bin/env python3
"""
Cognitive Architecture — GUI Launcher
A self-contained tkinter launcher. No extra dependencies beyond the stdlib.
"""

import os
import sys
import json
import socket
import subprocess
import threading
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
ROOT          = Path(__file__).parent
VAULT_PATH    = ROOT / "vault"
SETTINGS_FILE = ROOT / ".launcher_settings.json"
REQUIREMENTS  = ROOT / "requirements.txt"

# Packages the project needs (subset used for quick-check)
REQUIRED_MODULES = ["frontmatter", "anthropic", "rich", "fastapi", "uvicorn", "openai"]


# ──────────────────────────────────────────────
# Python auto-detection
# ──────────────────────────────────────────────
def _can_import(python_exe: str, module: str) -> bool:
    try:
        r = subprocess.run(
            [python_exe, "-c", f"import {module}"],
            capture_output=True, timeout=5,
        )
        return r.returncode == 0
    except Exception:
        return False


def find_project_python() -> str:
    """
    Return the Python executable that has the project's packages installed.
    Priority:
      1. Saved setting ('python_exe')
      2. sys.executable (the one running this script)
      3. Common install locations on Windows
      4. Fall back to 'python' on PATH
    """
    candidates = [
        sys.executable,
        r"C:\Users\aztre\AppData\Local\Programs\Python\Python310\python.exe",
        r"C:\Users\aztre\AppData\Local\Programs\Python\Python311\python.exe",
        r"C:\Users\aztre\AppData\Local\Programs\Python\Python312\python.exe",
        r"C:\Python310\python.exe",
        r"C:\Python311\python.exe",
        "python3",
        "python",
    ]
    for exe in candidates:
        if _can_import(exe, "frontmatter"):
            return exe
    return sys.executable   # best-effort fallback


# ──────────────────────────────────────────────
# Settings
# ──────────────────────────────────────────────
def load_settings() -> dict:
    if SETTINGS_FILE.exists():
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "anthropic_key":  "",
        "openrouter_key": "",
        "web_port":       "7860",
        "web_host":       "0.0.0.0",
        "python_exe":     "",
        "last_tab":       0,
    }


def save_settings(data: dict):
    SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ──────────────────────────────────────────────
# Colour / font tokens
# ──────────────────────────────────────────────
BG        = "#0d0f17"
BG2       = "#151824"
BG3       = "#1e2235"
ACCENT    = "#6c8ef7"
ACCENT2   = "#a78bfa"
GREEN     = "#34d399"
AMBER     = "#fbbf24"
RED       = "#f87171"
TEXT      = "#e2e8f0"
MUTED     = "#64748b"
BORDER    = "#2a3050"
FONT_MONO = ("Consolas", 10)
FONT_UI   = ("Segoe UI", 10)
FONT_TITLE= ("Segoe UI Semibold", 13)
FONT_BIG  = ("Segoe UI Semibold", 22)


# ══════════════════════════════════════════════
# Background process runner
# ══════════════════════════════════════════════
class ProcessThread(threading.Thread):
    def __init__(self, cmd, cwd, env, on_line, on_done):
        super().__init__(daemon=True)
        self.cmd     = cmd
        self.cwd     = cwd
        self.env     = env
        self.on_line = on_line
        self.on_done = on_done
        self.proc    = None

    def run(self):
        try:
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            self.proc = subprocess.Popen(
                self.cmd, cwd=str(self.cwd), env=self.env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                creationflags=flags,
            )
            for line in self.proc.stdout:
                self.on_line(line.rstrip())
            self.proc.wait()
        except Exception as exc:
            self.on_line(f"[ERROR] {exc}")
        finally:
            self.on_done()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


# ══════════════════════════════════════════════
# Dependency check thread
# ══════════════════════════════════════════════
class DepCheckThread(threading.Thread):
    def __init__(self, python_exe, on_result):
        super().__init__(daemon=True)
        self.python_exe = python_exe
        self.on_result  = on_result

    def run(self):
        missing = [m for m in REQUIRED_MODULES if not _can_import(self.python_exe, m)]
        self.on_result(missing)


# ══════════════════════════════════════════════
# Main Application
# ══════════════════════════════════════════════
class LauncherApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.settings = load_settings()

        # Resolve python exe: saved > auto-detect
        saved_py = self.settings.get("python_exe", "").strip()
        self._python_exe = saved_py if saved_py and Path(saved_py).exists() else find_project_python()

        self._process_thread = None
        self._dep_ok         = None   # None=unknown, True=ok, False=missing

        self.title("Cognitive Architecture Launcher")
        self.configure(bg=BG)
        self.resizable(False, False)

        W, H = 760, 600
        self.update_idletasks()
        x = (self.winfo_screenwidth()  - W) // 2
        y = (self.winfo_screenheight() - H) // 2
        self.geometry(f"{W}x{H}+{x}+{y}")

        self._style_ttk()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Kick off dependency check
        self.after(200, self._start_dep_check)

    # ── ttk style ────────────────────────────
    def _style_ttk(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".",                background=BG,    foreground=TEXT, font=FONT_UI)
        s.configure("TNotebook",        background=BG,    borderwidth=0,   tabmargins=0)
        s.configure("TNotebook.Tab",    background=BG2,   foreground=MUTED, padding=[16,6], borderwidth=0)
        s.map("TNotebook.Tab",          background=[("selected", BG3)],
                                        foreground=[("selected", ACCENT)])
        s.configure("TFrame",           background=BG)
        s.configure("TLabel",           background=BG,    foreground=TEXT)
        s.configure("TEntry",           fieldbackground=BG3, foreground=TEXT,
                                        insertcolor=TEXT, bordercolor=BORDER,
                                        relief="flat", padding=6)
        s.configure("TButton",          background=ACCENT, foreground=BG,
                                        relief="flat", padding=[14,7],
                                        font=("Segoe UI Semibold", 10))
        s.map("TButton",                background=[("active", ACCENT2), ("disabled", BG3)],
                                        foreground=[("disabled", MUTED)])
        s.configure("Stop.TButton",     background=RED, foreground=BG)
        s.map("Stop.TButton",           background=[("active", "#ef4444")])
        s.configure("Ghost.TButton",    background=BG3, foreground=TEXT,
                                        relief="flat", padding=[10,6])
        s.map("Ghost.TButton",          background=[("active", BORDER)])
        s.configure("Warn.TButton",     background=AMBER, foreground=BG,
                                        relief="flat", padding=[10,6],
                                        font=("Segoe UI Semibold", 10))
        s.map("Warn.TButton",           background=[("active", "#f59e0b")])
        s.configure("TSeparator",       background=BORDER)
        s.configure("TCheckbutton",     background=BG2, foreground=TEXT)
        s.map("TCheckbutton",           background=[("active", BG2)])

    # ── Root layout ──────────────────────────
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=BG, pady=14)
        hdr.pack(fill="x", padx=24)

        badge = tk.Frame(hdr, bg=ACCENT, padx=8, pady=2)
        badge.pack(side="left", padx=(0, 12))
        tk.Label(badge, text="AI", bg=ACCENT, fg=BG, font=("Segoe UI Black", 9)).pack()

        tk.Label(hdr, text="Cognitive Architecture", bg=BG, fg=TEXT,
                 font=FONT_BIG).pack(side="left")

        sf = tk.Frame(hdr, bg=BG)
        sf.pack(side="right")
        self._dot      = tk.Label(sf, text="●", bg=BG, fg=MUTED, font=("Segoe UI", 14))
        self._dot.pack(side="left")
        self._stat_lbl = tk.Label(sf, text="idle", bg=BG, fg=MUTED, font=("Segoe UI", 9))
        self._stat_lbl.pack(side="left", padx=(4, 0))

        ttk.Separator(self, orient="horizontal").pack(fill="x")

        # Dependency banner (hidden until needed)
        self._dep_banner = tk.Frame(self, bg="#7c2d12", padx=16, pady=8)
        self._dep_lbl    = tk.Label(self._dep_banner, bg="#7c2d12", fg="#fef3c7",
                                     font=("Segoe UI", 9), anchor="w", justify="left")
        self._dep_lbl.pack(side="left", fill="x", expand=True)
        self._dep_fix_btn = ttk.Button(self._dep_banner, text="Install Packages",
                                        style="Warn.TButton", command=self._install_deps)
        self._dep_fix_btn.pack(side="right")

        # Notebook
        self._nb = ttk.Notebook(self)
        self._nb.pack(fill="both", expand=True)

        self._tab_launch   = ttk.Frame(self._nb, style="TFrame")
        self._tab_settings = ttk.Frame(self._nb, style="TFrame")
        self._tab_logs     = ttk.Frame(self._nb, style="TFrame")

        self._nb.add(self._tab_launch,   text="  Launch  ")
        self._nb.add(self._tab_settings, text="  Settings  ")
        self._nb.add(self._tab_logs,     text="  Logs  ")

        self._build_launch_tab()
        self._build_settings_tab()
        self._build_logs_tab()

        self._nb.select(int(self.settings.get("last_tab", 0)))
        self._nb.bind("<<NotebookTabChanged>>", self._on_tab_change)

        # Footer
        ft = tk.Frame(self, bg=BG, pady=6)
        ft.pack(fill="x", padx=24)
        self._py_lbl = tk.Label(ft, text=f"Python: {self._python_exe}",
                                 bg=BG, fg=MUTED, font=("Segoe UI", 8))
        self._py_lbl.pack(side="left")
        tk.Label(ft, text="v1.0", bg=BG, fg=MUTED, font=("Segoe UI", 8)).pack(side="right")

    # ── Launch tab ───────────────────────────
    def _build_launch_tab(self):
        p = self._tab_launch
        inner = tk.Frame(p, bg=BG, padx=24, pady=20)
        inner.pack(fill="both", expand=True)

        left = tk.Frame(inner, bg=BG)
        left.pack(side="left", fill="both", expand=True, padx=(0, 14))

        tk.Label(left, text="Select Mode", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 8))

        self._mode = tk.StringVar(value="web")

        self._web_card = self._mode_card(
            left, "web",
            title="🌐  Web UI",
            desc="Full browser interface\nwith chat, graph, debug",
            color=ACCENT,
        )
        self._web_card.pack(fill="x", pady=(0, 8))

        self._cli_card = self._mode_card(
            left, "cli",
            title="⌨  CLI",
            desc="Rich terminal interface\nfor power users",
            color=ACCENT2,
        )
        self._cli_card.pack(fill="x")

        # Right column
        right = tk.Frame(inner, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        # Graph stats card
        sc = tk.Frame(right, bg=BG2, padx=16, pady=12)
        sc.pack(fill="x", pady=(0, 12))
        tk.Label(sc, text="Knowledge Graph", bg=BG2, fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w")
        self._nodes_lbl = tk.Label(sc, text="—", bg=BG2, fg=TEXT,
                                    font=("Segoe UI Semibold", 20))
        self._nodes_lbl.pack(anchor="w")
        tk.Label(sc, text="nodes loaded", bg=BG2, fg=MUTED,
                 font=("Segoe UI", 8)).pack(anchor="w")
        self._edges_lbl = tk.Label(sc, text="—  edges", bg=BG2, fg=MUTED,
                                    font=("Segoe UI", 9))
        self._edges_lbl.pack(anchor="w", pady=(4, 0))
        ttk.Button(sc, text="Refresh", style="Ghost.TButton",
                   command=self._refresh_stats).pack(anchor="e", pady=(8, 0))

        # Port row
        pr = tk.Frame(right, bg=BG)
        pr.pack(fill="x", pady=(0, 6))
        tk.Label(pr, text="Port", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9), width=6, anchor="w").pack(side="left")
        self._port_var = tk.StringVar(value=self.settings.get("web_port", "7860"))
        ttk.Entry(pr, textvariable=self._port_var, width=8).pack(side="left", padx=(4, 0))
        self._open_browser_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(pr, text="Open browser", variable=self._open_browser_var,
                        style="TCheckbutton").pack(side="left", padx=(10, 0))

        # Launch / Stop
        br = tk.Frame(right, bg=BG)
        br.pack(fill="x", pady=(4, 0))
        self._launch_btn = ttk.Button(br, text="▶  Launch", command=self._launch)
        self._launch_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._stop_btn = ttk.Button(br, text="■  Stop", style="Stop.TButton",
                                     command=self._stop, state="disabled")
        self._stop_btn.pack(side="left")

        self._url_lbl = tk.Label(right, text="", bg=BG, fg=GREEN,
                                  font=("Segoe UI", 9), cursor="hand2")
        self._url_lbl.pack(anchor="w", pady=(6, 0))
        self._url_lbl.bind("<Button-1>", lambda e: self._open_url())

        self._refresh_stats()

    def _mode_card(self, parent, value, title, desc, color) -> tk.Frame:
        card = tk.Frame(parent, bg=BG2, padx=14, pady=10, cursor="hand2")
        ind  = tk.Label(card, text="", bg=BG2, fg=color,
                        font=("Segoe UI", 18), width=2)
        ind.pack(side="left")
        tf = tk.Frame(card, bg=BG2)
        tf.pack(side="left", fill="both", expand=True, padx=(8, 0))
        tl = tk.Label(tf, text=title, bg=BG2, fg=TEXT,
                      font=("Segoe UI Semibold", 11), anchor="w")
        tl.pack(anchor="w")
        dl = tk.Label(tf, text=desc, bg=BG2, fg=MUTED,
                      font=("Segoe UI", 8), anchor="w", justify="left")
        dl.pack(anchor="w")

        def select(event=None):
            self._mode.set(value)
            self._refresh_cards()

        for w in (card, ind, tf, tl, dl):
            w.bind("<Button-1>", select)

        card._indicator = ind
        card._color     = color
        card._value     = value
        return card

    def _refresh_cards(self):
        for card in (self._web_card, self._cli_card):
            sel = card._value == self._mode.get()
            card.config(
                highlightbackground=card._color if sel else BORDER,
                highlightthickness=2 if sel else 1,
                highlightcolor=card._color if sel else BORDER,
            )
            card._indicator.config(text="◉" if sel else "○")

    def _refresh_stats(self):
        try:
            nd = VAULT_PATH / "nodes"
            if nd.exists():
                n = sum(1 for _ in nd.rglob("*.md"))
                self._nodes_lbl.config(text=str(n), fg=GREEN)
                self._edges_lbl.config(text=f"{n * 2 // 3}+ edges (est.)")
            else:
                self._nodes_lbl.config(text="0", fg=AMBER)
                self._edges_lbl.config(text="vault not found")
        except Exception:
            self._nodes_lbl.config(text="?", fg=RED)

    # ── Settings tab ─────────────────────────
    def _build_settings_tab(self):
        p = self._tab_settings
        inner = tk.Frame(p, bg=BG, padx=28, pady=20)
        inner.pack(fill="both", expand=True)

        def section(text):
            tk.Label(inner, text=text, bg=BG, fg=ACCENT,
                     font=("Segoe UI Semibold", 10)).pack(anchor="w", pady=(14, 4))
            ttk.Separator(inner, orient="horizontal").pack(fill="x", pady=(0, 8))

        def row(label, var, show=""):
            r = tk.Frame(inner, bg=BG)
            r.pack(fill="x", pady=3)
            tk.Label(r, text=label, bg=BG, fg=MUTED,
                     font=("Segoe UI", 9), width=22, anchor="w").pack(side="left")
            e = ttk.Entry(r, textvariable=var, show=show)
            e.pack(side="left", fill="x", expand=True)
            return e

        # API Keys
        section("API Keys")
        self._ant_key = tk.StringVar(value=self.settings.get("anthropic_key", ""))
        self._or_key  = tk.StringVar(value=self.settings.get("openrouter_key", ""))
        row("Anthropic API Key",  self._ant_key,  show="•")
        row("OpenRouter API Key", self._or_key,   show="•")
        tk.Label(inner,
                 text="Keys are saved to .launcher_settings.json and injected as env vars at launch.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 8),
                 wraplength=560, justify="left").pack(anchor="w", pady=(4, 0))

        # Web Server
        section("Web Server")
        self._host_var = tk.StringVar(value=self.settings.get("web_host", "0.0.0.0"))
        row("Host", self._host_var)
        row("Port", self._port_var)

        # Python Interpreter
        section("Python Interpreter")
        self._py_var = tk.StringVar(value=self._python_exe)
        py_row = tk.Frame(inner, bg=BG)
        py_row.pack(fill="x", pady=3)
        tk.Label(py_row, text="Python executable", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9), width=22, anchor="w").pack(side="left")
        ttk.Entry(py_row, textvariable=self._py_var).pack(side="left", fill="x", expand=True)
        ttk.Button(py_row, text="Browse…", style="Ghost.TButton",
                   command=self._browse_python).pack(side="left", padx=(4, 0))

        # Auto-detect button
        ab = tk.Frame(inner, bg=BG)
        ab.pack(fill="x", pady=(4, 0))
        ttk.Button(ab, text="Auto-detect Python", style="Ghost.TButton",
                   command=self._auto_detect_python).pack(side="left")
        self._detect_result = tk.Label(ab, text="", bg=BG, fg=MUTED, font=("Segoe UI", 8))
        self._detect_result.pack(side="left", padx=(10, 0))

        # Save
        ttk.Button(inner, text="Save Settings",
                   command=self._save_settings).pack(anchor="e", pady=(24, 0))

    def _browse_python(self):
        path = filedialog.askopenfilename(
            title="Select Python Executable",
            filetypes=[("Python", "python.exe python3.exe python3"), ("All", "*")],
        )
        if path:
            self._py_var.set(path)

    def _auto_detect_python(self):
        self._detect_result.config(text="Detecting…", fg=AMBER)
        self.update_idletasks()
        found = find_project_python()
        self._py_var.set(found)
        ok = _can_import(found, "frontmatter")
        self._detect_result.config(
            text=f"✓ packages OK" if ok else "⚠ packages missing",
            fg=GREEN if ok else RED,
        )

    def _save_settings(self):
        new_py = self._py_var.get().strip()
        self._python_exe = new_py or self._python_exe
        self._py_lbl.config(text=f"Python: {self._python_exe}")
        self.settings.update({
            "anthropic_key":  self._ant_key.get().strip(),
            "openrouter_key": self._or_key.get().strip(),
            "web_port":       self._port_var.get().strip(),
            "web_host":       self._host_var.get().strip(),
            "python_exe":     self._python_exe,
        })
        save_settings(self.settings)
        messagebox.showinfo("Saved", "Settings saved.", parent=self)
        # Re-run dep check with new interpreter
        self._start_dep_check()

    # ── Logs tab ─────────────────────────────
    def _build_logs_tab(self):
        p = self._tab_logs
        hdr = tk.Frame(p, bg=BG, padx=16, pady=8)
        hdr.pack(fill="x")
        tk.Label(hdr, text="Process Output", bg=BG, fg=TEXT,
                 font=FONT_TITLE).pack(side="left")
        ttk.Button(hdr, text="Clear", style="Ghost.TButton",
                   command=self._clear_logs).pack(side="right")

        self._log_box = scrolledtext.ScrolledText(
            p, bg="#070a12", fg=TEXT, font=FONT_MONO,
            relief="flat", bd=0, wrap="word",
            insertbackground=TEXT, state="disabled",
        )
        self._log_box.pack(fill="both", expand=True)
        self._log_box.tag_config("info",  foreground=TEXT)
        self._log_box.tag_config("ok",    foreground=GREEN)
        self._log_box.tag_config("warn",  foreground=AMBER)
        self._log_box.tag_config("error", foreground=RED)
        self._log_box.tag_config("dim",   foreground=MUTED)
        self._log_box.tag_config("url",   foreground=ACCENT)

    def _log(self, line: str):
        self.after(0, self._log_append, line)

    def _log_append(self, line: str):
        ll  = line.lower()
        tag = "info"
        if any(k in ll for k in ("error", "traceback", "failed", "exception", "no module")):
            tag = "error"
        elif any(k in ll for k in ("warning", "warn")):
            tag = "warn"
        elif any(k in ll for k in ("started", "running", "ready", "uvicorn", "application startup")):
            tag = "ok"
        elif line.lstrip().startswith("http"):
            tag = "url"
        elif any(k in ll for k in ("debug", "info")):
            tag = "dim"

        self._log_box.config(state="normal")
        self._log_box.insert("end", line + "\n", tag)
        self._log_box.see("end")
        self._log_box.config(state="disabled")

    def _clear_logs(self):
        self._log_box.config(state="normal")
        self._log_box.delete("1.0", "end")
        self._log_box.config(state="disabled")

    # ── Dependency check ─────────────────────
    def _start_dep_check(self):
        self._dep_banner.pack_forget()
        self._set_status("checking…", AMBER)
        DepCheckThread(self._python_exe, self._on_dep_result).start()

    def _on_dep_result(self, missing: list):
        self.after(0, self._show_dep_result, missing)

    def _show_dep_result(self, missing: list):
        if missing:
            self._dep_ok = False
            msg = (f"⚠  Missing packages: {', '.join(missing)}\n"
                   f"Python: {self._python_exe}")
            self._dep_lbl.config(text=msg)
            self._dep_banner.pack(fill="x", before=self._nb)
            self._set_status("deps missing", RED)
        else:
            self._dep_ok = True
            self._dep_banner.pack_forget()
            self._set_status("idle", MUTED)

    def _install_deps(self):
        req = str(REQUIREMENTS)
        self._log(f"[Launcher] Installing: {self._python_exe} -m pip install -r {req}")
        self._nb.select(2)
        self._dep_fix_btn.config(state="disabled")

        def on_line(line):
            self._log(line)

        def on_done():
            self.after(0, self._dep_fix_btn.config, {"state": "normal"})
            self.after(200, self._start_dep_check)

        ProcessThread(
            cmd=[self._python_exe, "-m", "pip", "install", "-r", req],
            cwd=ROOT, env=os.environ.copy(),
            on_line=on_line, on_done=on_done,
        ).start()

    # ── Launch / Stop ────────────────────────
    def _make_env(self) -> dict:
        env = os.environ.copy()
        ant = self._ant_key.get().strip()
        orr = self._or_key.get().strip()
        if ant: env["ANTHROPIC_API_KEY"]  = ant
        if orr: env["OPENROUTER_API_KEY"] = orr
        return env

    def _launch(self):
        if self._process_thread and self._process_thread.is_alive():
            messagebox.showwarning("Already Running",
                                   "Stop the current process first.", parent=self)
            return

        if self._dep_ok is False:
            if not messagebox.askyesno("Packages Missing",
                                       "Some packages are missing. Launch anyway?",
                                       parent=self):
                return

        mode = self._mode.get()
        port = self._port_var.get().strip() or "7860"
        host = self._host_var.get().strip() or "0.0.0.0"
        py   = self._python_exe

        # CLI — open in a real terminal window
        if mode == "cli":
            if sys.platform == "win32":
                subprocess.Popen(
                    ["start", "cmd", "/k", py, str(ROOT / "main.py")],
                    shell=True, cwd=str(ROOT), env=self._make_env(),
                )
            else:
                subprocess.Popen(
                    ["x-terminal-emulator", "-e", py, str(ROOT / "main.py")],
                    cwd=str(ROOT), env=self._make_env(),
                )
            self._log(f"[Launcher] CLI opened in new terminal  ({py})")
            return

        # Web UI
        cmd = [py, str(ROOT / "start_web.py"), "--port", port, "--host", host]
        self._clear_logs()
        self._log(f"[Launcher] Starting web server…")
        self._log(f"  {' '.join(cmd)}")
        self._set_status("starting", AMBER)
        self._launch_btn.config(state="disabled")
        self._stop_btn.config(state="normal")
        self._url_lbl.config(text="")

        url          = f"http://localhost:{port}"
        open_browser = self._open_browser_var.get()
        _opened      = [False]

        def on_line(line: str):
            self._log(line)
            if not _opened[0] and open_browser and "application startup complete" in line.lower():
                _opened[0] = True
                self.after(800, lambda: webbrowser.open(url))
                self.after(0,   lambda: self._url_lbl.config(text=f"→ {url}"))
                self.after(0,   lambda: self._set_status("running", GREEN))

        def on_done():
            self.after(0, self._on_process_done)

        self._process_thread = ProcessThread(
            cmd=cmd, cwd=ROOT, env=self._make_env(),
            on_line=on_line, on_done=on_done,
        )
        self._process_thread.start()
        self._nb.select(2)
        self._log(f"[Launcher] Browser will open automatically once ready.")

    def _stop(self):
        if self._process_thread:
            self._process_thread.stop()
            self._log("[Launcher] Stop signal sent.")
        self._set_status("stopping", AMBER)
        self._stop_btn.config(state="disabled")

    def _on_process_done(self):
        self._log("[Launcher] Process exited.")
        self._set_status("idle", MUTED)
        self._launch_btn.config(state="normal")
        self._stop_btn.config(state="disabled")
        self._url_lbl.config(text="")

    # ── Status ───────────────────────────────
    def _set_status(self, label: str, color: str):
        self._dot.config(fg=color)
        self._stat_lbl.config(text=label, fg=color)

    def _open_url(self):
        webbrowser.open(f"http://localhost:{self._port_var.get().strip() or '7860'}")

    def _on_tab_change(self, event):
        self.settings["last_tab"] = self._nb.index(self._nb.select())

    def _on_close(self):
        if self._process_thread and self._process_thread.is_alive():
            if messagebox.askyesno("Quit", "A process is still running. Stop it and quit?",
                                   parent=self):
                self._process_thread.stop()
            else:
                return
        save_settings(self.settings)
        self.destroy()


# ══════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════
if __name__ == "__main__":
    app = LauncherApp()
    app.after(50, app._refresh_cards)
    app.mainloop()
