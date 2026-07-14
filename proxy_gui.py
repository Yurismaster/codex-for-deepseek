
"""Codex DeepSeek Proxy GUI - system tray toggle between V4 Pro and V4 Flash."""

import json
import os
import sys
import re
import time
import uuid
import hashlib
import random
import threading
import traceback
import tkinter as tk
from tkinter import ttk

from flask import Flask, request, Response, jsonify, stream_with_context
import requests as http_requests
import pystray
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Shared state
# custom_api_key overrides any key from request header when non-empty
# ---------------------------------------------------------------------------
custom_api_key = ''
current_model = "deepseek-v4-pro"  # Toggled by GUI
proxy_running = threading.Event()
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(BASE_DIR, "proxy_gui.log")
RC_STORE = os.path.join(BASE_DIR, "reasoning_store.json")
UPSTREAM_BASE = "https://api.deepseek.com"
CONFIG_FILE = os.path.join(BASE_DIR, "proxy_config.json")
UPSTREAM_TIMEOUT = 300

import logging
logging.basicConfig(filename=LOG, level=logging.INFO,
                    format="%(asctime)s %(message)s")
log = logging.getLogger("proxy")

# ---------------------------------------------------------------------------
# Config persistence
# ---------------------------------------------------------------------------
def _load_config():
    global custom_api_key, current_model
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        custom_api_key = cfg.get("api_key", "")
        current_model = cfg.get("model", "deepseek-v4-pro")
        log.info("Loaded config: key=%s, model=%s",
                 "***" if custom_api_key else "(none)", current_model)
    except (FileNotFoundError, json.JSONDecodeError):
        custom_api_key = ""
        log.info("No config file found, using defaults")

def _save_config():
    cfg = {"api_key": custom_api_key, "model": current_model}
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

def _sanitize_key(raw):
    key = raw.strip().replace("\n", "").replace("\r", "").replace("\t", "")
    key = key.replace("'", "").replace('"', '')
    m = re.match(r"^(?:Bearer\\s+)?(sk-[a-zA-Z0-9]{30,})$", key, re.IGNORECASE)
    if m:
        return m.group(1)
    if re.search(r"[^\\x20-\\x7e]", key):
        return ""
    if len(key) < 20:
        return ""
    return key

# ---------------------------------------------------------------------------
# Helpers (same as codex_proxy.py)
# ---------------------------------------------------------------------------
def _rid(prefix="resp"):
    return f"{prefix}_{uuid.uuid4().hex[:24]}"

def _sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

_rc_store = {}

def _load_rc_store():
    global _rc_store
    try:
        with open(RC_STORE, "r", encoding="utf-8") as f:
            _rc_store = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        _rc_store = {}

def _save_rc_store():
    with open(RC_STORE, "w", encoding="utf-8") as f:
        json.dump(_rc_store, f, ensure_ascii=False)

def _hash(text):
    return hashlib.md5(text.encode()).hexdigest()

def _store_reasoning(text, reasoning, tool_call_ids=None):
    if not reasoning:
        return
    tc_part = "|".join(sorted(tool_call_ids)) if tool_call_ids else ""
    h = _hash(text + "::" + tc_part)
    _rc_store[h] = reasoning
    if tool_call_ids:
        for tc_id in tool_call_ids:
            _rc_store[f"tc_{tc_id}"] = reasoning
    _save_rc_store()

def _lookup_reasoning(text, tool_call_ids=None):
    tc_part = "|".join(sorted(tool_call_ids)) if tool_call_ids else ""
    h = _hash(text + "::" + tc_part)
    return _rc_store.get(h, "")

def _retry_post(url, json_data, headers, stream=False, timeout=300, max_retries=3):
    last_response = None
    for attempt in range(max_retries + 1):
        try:
            r = http_requests.post(url, json=json_data, headers=headers,
                                   stream=stream, timeout=(30, timeout))
            if r.status_code < 500:
                return r
            log.warning("UPSTREAM %d attempt %d/%d", r.status_code, attempt+1, max_retries+1)
            last_response = r
        except (http_requests.exceptions.Timeout, http_requests.exceptions.ConnectionError) as e:
            log.warning("UPSTREAM %s attempt %d/%d", type(e).__name__, attempt+1, max_retries+1)
            last_response = None
        if attempt < max_retries:
            time.sleep((2 ** attempt) + random.uniform(0.1, 0.5))
    if last_response is not None:
        return last_response
    raise http_requests.exceptions.ConnectionError(f"Unreachable after {max_retries+1} attempts")

# ---------------------------------------------------------------------------
# Convert input (same logic, uses current_model)
# ---------------------------------------------------------------------------
def _convert_input(body):
    messages = []
    if body.get("instructions"):
        messages.append({"role": "system", "content": body["instructions"]})
    inp = body.get("input", [])
    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
        return messages
    if not isinstance(inp, list):
        return messages
    pending_tc = []
    pending_assistant = None

    def _emit_pending():
        nonlocal pending_assistant
        if not pending_assistant:
            return
        tc_ids = [tc["id"] for tc in pending_tc] if pending_tc else None
        stored_rc = _lookup_reasoning(pending_assistant.get("content", "") or "", tc_ids)
        if stored_rc:
            pending_assistant["reasoning_content"] = stored_rc
        messages.append(pending_assistant)
        pending_assistant = None

    def _emit_tc():
        nonlocal pending_tc
        if pending_tc:
            rc = ""
            for tc in pending_tc:
                rc = _rc_store.get(f"tc_{tc['id']}", "")
                if rc:
                    break
            msg = {"role": "assistant", "content": None, "tool_calls": list(pending_tc)}
            if rc:
                msg["reasoning_content"] = rc
            messages.append(msg)
            pending_tc = []

    for item in inp:
        if isinstance(item, str):
            _emit_pending()
            _emit_tc()
            messages.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            continue
        t = item.get("type", "")
        if t == "function_call":
            pending_tc.append({
                "id": item.get("call_id", _rid("call")),
                "type": "function",
                "function": {"name": item.get("name", ""), "arguments": item.get("arguments", "{}")},
            })
        elif t == "function_call_output":
            if pending_assistant:
                tc_ids = [tc["id"] for tc in pending_tc] if pending_tc else None
                stored_rc = _lookup_reasoning(pending_assistant.get("content", "") or "", tc_ids)
                if stored_rc:
                    pending_assistant["reasoning_content"] = stored_rc
                if pending_tc:
                    pending_assistant["tool_calls"] = list(pending_tc)
                    pending_tc = []
                messages.append(pending_assistant)
                pending_assistant = None
            else:
                _emit_tc()
            tool_output = item.get("output", "")
            if isinstance(tool_output, list):
                parts = []
                for p in tool_output:
                    if isinstance(p, str):
                        parts.append(p)
                    elif isinstance(p, dict) and p.get("type") in ("input_text", "text", "output_text"):
                        parts.append(p.get("text", ""))
                tool_output = "\n".join(parts)
            messages.append({"role": "tool", "tool_call_id": item.get("call_id", ""), "content": tool_output})
        else:
            _emit_pending()
            _emit_tc()
            role = item.get("role", "user")
            if role == "developer":
                role = "system"
            content = item.get("content", "")
            if isinstance(content, list):
                parts = []
                for p in content:
                    if isinstance(p, str):
                        parts.append(p)
                    elif isinstance(p, dict) and p.get("type") in ("input_text", "text", "output_text"):
                        parts.append(p.get("text", ""))
                content = "\n".join(parts)
            msg = {}
            if role:
                msg["role"] = role
            if content is not None:
                msg["content"] = content
            if role == "assistant":
                pending_assistant = msg
                continue
            if msg:
                messages.append(msg)
    _emit_pending()
    _emit_tc()
    return messages

def _convert_tools(tools):
    if not tools:
        return None
    out = []
    for tool in tools:
        if tool.get("type") == "function":
            func = {"name": tool.get("name", "")}
            if tool.get("description"):
                func["description"] = tool["description"]
            if tool.get("parameters"):
                func["parameters"] = tool["parameters"]
            out.append({"type": "function", "function": func})
    return out or None

# ---------------------------------------------------------------------------
# Flask endpoint
# ---------------------------------------------------------------------------
@app.route("/v1/responses", methods=["POST"])
def handle():
    auth = request.headers.get("Authorization", "")
    header_key = auth.replace("Bearer ", "") if auth.startswith("Bearer ") else ""
    api_key = custom_api_key if custom_api_key else header_key
    if not api_key:
        return jsonify({"error": {"message": "No API key"}}), 401

    raw = request.get_data(as_text=True)
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return jsonify({"error": {"message": "Bad JSON"}}), 400

    # Always use current_model (toggled from GUI)
    model = current_model
    stream = body.get("stream", False)
    messages = _convert_input(body)
    cc = {"model": model, "messages": messages, "stream": stream}
    cc_tools = _convert_tools(body.get("tools"))
    if cc_tools:
        cc["tools"] = cc_tools
    if body.get("tool_choice"):
        cc["tool_choice"] = body["tool_choice"]
    for k in ("temperature", "top_p", "max_tokens", "max_completion_tokens"):
        if k in body:
            cc[k] = body[k]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    timeout_val = int(os.environ.get("CODEX_PROXY_TIMEOUT", UPSTREAM_TIMEOUT))

    log.info("FWD: model=%s msgs=%d tools=%d", model, len(messages), len(cc.get("tools", [])))

    if stream:
        return _stream(cc, headers, model, timeout_val)
    try:
        r = _retry_post(f"{UPSTREAM_BASE}/chat/completions", json_data=cc, headers=headers, timeout=timeout_val)
        r.raise_for_status()
        return jsonify(_cc_to_responses(r.json(), model))
    except Exception as e:
        log.error("UPSTREAM: %s", e)
        return jsonify({"error": {"message": str(e)}}), 502

def _cc_to_responses(data, model):
    choice = data.get("choices", [{}])[0]
    msg = choice.get("message", {})
    content_text = msg.get("content") or ""
    return {
        "id": _rid(),
        "object": "response",
        "model": model,
        "status": "completed",
        "output": [{"type": "message", "id": _rid("msg"), "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": content_text}]}],
        "usage": {
            "input_tokens": data.get("usage", {}).get("prompt_tokens", 0),
            "output_tokens": data.get("usage", {}).get("completion_tokens", 0),
            "total_tokens": data.get("usage", {}).get("total_tokens", 0),
        },
    }

def _stream(cc, headers, model, timeout_val=300):
    resp_id = _rid()
    msg_id = _rid("msg")
    created = int(time.time())
    stream_error = None
    def gen():
        nonlocal created, stream_error
        try:
            r = _retry_post(f"{UPSTREAM_BASE}/chat/completions", json_data=cc,
                            headers=headers, stream=True, timeout=timeout_val)
            if r.status_code >= 400:
                log.error("UPSTREAM %d: %s", r.status_code, r.text[:500])
            r.raise_for_status()
            full_text = ""
            full_reasoning = ""
            tool_calls_acc = {}
            has_content = False
            final_usage = {}
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    final_usage = chunk["usage"]
                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                finish = choices[0].get("finish_reason")
                reasoning = delta.get("reasoning_content")
                if reasoning:
                    full_reasoning += reasoning
                content = delta.get("content")
                if content:
                    if not has_content:
                        has_content = True
                        yield _sse("response.created", {"type": "response.created",
                            "response": {"id": resp_id, "object": "response", "created_at": created,
                                         "model": model, "status": "in_progress", "output": [], "metadata": {}}})
                        yield _sse("response.output_item.added", {"type": "response.output_item.added",
                            "output_index": 0,
                            "item": {"type": "message", "id": msg_id, "status": "in_progress",
                                     "role": "assistant", "content": []}})
                        yield _sse("response.content_part.added", {"type": "response.content_part.added",
                            "output_index": 0, "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []}})
                    full_text += content
                    yield _sse("response.output_text.delta", {"type": "response.output_text.delta",
                        "output_index": 0, "content_index": 0, "delta": content})
                tc_delta = delta.get("tool_calls")
                if tc_delta:
                    if not has_content:
                        has_content = True
                        yield _sse("response.created", {"type": "response.created",
                            "response": {"id": resp_id, "object": "response", "created_at": created,
                                         "model": model, "status": "in_progress", "output": [], "metadata": {}}})
                    for tc in tc_delta:
                        idx = tc.get("index", 0)
                        if idx not in tool_calls_acc:
                            tool_calls_acc[idx] = {"id": tc.get("id", _rid("call")), "name": "", "arguments": ""}
                        if tc.get("id"):
                            tool_calls_acc[idx]["id"] = tc["id"]
                        fn = tc.get("function", {})
                        if fn.get("name"):
                            tool_calls_acc[idx]["name"] = fn["name"]
                        if fn.get("arguments"):
                            tool_calls_acc[idx]["arguments"] += fn["arguments"]
                if finish in ("stop", "tool_calls"):
                    break
            tc_ids = [tool_calls_acc[i]["id"] for i in sorted(tool_calls_acc.keys())] if tool_calls_acc else None
            _store_reasoning(full_text, full_reasoning, tc_ids)
            if not has_content and not tool_calls_acc:
                yield _sse("response.created", {"type": "response.created",
                    "response": {"id": resp_id, "object": "response", "created_at": created,
                                 "model": model, "status": "in_progress", "output": [], "metadata": {}}})
                yield _sse("response.output_item.added", {"type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "message", "id": msg_id, "status": "in_progress",
                             "role": "assistant", "content": []}})
                yield _sse("response.content_part.added", {"type": "response.content_part.added",
                    "output_index": 0, "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []}})
            if has_content:
                yield _sse("response.output_text.done", {"type": "response.output_text.done",
                    "output_index": 0, "content_index": 0, "text": full_text})
                yield _sse("response.output_item.done", {"type": "response.output_item.done",
                    "output_index": 0,
                    "item": {"type": "message", "id": msg_id, "status": "completed", "role": "assistant",
                             "content": [{"type": "output_text", "text": full_text, "annotations": []}]}})
            for idx in sorted(tool_calls_acc.keys()):
                tc = tool_calls_acc[idx]
                fc_id = _rid("fc")
                oi = 1 + idx
                yield _sse("response.output_item.added", {"type": "response.output_item.added",
                    "output_index": oi,
                    "item": {"type": "function_call", "id": fc_id, "call_id": tc["id"],
                             "name": tc["name"], "arguments": tc["arguments"], "status": "completed"}})
                yield _sse("response.output_item.done", {"type": "response.output_item.done",
                    "output_index": oi,
                    "item": {"type": "function_call", "id": fc_id, "call_id": tc["id"],
                             "name": tc["name"], "arguments": tc["arguments"], "status": "completed"}})
            final_output = [{"type": "message", "id": msg_id, "status": "completed",
                "role": "assistant", "content": [{"type": "output_text", "text": full_text, "annotations": []}]}]
            for idx in sorted(tool_calls_acc.keys()):
                tc = tool_calls_acc[idx]
                final_output.append({"type": "function_call", "id": _rid("fc"), "call_id": tc["id"],
                    "name": tc["name"], "arguments": tc["arguments"], "status": "completed"})
            log.info("SENDING completed text_len=%d tools=%d rc_len=%d",
                     len(full_text), len(tool_calls_acc), len(full_reasoning))
            yield _sse("response.completed", {"type": "response.completed",
                "response": {"id": resp_id, "object": "response", "created_at": created,
                    "model": model, "status": "completed", "output": final_output,
                    "parallel_tool_calls": True,
                    "usage": {"input_tokens": final_usage.get("prompt_tokens", 0),
                              "output_tokens": final_usage.get("completion_tokens", 0),
                              "total_tokens": final_usage.get("total_tokens", 0)},
                    "metadata": {}}})
        except Exception as e:
            stream_error = str(e)
            log.error("STREAM: %s\n%s", e, traceback.format_exc())
        # Always send response.completed so Codex doesn't hang on stream error
        if stream_error:
            yield _sse("response.completed", {"type": "response.completed",
                "response": {"id": resp_id, "object": "response", "created_at": created,
                    "model": model, "status": "failed", "output": [],
                    "metadata": {"error": stream_error}}})
            yield _sse("error", {"type": "server_error", "message": stream_error})
    return Response(stream_with_context(gen()), content_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"})

@app.route("/v1/models", methods=["GET"])
def models():
    return jsonify({"object": "list", "data": [
        {"id": "deepseek-v4-pro", "object": "model", "owned_by": "deepseek"},
        {"id": "deepseek-v4-flash", "object": "model", "owned_by": "deepseek"},
        {"id": "glm-5.1", "object": "model", "owned_by": "zhipu"},
    ]})

# ---------------------------------------------------------------------------
# Flask runner (background thread)
# ---------------------------------------------------------------------------
def run_proxy():
    _load_rc_store()
    log.info("Proxy starting on 127.0.0.1:9090, model=%s", current_model)
    proxy_running.set()
    app.run(host="127.0.0.1", port=9090, threaded=True, use_reloader=False)

# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
class ProxyGUI:
    def __init__(self):
        _load_config()
        self.root = tk.Tk()
        self.root.title("Codex DeepSeek Proxy")
        self.root.geometry("380x340")
        self.root.resizable(False, False)
        self.root.configure(bg="#1e1e2e")
        self._key_visible = False

        # Style
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#1e1e2e")
        style.configure("TLabel", background="#1e1e2e", foreground="#cdd6f4", font=("Segoe UI", 10))
        style.configure("Header.TLabel", font=("Segoe UI", 14, "bold"), foreground="#cba6f7")
        style.configure("Status.TLabel", font=("Segoe UI", 9))

        self._build_ui()
        if custom_api_key:
            self._set_key_entry(custom_api_key)
        self._create_tray_icon()
        self.root.protocol("WM_DELETE_WINDOW", self._hide_to_tray)

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=20)
        main.pack(fill="both", expand=True)

        # Title
        ttk.Label(main, text="Codex DeepSeek Proxy", style="Header.TLabel").pack(anchor="w")

        # Status row
        status_frame = ttk.Frame(main)
        status_frame.pack(fill="x", pady=(8, 12))
        self.status_dot = tk.Canvas(status_frame, width=10, height=10,
                                    bg="#1e1e2e", highlightthickness=0)
        self.status_dot.pack(side="left", padx=(0, 6))
        self._draw_dot("gray")
        self.status_label = ttk.Label(status_frame, text="Starting...", style="Status.TLabel")
        self.status_label.pack(side="left")

        # Model selector
        ttk.Label(main, text="Model", font=("Segoe UI", 10, "bold"),
                  foreground="#a6adc8").pack(anchor="w", pady=(8, 4))

        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill="x")

        self.btn_pro = tk.Button(btn_frame, text="V4 Pro", font=("Segoe UI", 10, "bold"),
                                  bg="#cba6f7", fg="#1e1e2e", relief="flat",
                                  activebackground="#b4befe", activeforeground="#1e1e2e",
                                  bd=0, padx=20, pady=6,
                                  command=lambda: self._switch_model("deepseek-v4-pro"))
        self.btn_pro.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.btn_flash = tk.Button(btn_frame, text="V4 Flash", font=("Segoe UI", 10),
                                    bg="#313244", fg="#cdd6f4", relief="flat",
                                    activebackground="#45475a", activeforeground="#cdd6f4",
                                    bd=0, padx=20, pady=6,
                                    command=lambda: self._switch_model("deepseek-v4-flash"))
        self.btn_flash.pack(side="left", fill="x", expand=True, padx=(4, 0))

        # Info label
        self.model_info = ttk.Label(main, text="", font=("Segoe UI", 8), foreground="#a6adc8")
        self.model_info.pack(anchor="w", pady=(6, 8))

        # API Key section
        ttk.Label(main, text="API Key", font=("Segoe UI", 10, "bold"),
                  foreground="#a6adc8").pack(anchor="w", pady=(8, 4))

        key_frame = ttk.Frame(main)
        key_frame.pack(fill="x")

        self.key_entry = tk.Entry(key_frame, font=("Segoe UI", 9),
                                  bg="#313244", fg="#cdd6f4", insertbackground="#cdd6f4",
                                  relief="flat", bd=4, show="*")
        self.key_entry.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.key_entry.bind("<FocusOut>", lambda e: self._on_key_changed())
        self.key_entry.bind("<Return>", lambda e: self._on_key_changed())

        self.eye_btn = tk.Button(key_frame, text="\U0001F441", font=("Segoe UI", 10),
                                  bg="#45475a", fg="#cdd6f4", relief="flat",
                                  activebackground="#585b70", activeforeground="#cdd6f4",
                                  bd=0, padx=6, pady=2,
                                  command=self._toggle_key_visibility)
        self.eye_btn.pack(side="right")

        self.key_hint = ttk.Label(main, text="", style="Small.TLabel")
        self.key_hint.pack(anchor="w", pady=(2, 0))
        self._update_key_hint()

        # Bottom bar
        bottom = ttk.Frame(main)
        bottom.pack(fill="x", side="bottom")
        ttk.Label(bottom, text="Minimize to tray  ",
                  font=("Segoe UI", 8), foreground="#585b70").pack(side="right")

        self._update_model_ui()

    def _draw_dot(self, color):
        self.status_dot.delete("all")
        self.status_dot.create_oval(1, 1, 9, 9, fill=color, outline="")

    def _switch_model(self, model):
        global current_model
        current_model = model
        _save_config()
        self._update_model_ui()
        log.info("Model switched to %s", model)

    def _update_model_ui(self):
        is_pro = current_model == "deepseek-v4-pro"
        self.btn_pro.configure(
            bg="#cba6f7" if is_pro else "#313244",
            fg="#1e1e2e" if is_pro else "#cdd6f4",
            font=("Segoe UI", 10, "bold") if is_pro else ("Segoe UI", 10))
        self.btn_flash.configure(
            bg="#313244" if is_pro else "#f5c2e7",
            fg="#cdd6f4" if is_pro else "#1e1e2e",
            font=("Segoe UI", 10) if is_pro else ("Segoe UI", 10, "bold"))
        name = "DeepSeek V4 Pro" if is_pro else "DeepSeek V4 Flash"
        detail = "Full model, deep reasoning, higher cost" if is_pro else "Fast model, lighter reasoning, lower cost"
        self.model_info.configure(text=f"{name}  " + chr(0x2014) + f"  {detail}")

    def _set_key_entry(self, key):
        self.key_entry.delete(0, "end")
        self.key_entry.insert(0, key)

    def _on_key_changed(self):
        global custom_api_key
        raw = self.key_entry.get()
        sanitized = _sanitize_key(raw)
        if sanitized and sanitized != raw:
            self._set_key_entry(sanitized)
            raw = sanitized
        if raw != custom_api_key:
            custom_api_key = raw
            _save_config()
            self._update_key_hint()
            log.info("API key updated (len=%d)", len(custom_api_key))

    def _toggle_key_visibility(self):
        self._key_visible = not self._key_visible
        self.key_entry.configure(show="" if self._key_visible else "*")
        self.eye_btn.configure(
            text="\U0001F441" if not self._key_visible else "\U0001F440",
            bg="#cba6f7" if self._key_visible else "#45475a",
            fg="#1e1e2e" if self._key_visible else "#cdd6f4"
        )

    def _update_key_hint(self):
        if custom_api_key:
            masked = custom_api_key[:5] + "..." + custom_api_key[-4:]
            self.key_hint.configure(text=f"Using: {masked}", foreground="#a6e3a1")
        else:
            self.key_hint.configure(
                text="Leave empty to use key from Codex settings / environment",
                foreground="#f38ba8")

    def _create_tray_icon(self):
        # Generate a simple tray icon
        img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([2, 2, 30, 30], radius=6, fill="#cba6f7")
        draw.rounded_rectangle([8, 8, 24, 24], radius=4, fill="#1e1e2e")
        draw.text((13, 10), "D", fill="#cba6f7")

        menu = pystray.Menu(
            pystray.MenuItem("Show", self._show_window, default=True),
            pystray.MenuItem("Switch to V4 Pro", lambda: self._switch_model("deepseek-v4-pro")),
            pystray.MenuItem("Switch to V4 Flash", lambda: self._switch_model("deepseek-v4-flash")),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", self._quit),
        )
        self.tray = pystray.Icon("codex-proxy", img, "Codex DeepSeek Proxy", menu)

    def _show_window(self):
        self.root.after(0, self.root.deiconify)

    def _hide_to_tray(self):
        self.root.withdraw()

    def _quit(self):
        self.tray.stop()
        self.root.after(0, self.root.destroy)
        os._exit(0)

    def update_status(self, running=True):
        if running:
            self._draw_dot("#a6e3a1")
            self.status_label.configure(text="Running  " + chr(0x2014) + "  port 9090",
                                        foreground="#a6e3a1")
        else:
            self._draw_dot("#f38ba8")
            self.status_label.configure(text="Not running", foreground="#f38ba8")

    def run(self):
        self.root.after(500, self._start_proxy_thread)
        # Check proxy status periodically
        self.root.after(2000, self._check_proxy)
        # Run tray in a separate thread
        threading.Thread(target=self.tray.run, daemon=True).start()
        self.root.mainloop()

    def _start_proxy_thread(self):
        t = threading.Thread(target=run_proxy, daemon=True)
        t.start()

    def _check_proxy(self):
        try:
            r = http_requests.get("http://127.0.0.1:9090/v1/models",
                                 headers={"Authorization": f"Bearer {os.environ.get('DEEPSEEK_API_KEY','')}"},
                                 timeout=2)
            self.update_status(r.status_code == 200)
        except Exception:
            self.update_status(False)
        self.root.after(3000, self._check_proxy)

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    gui = ProxyGUI()
    gui.run()
