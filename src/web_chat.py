"""Browser front end for chat.py. Uses only the Python standard library.

    python web_chat.py                  # then open http://127.0.0.1:7860
    python web_chat.py --open           # also opens the browser
    python web_chat.py --ckpt runs/model_epoch1.pt --port 8000

Takes the same model and sampling options as chat.py. The conversation lives in
the browser, so the server keeps no state and one server can serve several tabs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat import PRIMER, ROOT, ChatBot, GenConfig, add_model_args, from_args  # noqa: E402

HTML_PATH = os.path.join(ROOT, "chat.html")
MAX_BODY = 1_000_000


def make_handler(bot: ChatBot, defaults: GenConfig):
    lock = threading.Lock()  # one generation at a time on the model

    class Handler(BaseHTTPRequestHandler):
        server_version = "BabyLMChat/1.0"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                with open(HTML_PATH, "rb") as f:  # read each time, so edits show on reload
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif path == "/api/info":
                self._json(200, {"model": bot.info, "defaults": asdict(defaults), "primer": PRIMER})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/api/chat":
                return self._json(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self._json(413, {"error": "conversation too large"})
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                turns = [str(t) for t in data.get("turns", [])]
                gen = GenConfig.from_dict({**asdict(defaults), **(data.get("params") or {})})
            except (ValueError, TypeError, AttributeError) as e:
                return self._json(400, {"error": f"bad request: {e}"})
            if not turns:
                return self._json(400, {"error": "no message"})

            # Stream newline-delimited JSON: {"delta": ...} per piece, then {"done": true, ...}.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            stats = {}
            try:
                with lock:
                    for piece in bot.stream(turns, gen, stats):
                        self._line({"delta": piece})
                    self._line({"done": True, **stats})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # the browser pressed Stop
            except Exception as e:  # show model errors in the page instead of hanging
                try:
                    self._line({"error": f"{type(e).__name__}: {e}"})
                except OSError:
                    pass

        def _line(self, obj):
            self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(p)
    g = p.add_argument_group("server")
    g.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other devices on your network")
    g.add_argument("--port", type=int, default=7860)
    g.add_argument("--open", action="store_true", help="open the page in your browser")
    args = p.parse_args()
    if not os.path.exists(HTML_PATH):
        raise SystemExit(f"chat.html is missing. Put it next to web_chat.py ({ROOT}).")

    bot, gen = from_args(args)
    print(bot.describe())
    try:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(bot, gen))
    except OSError as e:
        raise SystemExit(f"Cannot use port {args.port} ({e}). Try another one with --port.")
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}"
    print(f"Open {url} in your browser. Press Ctrl+C to stop.")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
