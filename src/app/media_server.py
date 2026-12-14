import os, threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

class CORSRangeHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()
    def copyfile(self, src, dst):
        try: super().copyfile(src, dst)
        except (ConnectionResetError, BrokenPipeError): pass
    def log_message(self, format, *args): pass

_server_started = False

def ensure_media_server(port: int = 8502):
    global _server_started
    if _server_started:
        return
    os.makedirs("static", exist_ok=True)
    handler = partial(CORSRangeHandler, directory="static")
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", port), handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        _server_started = True
    except OSError:
        _server_started = True
