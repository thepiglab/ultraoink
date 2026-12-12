"""Local preview server that sends the same cross-origin isolation headers as the Space."""
import http.server, sys

class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

H.extensions_map.update({".mjs": "text/javascript", ".wasm": "application/wasm"})
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
http.server.ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("PORT") or (sys.argv[1] if len(sys.argv) > 1 else 8765))), H).serve_forever()
