"""Run the local browser tutor with python tutor_web.py."""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tutor_agent import INDEX, ROOT, solve


class Handler(BaseHTTPRequestHandler):
    def send(self, status, data, mime="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.send(200, (ROOT / "tutor.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/assets/ibm-plex-sans-latin.woff2":
            self.send(200, (ROOT / "assets" / "ibm-plex-sans-latin.woff2").read_bytes(), "font/woff2")
        elif self.path == "/api/index":
            try:
                self.send(200, json.dumps(INDEX.sync()).encode())
            except Exception:
                self.send(500, b'{"error":"Could not index notes. Check file permissions and UTF-8 encoding."}')
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/solve":
            return self.send_error(404)
        port = self.server.server_port
        host = self.headers.get("Host")
        local_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if host not in local_hosts or self.headers.get("Origin") not in (None, f"http://{host}"):
            return self.send(403, b'{"error":"Open the tutor using its local address and submit again."}')
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 64000 or self.headers.get_content_type() != "application/json":
                raise ValueError("Send a problem under 12,000 characters.")
            body = json.loads(self.rfile.read(size))
            question = body.get("problem") if isinstance(body, dict) else None
            if not isinstance(question, str) or not 0 < len(question.strip()) <= 12000:
                raise ValueError("Enter a problem under 12,000 characters.")
            result = solve(question.strip(), body.get("general") is True)
            self.send(200, json.dumps(result).encode())
        except ValueError as exc:
            self.send(400, json.dumps({"error": str(exc)}).encode())
        except Exception:
            self.send(500, b'{"error":"Local processing failed. Check that notes are readable UTF-8 Markdown."}')


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    stats = INDEX.sync()
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Indexed {stats['files']} files. Open http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
