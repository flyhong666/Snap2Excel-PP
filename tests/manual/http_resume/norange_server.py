import os
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

BLOB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blob.bin")
DATA = open(BLOB, "rb").read()
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requests.log")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        rng = self.headers.get("Range")
        with open(LOG, "a") as f:
            f.write("%s %s\n" % (self.path, rng))

        start = 0
        m = re.match(r"bytes=(\d+)-", rng or "")
        if False and m:
            start = int(m.group(1))
            if start >= len(DATA):
                self.send_response(416)
                self.send_header("Content-Range", "bytes */%d" % len(DATA))
                self.end_headers()
                return
            body = DATA[start:]
            self.send_response(206)
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, len(DATA) - 1, len(DATA)))
        else:
            body = DATA
            self.send_response(200)

        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        # Dribble it out so a client can be interrupted mid-transfer.
        chunk = 64 * 1024
        for i in range(0, len(body), chunk):
            self.wfile.write(body[i:i + chunk])
            self.wfile.flush()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
