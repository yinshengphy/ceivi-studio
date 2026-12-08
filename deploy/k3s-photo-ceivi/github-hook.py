#!/usr/bin/env python3
"""Wake the Ceivi build service for signed GitHub pushes to main."""

import hashlib
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


SECRET = (Path(os.environ["CREDENTIALS_DIRECTORY"]) / "github-secret").read_bytes().strip()
TRIGGER = Path("/var/lib/ceivi-release-inbox/trigger")
HOOK = "/_release/github"


class Webhook(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(5)

    def do_POST(self):
        if self.path != HOOK:
            self.send_error(404)
            return
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or len(length) > 8 or int(length) > 2_000_000:
            self.send_error(413)
            return
        body = self.rfile.read(int(length))
        expected = "sha256=" + hmac.new(SECRET, body, hashlib.sha256).hexdigest()
        supplied = self.headers.get("X-Hub-Signature-256", "").encode()
        if not hmac.compare_digest(expected.encode(), supplied):
            self.send_error(401)
            return
        try:
            payload = json.loads(body)
            if payload["repository"]["id"] != 1487189722:
                self.send_error(403)
                return
        except (KeyError, TypeError, ValueError):
            self.send_error(400)
            return
        event = self.headers.get("X-GitHub-Event")
        if event == "push" and payload.get("ref") == "refs/heads/main" and not payload.get("deleted"):
            TRIGGER.touch()
        self.send_response(202)
        self.end_headers()


with HTTPServer(("10.42.0.1", 18462), Webhook) as server:
    server.serve_forever()
