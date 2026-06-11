"""Minimal stdlib web app: upload a MIDI file and/or type a prompt, get back
the analysis, the generated skeleton chart, and a downloadable .mid seed.
"""

from __future__ import annotations

import io
import json
import re
import tempfile
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .analysis import analyze_file
from .weighting import build_spec
from .generation import generate_skeleton

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Skeleton Engine</title>
<style>
 body { font-family: system-ui, sans-serif; max-width: 880px; margin: 2rem auto; padding: 0 1rem;
        background: #11131a; color: #e8e8ef; }
 h1 { font-weight: 600; } small { color: #8a8fa3; }
 form { background: #1a1d27; padding: 1.2rem; border-radius: 12px; }
 label { display: block; margin: .6rem 0 .2rem; color: #aab0c4; font-size: .85rem; }
 input[type=text], input[type=number], select { width: 100%%; padding: .5rem; border-radius: 8px;
        border: 1px solid #333a4d; background: #11131a; color: #e8e8ef; }
 button { margin-top: 1rem; padding: .6rem 1.6rem; border-radius: 8px; border: 0;
          background: #5468ff; color: white; font-size: 1rem; cursor: pointer; }
 pre { background: #1a1d27; padding: 1rem; border-radius: 12px; overflow-x: auto; }
 .row { display: flex; gap: 1rem; } .row > div { flex: 1; }
</style></head><body>
<h1>Skeleton Engine <small>%(n_params)s parameters</small></h1>
<p>Describe the song you want (genre, mood, key, tempo, how adventurous), optionally
upload a source MIDI to analyze and draw from, and download the skeleton as MIDI + JSON.</p>
<form method="post" action="/generate" enctype="multipart/form-data">
 <label>Prompt</label>
 <input type="text" name="prompt" placeholder="a nostalgic lofi beat in F minor, laid back, slightly experimental">
 <div class="row">
  <div><label>Source MIDI (optional)</label><input type="file" name="source" accept=".mid,.midi"></div>
  <div><label>Bars</label><input type="number" name="bars" value="16" min="8" max="64"></div>
  <div><label>Seed</label><input type="number" name="seed" placeholder="random"></div>
  <div><label>Band</label><select name="band"><option value="">auto</option>
   <option value="high">high (idiomatic)</option><option value="mid">mid</option>
   <option value="low">low (adventurous)</option></select></div>
 </div>
 <button>Generate skeleton</button>
</form>
%(result)s
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    skeleton_mid: bytes = b""

    def log_message(self, *a):  # quiet
        pass

    def _send(self, body: bytes, ctype: str = "text/html; charset=utf-8", code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/skeleton.mid" and Handler.skeleton_mid:
            self._send(Handler.skeleton_mid, "audio/midi")
            return
        from .parameters import build_registry
        page = PAGE % {"n_params": f"{len(build_registry()):,}", "result": ""}
        self._send(page.encode())

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        ctype = self.headers.get("Content-Type", "")
        fields, file_bytes = _parse_multipart(body, ctype)

        source = None
        analysis_block = ""
        if file_bytes:
            with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp:
                tmp.write(file_bytes)
                path = tmp.name
            try:
                source = analyze_file(path)
                analysis_block = ("<h2>Source analysis</h2><pre>"
                                  + json.dumps(source.to_dict(), indent=2) + "</pre>")
            except Exception as exc:  # noqa: BLE001 - surface analyzer errors to the user
                analysis_block = f"<p>Could not analyze source: {exc}</p>"

        seed = int(fields["seed"]) if fields.get("seed", "").strip() else None
        spec = build_spec(prompt=fields.get("prompt", ""), source=source,
                          band=fields.get("band") or None,
                          bars=int(fields.get("bars", "16") or 16), seed=seed)
        skeleton = generate_skeleton(spec)
        buf = io.BytesIO()
        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp:
            skeleton.write_midi(tmp.name)
            buf.write(open(tmp.name, "rb").read())
        Handler.skeleton_mid = buf.getvalue()

        result = (analysis_block
                  + "<h2>Skeleton</h2>"
                  + '<p><a href="/skeleton.mid" download>Download skeleton.mid</a></p>'
                  + "<pre>" + json.dumps(skeleton.to_dict(), indent=2)[:20000] + "</pre>")
        from .parameters import build_registry
        page = PAGE % {"n_params": f"{len(build_registry()):,}", "result": result}
        self._send(page.encode())


def _parse_multipart(body: bytes, ctype: str) -> tuple[dict[str, str], bytes | None]:
    """Tiny multipart/form-data parser (stdlib cgi is deprecated)."""
    fields: dict[str, str] = {}
    file_bytes: bytes | None = None
    m = re.search(r"boundary=([^;]+)", ctype)
    if not m:
        fields = dict(urllib.parse.parse_qsl(body.decode(errors="replace")))
        return fields, None
    boundary = ("--" + m.group(1).strip('"')).encode()
    for part in body.split(boundary):
        if b"\r\n\r\n" not in part:
            continue
        head, _, payload = part.partition(b"\r\n\r\n")
        payload = payload.rstrip(b"\r\n-")
        name_m = re.search(rb'name="([^"]+)"', head)
        if not name_m:
            continue
        if b"filename=" in head:
            if payload:
                file_bytes = payload
        else:
            fields[name_m.group(1).decode()] = payload.decode(errors="replace")
    return fields, file_bytes


def serve(port: int = 8765) -> None:
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"Skeleton Engine listening on http://localhost:{port}")
    server.serve_forever()
