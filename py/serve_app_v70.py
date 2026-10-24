"""Local server for the automatic two-photo app.

    python serve_app_v70.py                       # http://127.0.0.1:8800/index-python-photo-geometry.html
    python serve_app_v70.py --evaluation DIR      # also serve DIR/cases.json and DIR/assets for replays

HTTP contract:

  GET  web/ static files (browser UI and classifiers)
  GET  /trial-opencv.js, /eval-assets/opencv.js   the pinned OpenCV.js build
  POST /api/align-photo-pair      dual_sensor.photo_geometry.align_pair
  POST /api/locate-sensor         automatic rectangles + symbol presence check
  POST /api/read-pair-h2-consensus  dual_sensor.app_v70.read_pair
  (with --evaluation) GET /eval-assets/cases.json, /eval-assets/<file>,
                      POST /api/evaluation-results

Local only: binds 127.0.0.1 and rejects cross-origin browser requests.
"""
import argparse
import base64
import hashlib
import json
import math
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from dual_sensor.app_v70 import read_pair
from dual_sensor.auto_regions import auto_rectangles
from dual_sensor.locate import readable
from dual_sensor.photo_geometry import align_pair
from dual_sensor.segment import resize

ROOT = Path(__file__).resolve().parent
# The public package bundles the UI in web/; the working repository uses the
# sibling sensor-app checkout and the OpenCV.js build cached next to it.
if (ROOT / 'web').is_dir():
    APP, OPENCV = ROOT / 'web', ROOT / 'web/opencv.js'
else:
    APP, OPENCV = ROOT.parent / 'sensor-app', ROOT.parent / '.tmp/deployed-sensor/opencv.js'
#: The OpenCV.js build the browser classifiers were evaluated with.
OPENCV_SHA256 = '4d7b85e2e12ea0bd088f491c311d620a45b53d1489b7f065b4492a230bda243a'
MAX_BODY = 40 * 1024 * 1024


def decode_photo(encoded):
    data = base64.b64decode(encoded, validate=True)
    photo = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        raise ValueError('unreadable photograph')
    return photo


def align(payload):
    try:
        image, audit = align_pair(decode_photo(payload['initial']), decode_photo(payload['reaction']))
        answer = dict(status='ok', geometry=audit)
        if audit['applied']:
            ok, data = cv2.imencode('.png', image)
            if not ok:
                raise ValueError('PNG encoding failed')
            answer['reaction'] = base64.b64encode(data).decode('ascii')
        return answer
    except (ValueError, KeyError, TypeError, cv2.error) as error:
        return dict(status='rejected', reason=str(error))


def locate(payload):
    photo = decode_photo(payload['initial'])
    try:
        height, width = resize(photo).shape[:2]
        lab = cv2.cvtColor(resize(photo), cv2.COLOR_BGR2LAB)
        hint = payload.get('circle_hint')
        presence = None
        source = 'automatic-circle'
        rectangles = None
        if hint is not None:
            values = [float(hint[k]) for k in ('cx', 'cy', 'rPct')]
            if not all(math.isfinite(v) for v in values) or not (
                    0 < values[0] < 1 and 0 < values[1] < 1 and 0 < values[2] < 100):
                raise ValueError('invalid circle hint')
            aperture = (round(values[0] * width), round(values[1] * height),
                        round(values[2] * min(height, width) / 100))
            presence = readable(lab, aperture, 0)
            if presence is not None:
                source = 'verified-existing-circle'
        if presence is None:
            found = auto_rectangles(photo)
            rectangles = found['rectangles']
            presence = readable(lab, found['aperture'], int(found['quarter_turns']))
        if presence is None:
            raise LookupError('isolated flame-and-droplet presence check failed')
        cx, cy, radius = presence['aperture']
        return dict(status='ok', quarter_turns=int(presence['quarter_turns']), roi_source=source,
                    rectangles=rectangles, symbol_presence=presence,
                    circle=dict(cx=float(cx / width), cy=float(cy / height),
                                rPct=float(100 * radius / min(height, width))))
    except (LookupError, ValueError) as error:
        return dict(status='rejected', reason=str(error))


class Handler(SimpleHTTPRequestHandler):
    opencv = OPENCV
    evaluation = None  # directory with cases.json (and assets/) when replaying

    def log_message(self, *args):
        pass

    def send_json(self, data):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path, content_type):
        data = Path(path).read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        route = self.path.split('?')[0]
        if route in ('/trial-opencv.js', '/eval-assets/opencv.js'):
            return self.send_file(self.opencv, 'application/javascript')
        if route.startswith('/eval-assets/'):
            if self.evaluation is None:
                return self.send_error(404)
            name = route.removeprefix('/eval-assets/')
            path = self.evaluation / ('cases.json' if name == 'cases.json' else 'assets/' + Path(name).name)
            if not path.is_file():
                return self.send_error(404)
            return self.send_file(path, 'application/json' if path.suffix == '.json' else 'image/png')
        return super().do_GET()

    def do_POST(self):
        route = self.path.split('?')[0]
        endpoints = {'/api/align-photo-pair', '/api/locate-sensor', '/api/read-pair-h2-consensus'}
        if self.evaluation is not None:
            endpoints.add('/api/evaluation-results')
        if route not in endpoints:
            return self.send_error(404)
        origin = self.headers.get('Origin')
        if origin and origin != 'http://' + self.headers.get('Host', ''):
            return self.send_error(403)
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= MAX_BODY:
                raise ValueError('request must be between 1 byte and 40 MiB')
            payload = json.loads(self.rfile.read(size))
            if route == '/api/align-photo-pair':
                answer = align(payload)
            elif route == '/api/locate-sensor':
                answer = locate(payload)
            elif route == '/api/evaluation-results':
                answer = self.save_evaluation(payload)
            else:
                answer = read_pair(decode_photo(payload['initial']), decode_photo(payload['reaction']),
                                   state_hint=payload.get('state_hint'),
                                   h2_expert_probability=payload.get('h2_expert_probability'),
                                   gates=self.gates_for(payload))
            data = json.dumps(answer, allow_nan=False).encode('utf-8')
        except (ValueError, LookupError, KeyError, TypeError, cv2.error) as error:
            data = json.dumps(dict(status='rejected', reason=str(error))).encode('utf-8')
        self.send_json(data)

    def gates_for(self, payload):
        """Recording-excluded gates for a holdout replay; frozen `full` gates otherwise."""
        if payload.get('evaluation_mode') != 'holdout':
            return 'full'
        if self.evaluation is None:
            raise ValueError('holdout evaluation is not enabled on this server')
        cases = json.loads((self.evaluation / 'cases.json').read_text(encoding='utf-8'))['cases']
        return next(c['group'] for c in cases if c['case_id'] == payload.get('evaluation_case_id'))

    def save_evaluation(self, payload):
        mode = payload['evaluation_mode']
        if mode not in ('full', 'holdout'):
            raise ValueError('unknown evaluation mode')
        cases = json.loads((self.evaluation / 'cases.json').read_text(encoding='utf-8'))['cases']
        if [r['case_id'] for r in payload['rows']] != [c['case_id'] for c in cases]:
            raise ValueError('evaluation rows do not match cases.json')
        (self.evaluation / f'browser_{mode}.json').write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        return dict(status='saved')


def make_server(port=8800, *, app=APP, opencv=OPENCV, evaluation=None, host='127.0.0.1'):
    handler = type('Handler', (Handler,), dict(opencv=Path(opencv),
                                               evaluation=Path(evaluation) if evaluation else None))
    return ThreadingHTTPServer((host, port), partial(handler, directory=str(app)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', type=int, default=8800)
    parser.add_argument('--app', type=Path, default=APP, help='sensor-app directory (browser UI)')
    parser.add_argument('--opencv', type=Path, default=OPENCV, help='pinned OpenCV.js build')
    parser.add_argument('--evaluation', type=Path, help='replay directory with cases.json and assets/')
    args = parser.parse_args()
    if not (args.app / 'index-python-photo-geometry.html').is_file():
        parser.error(f'sensor-app UI not found in {args.app}')
    if not args.opencv.is_file():
        parser.error(f'OpenCV.js not found at {args.opencv}')
    digest = hashlib.sha256(args.opencv.read_bytes()).hexdigest()
    server = make_server(args.port, app=args.app, opencv=args.opencv, evaluation=args.evaluation)
    if digest != OPENCV_SHA256:
        # The browser's state classifier runs on these OpenCV.js results; another
        # build is not the one the reported figures were produced with.
        print(f'WARNING: OpenCV.js sha256 {digest[:16]} is not the pinned build {OPENCV_SHA256[:16]}', flush=True)
    print(f'http://127.0.0.1:{args.port}/index-python-photo-geometry.html', flush=True)
    server.serve_forever()
