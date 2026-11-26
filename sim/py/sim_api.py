"""Browser entry point (called from sim-page.js through Pyodide). Photos arrive as base64 image files and are decoded
with OpenCV, as on the desktop."""
import base64
import gc
import json

import cv2
import numpy as np

import sim_app

STATE = {}


def _decode(b64):
    img = cv2.imdecode(np.frombuffer(base64.b64decode(b64.split(',')[-1]), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('not an image')
    return img


def handle(action, body):
    try:
        p = json.loads(body)
        if action == 'reference':
            STATE.pop('ref', None)
            photos = [_decode(x) for x in p['photos']]
            ref = sim_app.Reference(photos, p.get('mask_index'))
            STATE['ref'] = ref
            out = dict(status='ok', n=ref.n, total=len(photos), rejected=ref.rejected, mask_photo=ref.mask_index,
                       ref_drop_chroma=round(ref.ref_drop_chroma, 3))
        elif action == 'read':
            if 'ref' not in STATE:
                raise LookupError('기준 사진을 먼저 넣으세요')
            out = STATE['ref'].read(_decode(p['photo']))
        else:
            raise ValueError(f'unknown action {action}')
        return json.dumps(out, allow_nan=False, default=float)
    except (ValueError, LookupError, KeyError, TypeError, cv2.error) as e:
        return json.dumps(dict(status='rejected', reason=str(e)))
    finally:
        gc.collect()


def version():
    import pyodide
    return f'Pyodide {pyodide.__version__}, OpenCV {cv2.__version__}, NumPy {np.__version__}, model {sim_app.MODEL["version"]}'
