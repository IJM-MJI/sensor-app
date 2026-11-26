"""The local server's photo API, called in the browser through Pyodide.

serve_app_v70.py answers three POST routes for the browser UI. A static page (GitHub
Pages) has no server, so pyodide-bridge.js sends those requests here instead; the
answers come from the same functions, so the reading is the package's own.
"""
import functools
import gc
import json

import cv2

import serve_app_v70 as server
import sim_v16_reader
from dual_sensor.app_v70 import context

# The browser has far less memory than a desktop process and never returns it: keep two
# initial photographs in the cache instead of eight (a cache only; answers are unchanged).
context.initial_photo = functools.partial(context.initial_photo, keep=2)


def handle(route, body):
    """JSON answer for one POST to `route` with JSON `body`, as serve_app_v70.Handler gives it."""
    try:
        return _answer(route, body)
    finally:
        gc.collect()


def _answer(route, body):
    try:
        payload = json.loads(body)
        if route == '/api/align-photo-pair':
            answer = server.align(payload)
        elif route == '/api/locate-sensor':
            answer = server.locate(payload)
        elif route == '/api/read-pair-h2-consensus':
            initial, reaction = server.decode_photo(payload['initial']), server.decode_photo(payload['reaction'])
            hint = payload.get('state_hint')
            # State from the Sim four-state step, then that state's concentration reader
            # (simultaneous: Sim v16). The app's own route is the fallback.
            answer = sim_v16_reader.read_pair(initial, reaction, hint, lambda: sim_v16_reader.override(
                initial, reaction, server.read_pair(initial, reaction, state_hint=hint,
                                                    h2_expert_probability=payload.get('h2_expert_probability'),
                                                    gates='full')))
        else:
            raise ValueError(f'unknown route {route}')
        return json.dumps(answer, allow_nan=False)
    except (ValueError, LookupError, KeyError, TypeError, cv2.error) as error:
        return json.dumps(dict(status='rejected', reason=str(error)))
