"""Sim v16 concentration step for the manuscript app: used only when the app's final state is 'simultaneous'.

The initial photograph is the reference (masks, registration, reference colour), the reaction photograph is read with
the Sim v16 reader. The state is already 'simultaneous', so H2 is chosen among 1-4 %. RH is one of 40-80 %.
Extraction uses this folder's copies of the package modules the Sim features were made with (sim_v16.*), so the
app's own dual_sensor modules are not touched.
"""
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

from sim_v16 import reference_regions as rr
from sim_v16.geometry import auto_rectangles
from sim_v16.mask_clean import clean
from sim_v16.segment import resize as base_resize

rr.resize = lambda f: base_resize(f, 960)
MODEL = json.loads((Path(__file__).parent / 'sim_v16' / 'sim_v16_model.json').read_text(encoding='utf-8'))
RHS, H2S = [40, 50, 60, 70, 80], [0, 1, 2, 3, 4]
CELLS = [tuple(c) for c in MODEL['cells']]
KEYS = [f'{s}_{c}' for s in ('flame', 'drop') for c in 'Lab']


def _prep(cells):
    return [(np.array(c['mean']), np.linalg.inv(np.array(c['cov'])), np.linalg.slogdet(np.array(c['cov']))[1]) for c in cells]


DROP, DROP_RH, FLAME, FLAME_H2 = (_prep(MODEL[k]) for k in ('drop', 'drop_rh', 'flame', 'flame_h2'))
FLAME_H2_LA = _prep([dict(mean=c['mean'][:2], cov=[r[:2] for r in c['cov'][:2]]) for c in MODEL['flame_h2']])
BW = np.array([MODEL['h2_flame_b_weight'].get(str(r), 1.0) for r, _ in CELLS])


def _loglik(cells, x):
    return np.array([-0.5 * (len(x) * np.log(2 * np.pi) + ld + (x - mu) @ ic @ (x - mu)) for mu, ic, ld in cells])


def _marginals(L):
    P = np.exp(L - L.max())
    P = (P / P.sum()).reshape(len(RHS), len(H2S))
    return P.sum(1), P.sum(0)


def read_features(f, ref_drop_chroma, h2_min=0):
    xd = np.array([f['drop_da'], f['drop_dL']])
    xf = np.array([f['flame_dL'], f['flame_da'], f['flame_db']])
    p_rh, _ = _marginals(_loglik(DROP_RH, xd * (MODEL['drop_chroma_mean'] / ref_drop_chroma))
                         + MODEL['rh_flame_weight'] * _loglik(FLAME, xf))
    full, la = _loglik(FLAME_H2, xf), _loglik(FLAME_H2_LA, xf[:2])
    _, p_h2 = _marginals(_loglik(DROP, xd) + la + BW * (full - la))
    allowed = np.array(H2S) >= h2_min
    h2 = H2S[int(np.argmax(np.where(allowed, p_h2, -1)))]
    return dict(RH=RHS[int(p_rh.argmax())], H2=h2,
                p_rh={str(r): round(float(p), 4) for r, p in zip(RHS, p_rh)},
                p_h2={str(h): round(float(p), 4) for h, p in zip(H2S, p_h2)})


class Reference:
    def __init__(self, photos, mask_index=None):
        mid = len(photos) // 2 if mask_index is None else mask_index
        error = None
        for i in sorted(range(len(photos)), key=lambda j: (abs(j - mid), j)):
            try:
                self.tracker = rr.ReferenceRegions(photos[i], auto_rectangles(photos[i])['rectangles'])
                break
            except (LookupError, ValueError) as e:
                error = e
        else:
            raise LookupError(f'ink regions not found ({error})')
        clean(self.tracker)
        reads = [r for r in (self.tracker.measure(p)[0] for p in photos) if r is not None]
        if not reads:
            raise LookupError('reference photograph could not be measured')
        self.base = {k: float(np.mean([r[k] for r in reads])) for k in reads[0]}
        self.ref_drop_chroma = float(np.hypot(round(self.base['drop_a'], 3), round(self.base['drop_b'], 3)))

    def read(self, photo, h2_min=0):
        r, info = self.tracker.measure(photo)
        if r is None:
            return dict(status='rejected', reason=info['reason'])
        f = {f'{k.split("_")[0]}_d{k.split("_")[1]}': round(r[k] - self.base[k], 3) for k in KEYS}
        return dict(status='ok', features=f, score=info.get('score'), **read_features(f, self.ref_drop_chroma, h2_min))


_refs = OrderedDict()


def _reference(initial):
    key = hashlib.sha256(initial.tobytes()).hexdigest()
    if key not in _refs:
        _refs[key] = Reference([initial])
        if len(_refs) > 2:
            _refs.popitem(last=False)
    return _refs[key]


def override(initial, reaction, answer):
    """Replace the concentration of a 'simultaneous' answer with the Sim v16 reading (H2 1-4 %, RH 40-80 %).
    Other states are returned unchanged. The app's own reading is kept under 'previous_concentration'."""
    if answer.get('status') != 'ok' or answer.get('automatic_state') != 'simultaneous':
        return answer
    try:
        r = _reference(initial).read(reaction, h2_min=1)
    except (LookupError, ValueError) as error:
        r = dict(status='rejected', reason=str(error))
    if r['status'] != 'ok':
        return dict(answer, sim_v16=dict(r, used=False))
    keep = ('h2_stage', 'h2_setting_percent', 'rh_band', 'rh_percent')
    return dict(answer, h2_stage=r['H2'], h2_setting_percent=float(r['H2']), rh_band=f'~{r["RH"]}', rh_percent=float(r['RH']),
                concentration_reader='sim_v16 (simultaneous only)', sim_v16=dict(r, used=True),
                previous_concentration={k: answer.get(k) for k in keep})
