"""Sim v16 photo reader for the app: reference photographs of the dry chip + one measurement photograph -> RH, H2.

Same steps as the Sim analysis (scripts/extract_features.py + final_models/sim_joint.py):
  reference: masks and registration template from one reference photograph (package ReferenceRegions at working side
             960, auto rectangles, mask_clean); reference colour = mean reading of all reference photographs
             (the analysis used the chip's RH40 video, masks from 25 s, mean of 20-30 s);
             ref_drop_chroma = hypot(a, b) of the droplet ink in the reference colour
  measurement: colour change = reading - reference colour (rounded to 0.001 as in the feature tables) -> v16 reader.
The Gaussians are evaluated with NumPy (no SciPy in the page); the reader model is sim_v16_model.json.
"""
import json
from pathlib import Path

import numpy as np

import dual_sensor.reference_regions as rr
from dual_sensor.geometry import auto_rectangles
from dual_sensor.segment import resize as base_resize
from mask_clean import clean

rr.resize = lambda f: base_resize(f, 960)
MODEL = json.loads((Path(__file__).parent / 'sim_v16_model.json').read_text(encoding='utf-8'))
RHS, H2S = [40, 50, 60, 70, 80], [0, 1, 2, 3, 4]
CELLS = [tuple(c) for c in MODEL['cells']]
KEYS = [f'{s}_{c}' for s in ('flame', 'drop') for c in 'Lab']


def _prep(cells):
    out = []
    for c in cells:
        mu, cov = np.array(c['mean']), np.array(c['cov'])
        out.append((mu, np.linalg.inv(cov), np.linalg.slogdet(cov)[1]))
    return out


DROP, DROP_RH, FLAME, FLAME_H2 = (_prep(MODEL[k]) for k in ('drop', 'drop_rh', 'flame', 'flame_h2'))
FLAME_H2_LA = _prep([dict(mean=c['mean'][:2], cov=[r[:2] for r in c['cov'][:2]]) for c in MODEL['flame_h2']])
BW = np.array([MODEL['h2_flame_b_weight'].get(str(r), 1.0) for r, _ in CELLS])


def _loglik(cells, x):
    return np.array([-0.5 * (len(x) * np.log(2 * np.pi) + ld + (x - mu) @ ic @ (x - mu)) for mu, ic, ld in cells])


def _marginals(L):
    P = np.exp(L - L.max())
    P = (P / P.sum()).reshape(len(RHS), len(H2S))
    return P.sum(1), P.sum(0)


def read_features(f, ref_drop_chroma):
    """f: dict drop_da, drop_dL, flame_dL, flame_da, flame_db -> RH, H2 and the two marginals."""
    xd = np.array([f['drop_da'], f['drop_dL']])
    xf = np.array([f['flame_dL'], f['flame_da'], f['flame_db']])
    k = MODEL['drop_chroma_mean'] / ref_drop_chroma
    p_rh, _ = _marginals(_loglik(DROP_RH, xd * k) + MODEL['rh_flame_weight'] * _loglik(FLAME, xf))
    full, la = _loglik(FLAME_H2, xf), _loglik(FLAME_H2_LA, xf[:2])
    _, p_h2 = _marginals(_loglik(DROP, xd) + la + BW * (full - la))
    return dict(RH=RHS[int(p_rh.argmax())], H2=H2S[int(p_h2.argmax())],
                p_rh={str(r): round(float(p), 4) for r, p in zip(RHS, p_rh)},
                p_h2={str(h): round(float(p), 4) for h, p in zip(H2S, p_h2)})


class Reference:
    def __init__(self, photos, mask_index=None):
        """Masks from photos[mask_index] (default: the middle photo, as the analysis took 25 s of 20-30 s); if the ink
        cannot be found there, the next photos closest to it are tried."""
        mid = len(photos) // 2 if mask_index is None else mask_index
        error = None
        for i in sorted(range(len(photos)), key=lambda j: (abs(j - mid), j)):
            try:
                self.rectangles = auto_rectangles(photos[i])['rectangles']
                self.tracker = rr.ReferenceRegions(photos[i], self.rectangles)
                self.mask_index = i
                break
            except (LookupError, ValueError) as e:
                error = e
        else:
            raise LookupError(f'ink regions not found in any reference photograph ({error})')
        clean(self.tracker)
        reads = []
        self.rejected = []
        for i, p in enumerate(photos):
            r, info = self.tracker.measure(p)
            if r is None:
                self.rejected.append(dict(index=i, reason=info['reason']))
            else:
                reads.append(r)
        if not reads:
            raise LookupError('no reference photograph could be measured')
        self.n = len(reads)
        self.base = {k: float(np.mean([r[k] for r in reads])) for k in reads[0]}
        self.ref_drop_chroma = float(np.hypot(round(self.base['drop_a'], 3), round(self.base['drop_b'], 3)))

    def read(self, photo):
        r, info = self.tracker.measure(photo)
        out = dict(reason=info['reason'], score=info.get('score'), scale=info.get('area_scale'))
        if r is None:
            return dict(status='rejected', **out)
        f = {f'{k.split("_")[0]}_d{k.split("_")[1]}': round(r[k] - self.base[k], 3) for k in KEYS}
        return dict(status='ok', features=f, **read_features(f, self.ref_drop_chroma), **out)
