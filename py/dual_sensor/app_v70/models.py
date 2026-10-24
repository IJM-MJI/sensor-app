"""The route's fitted forests: frozen JSON for normal use, joblib only for holdout replays."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from ..forest_json import JsonForest

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / 'dual_sensor/models/app_v70'
#: Recording-excluded gates used only by the evaluation harness (`gates=<recording>`);
#: these files ship with the reproduction package, not with this one.
HOLDOUT = dict(droplet_wet_gate=ROOT / 'results/initial-rh-gate-v44/{name}.joblib',
               flame_h2_gate=ROOT / 'results/h2-presence-consensus-v45/whole_flame_{name}.joblib')


@lru_cache(maxsize=None)
def _frozen(name):
    record = json.loads((FROZEN / 'freeze.json').read_text(encoding='utf-8'))['models'][name]
    raw = (FROZEN / record['file']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record['sha256']:
        raise ValueError(f'frozen model checksum mismatch: {name}')
    data = json.loads(raw)
    return {k: JsonForest(v) if isinstance(v, dict) and 'trees' in v else v for k, v in data.items()}


def joint_heads():
    """H2 regressor `h2` and RH band classifier `rh`, with their feature keys."""
    return _frozen('joint_heads')


@lru_cache(maxsize=32)
def gate(kind, name='full'):
    """`kind` is droplet_wet_gate or flame_h2_gate; returns {'model', 'keys'}."""
    if name == 'full':
        return _frozen(kind)
    import joblib  # holdout replays only; needs scikit-learn, pinned in the reproduction package
    return joblib.load(str(HOLDOUT[kind]).format(name=name))
