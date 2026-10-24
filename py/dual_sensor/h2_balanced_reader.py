"""Two-photo H2 optical-stage reader using the existing uint8 balanced method."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from .reference_regions import ReferenceRegions
from .h2_local_response import aligned_views

SCHEMA = 'h2-balanced-two-photo-v1'
SOURCE_FILES = ['dual_sensor/h2_balanced_reader.py', 'dual_sensor/h2_local_response.py',
                'dual_sensor/reference_regions.py', 'dual_sensor/segment.py']

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_model(path, *, verify_source=True):
    model = json.loads(Path(path).read_text(encoding='utf-8'))
    if model.get('schema') != SCHEMA:
        raise ValueError('unsupported H2 balanced model')
    if verify_source:
        root = Path(__file__).resolve().parent.parent
        for name, expected in model['source_sha256'].items():
            if file_hash(root / name) != expected:
                raise ValueError(f'frozen source changed: {name}; create a new model version')
    return model

def fit_prototypes(rows):
    keys = sorted({(r['group'], r['stage']) for r in rows})
    values = [float(np.median([r['delta'] for r in rows
                              if (r['group'], r['stage']) == key])) for key in keys]
    if {k[1] for k in keys} != set(range(5)):
        raise ValueError('training must contain all five stages')
    scale = float(np.std(values))
    return dict(keys=keys, prototypes=values, scale=scale if scale >= 1e-8 else 1.)

def classify_delta(model, delta):
    if not np.isfinite(delta):
        raise ValueError('nonfinite color change')
    distance = ((np.asarray(model['prototypes']) - delta) / model['scale']) ** 2
    labels = np.array([k[1] for k in model['keys']])
    costs = [float(np.sort(distance[labels == s])[:2].mean()) for s in range(5)]
    return dict(stage=int(np.argmin(costs)), stage_costs=costs)

class BalancedH2Reader:
    """Fix ink support once on the provided initial photograph."""
    def __init__(self, initial, rectangles):
        if initial is None or initial.dtype != np.uint8:
            raise ValueError('initial must be a readable uint8 BGR photograph')
        self.tracker = ReferenceRegions(initial, rectangles)
        self.initial, self.initial_quality = self.measure(initial)

    def measure(self, image):
        if image is None or image.dtype != np.uint8:
            raise ValueError('reaction must be a readable uint8 BGR photograph')
        _, quality = self.tracker.measure(image)
        if quality['reason'] != 'ok':
            raise ValueError('photo registration rejected: ' + quality['reason'])
        balanced = aligned_views(image, self.tracker, quality)['balanced']
        _, green, red = balanced.astype(float).transpose(2, 0, 1)
        indicator = (green-red) / (green+red+1e-6)
        return float(indicator[self.tracker.masks['flame'].astype(bool)].mean()), quality

    def read(self, reaction, model):
        try:
            observed, quality = self.measure(reaction)
        except ValueError as error:
            return dict(status='rejected', reason=str(error), h2_stage=None)
        delta = observed-self.initial
        answer = classify_delta(model, delta)
        return dict(status='ok', h2_stage=answer['stage'],
                    flow_setpoint_percent_candidate=answer['stage'],
                    chamber_h2_percent=None, green_delta=delta,
                    initial_green=self.initial, reaction_green=observed,
                    stage_costs=answer['stage_costs'], registration=quality,
                    model_version=model.get('version'),
                    independent_validation=model.get('independent_validation', False),
                    semantics='Optical stage; candidate flow-derived setting. Not measured chamber concentration. Costs are not probabilities.')
