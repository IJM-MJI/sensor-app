"""Read the humidity band with the colour model, from photographs alone.

The masks are fixed on the dry (initial) photograph by `auto_regions`, and the
model reads %RH from the droplet's colour change inside them (see
`DEFAULT_MODEL`). The masks are tracked rather than re-selected on every frame,
so pixels whose ink desaturates at high humidity are not lost.

What it does not do. The model is fitted on humidity-only recordings, and the
flame responds to hydrogen as well as humidity, so it reads only when the
caller declares a humidity-only condition (`verified_rh_only`). Co-exposure is
read by the joint heads of the app route, not by this reader.

Everything is session-local: the masks, the illumination reference and the
baseline all come from the one dry photograph the operator already takes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .auto_regions import auto_rectangles
from .color_profile import extract_profile
from .labels import HUMIDITY_BANDS, HUMIDITY_LABELS, humidity_band_of_label
from .reference_regions import ReferenceRegions
from .rh_color_model import RHColorModel

#: Trained on the stepped equilibrium recordings: humidity held at a series of levels
#: with a logged sensor sampled every second, so the label is a measured value rather
#: than a flow setpoint on a ramp.
#:
#: It reads two channels, the droplet's a* and lightness against the dry capture, with
#: a* constrained to rise and lightness to fall, and carries a b* fold guard that
#: refuses readings from above the colour's fold (about RH 95).
DEFAULT_MODEL = Path(__file__).parent / 'models/rh_color_stepped.json'


class ColorHumidityReader:
    """Humidity bands from a dry photograph plus any number of later ones.

    Construction can fail - the chip may not be findable in the dry photograph -
    and raises LookupError when it does, which the caller should treat as "take
    the initial photograph again" rather than as a reading.
    """

    def __init__(self, dry, model: Path | None = None, rectangles: dict | None = None):
        path = Path(model) if model is not None else DEFAULT_MODEL
        if not path.exists():
            raise LookupError(f'no colour model at {path}; run train_rh_color.py')
        self.model = RHColorModel(json.loads(path.read_text(encoding='utf-8')))
        self.model_path = path
        if rectangles is None:
            found = auto_rectangles(dry)
            self.rectangles = found['rectangles']
            self.located = {'aperture': [float(v) for v in found['aperture']],
                            'quarter_turns': int(found['quarter_turns']),
                            'rotation_source': found.get('rotation_source'),
                            'margin': found['margin'],
                            'drop_growth': found['drop_growth'],
                            'rectangles_from': 'located automatically'}
            self.tracker = found['regions']
        else:
            self.rectangles = rectangles
            self.located = {'rectangles_from': 'given'}
            self.tracker = ReferenceRegions(dry, rectangles)
        _, quality = self.tracker.measure(dry)
        if quality.get('reason') != 'ok':
            raise LookupError(f'the dry photograph did not track its own masks '
                              f'({quality.get("reason")})')
        self.baseline = extract_profile(dry, self.tracker, quality)

    def read(self, frame, *, verified_rh_only: bool) -> dict:
        """The humidity band for one photograph, or why it could not be read.

        `verified_rh_only` must be asserted by the caller: humidity and 1-4 %
        hydrogen move the flame the same way, so this reader cannot establish it
        from one frame's colour. The app route asserts it from the browser's state
        classifier and its own gates (dual_sensor/app_v70/route.py), which is a
        classification of the photographs, not a declared experimental condition.
        """
        if not verified_rh_only:
            return {'value': None, 'source': 'colour',
                    'reason': 'hydrogen present; the colour model is fitted on '
                              'humidity-only recordings and the flame is confounded'}
        reading, quality = self.tracker.measure(frame)
        if reading is None:
            return {'value': None, 'source': 'colour',
                    'reason': f'masks could not be tracked ({quality.get("reason")})'}
        try:
            profile = extract_profile(frame, self.tracker, quality)
            out = self.model.read(profile, self.baseline, verified_rh_only=True)
        except ValueError as error:
            return {'value': None, 'source': 'colour', 'reason': str(error)}
        # Three ways this can decline, and they are not the same thing. The reading
        # can fall outside the fitted range, which the number itself shows. Or it can
        # fall inside it and still be wrong, because the droplet's a* folds back above
        # about RH 95 and a frame from up there reads mid-range; only the fold guard
        # sees that, and the caller must not treat the plausible number as a reading.
        if out['status'] == 'above_the_colour_fold':
            reason = out['fold_guard']['reason']
        elif not out['rh_band']:
            reason = 'outside the 20-90 %RH range the model was fitted on'
        else:
            reason = None
        return {'value': humidity_band_of_label(out['rh_band']), 'band': out['rh_band'],
                'percent': float(out['rh_percent_estimate']),
                'source': 'colour', 'status': out['status'],
                'tracking_score': float(quality.get('score', float('nan'))),
                'fold_distance': out.get('fold_guard', {}).get('distance'),
                'reason': reason}

    def provenance(self) -> dict:
        return {'model': str(self.model_path.name),
                'estimator': self.model.parameters.get('estimator'),
                'trained_on': self.model.parameters.get('n'),
                'rectangles': {k: [round(float(v), 4) for v in box]
                               for k, box in self.rectangles.items()},
                **self.located}


#: Each band is also reported as a number (the lowest band as the middle of the dry
#: range), taken from `dual_sensor.labels` so that every reader uses the same values.
BAND_VALUES = dict(zip(HUMIDITY_LABELS, HUMIDITY_BANDS))


def agreement(predicted: list, truth: list) -> dict:
    """Exact and within-one-band agreement over bands that were both read.

    Pairs are skipped when either side is not a current band (a refusal or a
    label outside `HUMIDITY_LABELS`); the count of skipped pairs and the
    unrecognised labels are returned rather than left to be inferred from `n`.
    """
    rows = list(zip(predicted, truth))
    pairs = [(p, t) for p, t in rows
             if p in HUMIDITY_LABELS and t in HUMIDITY_LABELS]
    skipped = len(rows) - len(pairs)
    unknown = sorted({str(v) for p, t in rows for v in (p, t)
                      if v is not None and v not in HUMIDITY_LABELS})
    if not pairs:
        return {'n': 0, 'skipped': skipped, 'not_current_bands': unknown}
    distance = [abs(HUMIDITY_LABELS.index(p) - HUMIDITY_LABELS.index(t)) for p, t in pairs]
    return {'n': len(pairs), 'skipped': skipped, 'not_current_bands': unknown,
            'exact': float(np.mean([d == 0 for d in distance])),
            'within_one': float(np.mean([d <= 1 for d in distance]))}
