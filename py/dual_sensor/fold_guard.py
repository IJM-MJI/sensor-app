"""Refuse a humidity reading that came from the far side of the colour's fold.

The droplet's a* rises with humidity to about RH 95 and then comes back down, so a
frame at RH 97 reads as about RH 65. That is the worst shape of failure available
here: the number is inside the validated range and nothing about it looks wrong.
Declaring a ceiling in the documentation does not help, because the reading does not
say which side of the ceiling it came from.

b* does not fold with a*. Over the same stretch it keeps falling - at RH 60 the
droplet sits about +3.6 from the dry capture and at RH 97 about -11.3 - so a folded
frame is far off the curve that b* traces against the reading. The guard is that
distance, in units of the scatter the training recordings show at the same reading.

Measured on the stepped recordings: the training frames reach 4.0 scatters at worst
and a held-out day's in-range frames 3.8, while every frame past the fold is beyond 5.
A threshold of 5 therefore caught all 85 folded frames and refused none of the 3,742
sound ones. That margin rests on one held-out day, so it is a direction confirmed
rather than a rate measured; widen the threshold rather than narrow it if a new
recording is refused.

What it actually detects is a droplet colour that cannot belong to the reading given,
which is broader than the fold. It also fires on frames from the earlier fast-ramp
recordings - one of the three reader fixtures sits 6.2 scatters off - and that is
right for the same reason: the dataset policy records that the ramp and stepped
recordings give Δa* two to three times apart at the same measured humidity, so a ramp
frame is input this model was not fitted on. A refusal is the correct answer in both
cases, but the guard cannot say which of the two it caught, and the message it writes
names the fold because that is the case it was built and validated against.

The reference curve has to be built from predictions the model did not fit, or its
scatter is the training residual rather than what a new frame will show.
"""
from __future__ import annotations

import statistics as st

#: Scatters off the curve at which a reading is refused. See the module docstring.
THRESHOLD = 5.0
#: Half-width, in %RH of reading, of the neighbourhood a frame is compared against.
WINDOW = 5.0
#: Fewest neighbours needed before the curve is allowed to refuse anything.
NEIGHBOURS = 20
#: The channel that survives the fold.
CHANNEL = 'delta_drop_b_mean'


def build(readings: list[tuple[float, float]], *, step: float = 2.5) -> dict:
    """The expected `CHANNEL` value against the reading, from out-of-fold readings.

    `readings` is (predicted %RH, channel value). The curve is stored as a list of
    points on a grid rather than as a model, so that the whole guard travels inside
    the model's JSON and the reader needs nothing but arithmetic to apply it.
    """
    if not readings:
        raise ValueError('no readings to build the fold guard from')
    low = min(v for v, _ in readings)
    high = max(v for v, _ in readings)
    points = []
    position = low
    while position <= high + step:
        near = [c for v, c in readings if abs(v - position) <= WINDOW]
        if len(near) >= NEIGHBOURS:
            points.append({'rh': round(position, 3),
                           'mean': round(st.mean(near), 6),
                           'scatter': round(max(st.pstdev(near), 1e-6), 6),
                           'n': len(near)})
        position += step
    if not points:
        raise ValueError('the readings are too sparse to build a fold guard')
    return {'channel': CHANNEL, 'threshold': THRESHOLD, 'window': WINDOW,
            'range': [round(low, 3), round(high, 3)], 'points': points,
            'what': 'scatters of delta_drop_b_mean away from the curve this channel '
                    'traces against the reading; a folded reading is far off it'}


def distance(guard: dict, reading: float, value: float) -> float | None:
    """How many scatters `value` sits from the curve at `reading`, or None.

    None means the curve has nothing to say there - the reading fell outside the
    range it was built over - and the caller should not refuse on no evidence.
    """
    points = guard.get('points') or []
    if not points:
        return None
    nearest = min(points, key=lambda p: abs(p['rh'] - reading))
    if abs(nearest['rh'] - reading) > WINDOW:
        return None
    return abs(value - nearest['mean']) / nearest['scatter']


def check(guard: dict | None, reading: float, features: dict) -> dict:
    """Whether to trust a reading. `{'ok': bool, 'distance': float|None, ...}`."""
    if not guard:
        return {'ok': True, 'distance': None, 'reason': None,
                'why': 'no fold guard in this model'}
    channel = guard.get('channel', CHANNEL)
    if channel not in features:
        return {'ok': True, 'distance': None, 'reason': None,
                'why': f'{channel} not measured'}
    off = distance(guard, reading, features[channel])
    threshold = guard.get('threshold', THRESHOLD)
    if off is None:
        return {'ok': True, 'distance': None, 'reason': None,
                'why': 'the reading is outside the range the guard covers'}
    if off <= threshold:
        return {'ok': True, 'distance': round(off, 2), 'reason': None, 'why': None}
    # Says what was measured, not why. Two different things put a frame out here and
    # the distance cannot tell them apart: a humidity above the fold, where the
    # reading would be about 30 %RH low, or a frame from a recording this model was
    # not fitted on. Naming only the first would be a guess presented as a diagnosis.
    return {'ok': False, 'distance': round(off, 2),
            'reason': f'the droplet colour is {off:.1f} scatters away from anything '
                      f'this model saw at a reading of {reading:.0f} %RH, so the '
                      f'reading is not supported. A humidity above the fold near '
                      f'RH 95 reads this way, and so does a frame from a recording '
                      f'the model was not fitted on',
            'why': None}
