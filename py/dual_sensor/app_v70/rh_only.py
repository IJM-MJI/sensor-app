"""The RH-only reader the app uses: the training-time resize plus the upper-band policy."""
import math

import cv2

from ..validated_pair import read_pair

DOMAIN = dict(min_rh_percent=20., max_rh_percent=90.,
              basis='Conservative existing RH-only range; rising colour response before the fold.',
              high_rh_report='supported_upper_range_saturates_to_~90',
              b_fold_guard_required=True, independent_validation=False)


def training_input(image):
    """Full field, uint8 INTER_AREA to 960 px, as the frozen RH model was trained."""
    h, w = image.shape[:2]
    s = min(1., 960 / max(h, w))
    return cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def supported_high_band(answer):
    """Rescue upper-range refusals only when the colour guard passed.

    This saturates the display band, not continuous RH calibration. Folded
    colours and registration failures retain their original refusal.
    """
    if answer.get('status') != 'outside_validated_range':
        return answer
    value = answer.get('percent')
    distance = answer.get('fold_distance')
    if value is None or distance is None:
        return answer
    if not (math.isfinite(float(value)) and float(value) >= 90 and
            math.isfinite(float(distance)) and 0 <= float(distance) <= 5):
        return answer
    return dict(answer, status='ok', reader_status='ok', band='~90', rh_band='~90',
                value=90, percent=90., rh_percent=90., h2_stage=0,
                automatic_state='H2O_only', automatic_route='rh_only', reason=None,
                rh_high_band=dict(action='upper_band_saturation',
                                  original_status=answer['status'], original_estimate=float(value),
                                  fold_distance=float(distance), continuous_quantification=False,
                                  display='~90',
                                  meaning='upper RH band including supported estimates >=90; not an exact 90% measurement'))


def read_rh_only(initial, reaction):
    answer = read_pair(training_input(initial), training_input(reaction), condition='rh_only')
    if answer.get('status') == 'ok':
        answer = dict(answer, automatic_state='H2O_only' if answer['band'] != '<45' else 'initial',
                      automatic_route='rh_only', h2_stage=0, rh_band=answer['band'],
                      extraction_version='rh-training-resize-full-field-v52')
    answer = supported_high_band(answer)
    answer = dict(answer, rh_quantification_domain=dict(DOMAIN))
    if answer.get('status') == 'above_the_colour_fold':
        answer['reason'] = 'The droplet colour is outside the response range of the RH model; it cannot be read (high-humidity colour change or different capture conditions).'
        answer['rh_band'] = None
    elif answer.get('status') == 'outside_validated_range':
        answer['reason'] = 'Outside the quantitative RH range (20–90 %); high humidity is not quantified.'
        answer['rh_band'] = None
    return answer
