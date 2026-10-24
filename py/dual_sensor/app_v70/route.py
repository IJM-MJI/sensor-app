"""The automatic app route as one explicit function.

The layers run in this order, each one free to revise the previous answer:

  L0  joint heads            H2 stage and RH band from both symbols
  L1  droplet wet gate       droplet evidence for a humidity response
  L2  flame H2 presence gate flame evidence against a low H2 stage
  L3  RH hand-off            co-exposure hint that L0-L2 read as initial
  L4  compact droplet mask   re-read with a tighter droplet mask

All thresholds are in POLICY. L0 lets errors propagate (the server reports
them as rejected); L1-L4 catch them and record them in their audit field.
"""
import math

import cv2
import numpy as np

from ..h2_background_guard import BackgroundGuardReader
from ..h2_balanced_reader import load_model
from ..validated_pair import H2_MODEL
from . import models
from .context import PairContext
from .features import RH_BANDS

POLICY = dict(
    l1_max_expert=.45, l1_wet=.50, l1_dry=.30,
    l2_stages=(1, 2), l2_max_h2=.20, l2_max_expert=.20,
    l3_max_expert=.5, l3_max_h2=.2, l3_min_wet=.45,
    l4_min_wet=.8,
)
RH_REPRESENTATIVE = [25, 50, 60, 70, 80, 90]


def _proba(gate, features):
    return float(gate['model'].predict_proba([[features[k] for k in gate['keys']]])[0, 1])


def layer0_joint(ctx, hint):
    if hint in ('no_sensor', 'undecided'):
        return dict(status='rejected', reason='sensor presence or uncertainty gate', automatic_state=hint)
    if hint == 'H2O_only':
        return ctx.rh_only.get()
    m = models.joint_heads()
    hf, rf, q = ctx.features.get()
    h = float(np.clip(m['h2'].predict([[hf[k] for k in m['h2_keys']]])[0], 0, 4))
    stage = int(np.floor(h + .5))
    band = int(m['rh'].predict([[rf[k] for k in m['rh_keys']]])[0])
    if band == 0:
        result = BackgroundGuardReader(ctx.initial, policy='ink_halo_guard').read(ctx.reaction, load_model(H2_MODEL))
        if result['status'] != 'ok':
            return result
        return dict(result, automatic_state='H2_only' if result['h2_stage'] > 0 else 'initial',
                    automatic_route='h2_only', rh_band='<45', trial_joint_h2_stage=stage)
    return dict(status='ok', automatic_state='simultaneous' if stage else 'H2O_only', automatic_route='simultaneous',
                h2_stage=stage, h2_setting_percent=h, rh_band=RH_BANDS[band], rh_percent=float(RH_REPRESENTATIVE[band]),
                tracking_score=q['score'], model_name='original_only_drop_distribution_trial', model_status='development',
                evaluation_model='full', independent_validation=False)


def layer1_droplet_gate(ctx, base, hint, expert, gates):
    old = base.get('automatic_state', hint)
    if hint == 'no_sensor' or old not in ('initial', 'undecided', 'H2O_only'):
        return base
    if expert is None:
        return base
    expert = float(expert)
    if not math.isfinite(expert) or not 0 <= expert < POLICY['l1_max_expert']:
        return base
    try:
        _, rf, _ = ctx.features.get()
        p = _proba(models.gate('droplet_wet_gate', gates), rf)
        probe = ctx.rh_only.get()
        action = None
        if p >= POLICY['l1_wet'] and probe.get('status') == 'ok' and probe.get('automatic_state') == 'H2O_only':
            action = 'droplet_wet_recovery'
        elif (hint == 'undecided' and p <= POLICY['l1_dry'] and probe.get('status') == 'ok'
              and probe.get('automatic_state') == 'initial'):
            action = 'droplet_dry_recovery'
        evidence = dict(wet_probability=p, h2_expert_probability=expert, gate_model=gates, previous_state=old,
                        probe_state=probe.get('automatic_state'), action=action or 'unchanged')
        return dict(probe if action else base, initial_rh_gate=evidence)
    except (LookupError, ValueError, KeyError) as error:
        return dict(base, initial_rh_gate=dict(action='unchanged', reason=str(error)))


def layer2_flame_gate(ctx, base, hint, h2_expert_probability, gates):
    old = base.get('automatic_state', hint)
    if (hint == 'no_sensor' or base.get('status') != 'ok' or old not in ('H2_only', 'simultaneous')
            or base.get('h2_stage') not in POLICY['l2_stages']):
        return base
    try:
        hf, _, _ = ctx.features.get()
        p = _proba(models.gate('flame_h2_gate', gates), hf)
        evidence = dict(h2_probability=p, gate_model=gates, previous_state=old,
                        previous_h2_stage=base['h2_stage'], action='unchanged')
        if p > POLICY['l2_max_h2']:
            return dict(base, h2_presence_consensus=evidence)
        probe = ctx.rh_only.get()
        expert = None if h2_expert_probability is None else float(h2_expert_probability)
        action = None
        if probe.get('status') == 'ok' and probe.get('automatic_state') == 'H2O_only':
            action = 'wet_negative_H2_consensus'
        elif (probe.get('status') == 'ok' and probe.get('automatic_state') == 'initial' and expert is not None
              and math.isfinite(expert) and 0 <= expert < POLICY['l2_max_expert']):
            action = 'dry_double_negative_H2_consensus'
        evidence.update(action=action or 'unchanged', rh_probe_state=probe.get('automatic_state'),
                        legacy_h2_probability=expert)
        return dict(probe if action else base, h2_presence_consensus=evidence)
    except (LookupError, ValueError, KeyError) as error:
        return dict(base, h2_presence_consensus=dict(action='unchanged', reason=str(error)))


def layer3_rh_handoff(ctx, base, hint, h2_expert_probability, gates):
    state = base.get('automatic_state', hint)
    stage = base.get('h2_stage')
    # Resolve only the concrete disagreement: the browser sees co-exposure, but
    # the gas reader finds neither H2 nor an elevated RH band.
    if hint != 'simultaneous' or base.get('status') != 'ok' or state != 'initial' or stage != 0:
        return base
    try:
        expert = float(h2_expert_probability)
        if not math.isfinite(expert) or not 0 <= expert < POLICY['l3_max_expert']:
            return base
        hf, rf, _ = ctx.features.get()
        ph = _proba(models.gate('flame_h2_gate', gates), hf)
        pr = _proba(models.gate('droplet_wet_gate', gates), rf)
        probe = ctx.rh_only.get()
        action = 'unchanged'
        if ph <= POLICY['l3_max_h2'] and probe.get('status') == 'ok':
            wet = probe.get('automatic_state') == 'H2O_only'
            if wet and pr >= POLICY['l3_min_wet']:
                action = 'negative_flame_wet_droplet_handoff'
        info = dict(action=action, h2_probability=ph, wet_probability=pr, legacy_h2_probability=expert,
                    previous_state=state, previous_h2_stage=stage, probe_state=probe.get('automatic_state'),
                    gate_model=gates)
        return dict(probe if action != 'unchanged' else base, rh_handoff_consensus=info)
    except (LookupError, ValueError, KeyError, TypeError) as error:
        return dict(base, rh_handoff_consensus=dict(action='unchanged', reason=str(error)))


def layer4_compact_drop(ctx, base, hint):
    if hint == 'no_sensor' or base.get('status') != 'ok' or base.get('automatic_state') in ('no_sensor', 'undecided'):
        return base
    try:
        compact = ctx.photo.compact.get()
        if not compact.mask_info['applied']:
            return dict(base, compact_drop_recovery=compact.mask_info)
        head = ctx.compact_predict(models.joint_heads())
        action = 'unchanged'
        if head['rh_band'] != '<45' and head['wet_probability'] >= POLICY['l4_min_wet']:
            action = 'compact_droplet_wet_joint_route'
            base = dict(status='ok', automatic_state='simultaneous' if head['h2_stage'] > 0 else 'H2O_only',
                        automatic_route='simultaneous', h2_stage=head['h2_stage'],
                        h2_setting_percent=head['h2_setting_percent'], rh_band=head['rh_band'],
                        rh_percent=float(head['rh_band'][1:]), tracking_score=head['tracking_score'],
                        independent_validation=False, model_status='development',
                        model_name='original_only_drop_distribution_trial', previous_result=base)
        return dict(base, compact_drop_recovery=dict(action=action, **head))
    except (ValueError, LookupError, cv2.error) as error:
        return dict(base, compact_drop_recovery=dict(action='unchanged', reason=str(error)))


def read_pair(initial, reaction, *, state_hint=None, h2_expert_probability=None, gates='full'):
    """Read one initial/reaction pair given the browser's state and H2 probability.

    `gates` selects the L1-L3 gate models: 'full' (frozen JSON) for normal use,
    or a recording name for the evaluation harness's recording-excluded replays.
    """
    ctx = PairContext(initial, reaction)
    answer = layer0_joint(ctx, state_hint)
    answer = layer1_droplet_gate(ctx, answer, state_hint, h2_expert_probability, gates)
    answer = layer2_flame_gate(ctx, answer, state_hint, h2_expert_probability, gates)
    answer = layer3_rh_handoff(ctx, answer, state_hint, h2_expert_probability, gates)
    return layer4_compact_drop(ctx, answer, state_hint)
