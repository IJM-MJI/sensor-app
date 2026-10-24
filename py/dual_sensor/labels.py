"""Ground truth for the recordings, and how a session's calibration is chosen.

Conditions are read from the experiment timelines, never from the model.

  hydrogen    0-4 %, interpolated between the ramp endpoints of the timeline
  humidity    20-90 % RH, likewise. 20-30 % is the dry state of the droplet and
              is not treated as a humidity response
  co-exposure the H2 stage times come from the optical stage review sheets; the
              nominal RH setpoint of the clip is the humidity ground truth
"""
from __future__ import annotations

import math

import pandas as pd

#: Reporting intervals: <45, [45,57.5), [57.5,67.5), [67.5,77.5),
#: [77.5,87.5), and >=87.5 %RH. The approximate labels denote intervals,
#: not exact measurements or uniform ceiling bins. Band changes do not
#: change the continuous colour-model estimate.
#:
#: Below 45 %RH is the droplet's dry range, reported as one band and not
#: quantified. There was a `~40` band until 2026-10-06 and it could not be read:
#: recall 0.10, and admitting six times more frames for it moved that to 0.08
#: while costing every other band. The reason is the ink, not the data. a* moves
#: 0.018 per %RH below 45 against 0.50 at RH 80, a factor of 28, so the whole
#: 35-45 band spans 0.18 in a* while the difference between crossing it upwards
#: and downwards is 0.09 to 0.29 - the lag alone is as large as the signal.
HUMIDITY_BANDS = [32, 50, 60, 70, 80, 90]
HUMIDITY_LABELS = ['<45', '~50', '~60', '~70', '~80', '~90']
#: Lower edge of each band. The first is the bottom of the fitted range.
#:
#: The first elevated-RH edge is 45, matching the reference labels and the
#: displayed <45 dry band. It was 47.5 before the v49 alignment on 2026-10-09.
#: Higher edges retain the offsets between adjacent logged plateaus.
#:
#: Moving the last edge from 85 to 87.5 leaves the 90 hold 2.9 %RH of room instead
#: of 5.4, which looked like the price of the change: `~90` fell from 0.98 to 0.84.
#: It was not. Those figures came from an extraction that indexed the humidity log
#: by its rounded `Time [s]` column and so threw away 7 to 41 samples per log; read
#: against the logger's own clock instead, `~90` is 1.00 and nothing is given back.
#:
#: The top is bounded by the colour, not by the edges. a* rises to about RH 95 and
#: then folds back, so above RH 91.5 it cannot be told from RH 60, and no training
#: recording holds up there. There is no band above `~90`, and `~90` means "at
#: least this humid" rather than a closed interval. See STEPPED_HUMIDITY_REPORT.md.
HUMIDITY_EDGES = [20.0, 45.0, 57.5, 67.5, 77.5, 87.5]
#: Bands that count as an elevated-humidity response.
HUMIDITY_RESPONSE_BANDS = [40, 50, 60, 70, 80, 90]
#: Reported hydrogen levels. 0 % is reported as a level so that an H2 reading of
#: zero is explicit; the state is then `initial` rather than `H2`.
HYDROGEN_LEVELS = [0, 1, 2, 3, 4]
HYDROGEN_LABELS = ['0', '1', '2', '3', '4']
HYDROGEN_RESPONSE_LEVELS = [1, 2, 3, 4]
#: Under co-exposure the flame response is about a fifth of its hydrogen-only
#: size, so the four levels collapse to two.
CO_EXPOSURE_LEVELS = [2, 4]
CO_EXPOSURE_LABELS = ['<=2', '>=3']


def _index(value: float) -> int:
    """Which centred band a %RH value falls in, clamped to the ends."""
    for i in range(len(HUMIDITY_EDGES) - 1, 0, -1):
        if value >= HUMIDITY_EDGES[i]:
            return i
    return 0


def humidity_band(value: float) -> int | None:
    """The reported band as a number, or None outside the fitted 20-90 %RH.

    Use `humidity_label` when a value outside that range should be clamped into
    the nearest band instead - the two differ only there, and deliberately.
    """
    if value is None or pd.isna(value) or not 20 <= value <= 90:
        return None
    return HUMIDITY_BANDS[_index(value)]


def humidity_label(value: float) -> str:
    """The band label of a %RH value, clamped into the reported range.

    The one place this mapping lives. It had been written out seven times - in
    this module, in the colour model, in its reader, and in four evaluation
    scripts - so a change to a band boundary needed seven edits to be true.

    Clamping rather than refusing is what the evaluation scripts have always
    done, and their recorded numbers depend on it: a model that predicts 150 %RH
    is scored as having said ~90, not as having said nothing. `humidity_band`
    returns None there instead. Both behaviours are wanted; having them in one
    file is so that choosing between them is a decision rather than an accident.
    """
    return HUMIDITY_LABELS[_index(value)]


def humidity_band_of_label(label: str) -> int | None:
    """The numeric band that goes with a label, as the axis path reports it.

    Note 27 for '<35': that band runs from the bottom of the fitted range to 35,
    and 27 is its middle. The colour path reports the same bands, so it has to
    report the same numbers for them.
    """
    return dict(zip(HUMIDITY_LABELS, HUMIDITY_BANDS)).get(label)


def hydrogen_level(value: float) -> int | None:
    """The reported level, including 0 %."""
    if value is None or pd.isna(value):
        return None
    level = int(math.floor(value + 0.5))
    return level if 0 <= level <= 4 else None


def co_exposure_hydrogen(video: str, time: float, anchors: pd.DataFrame,
                         confirmed: pd.DataFrame) -> int | None:
    """H2 level from the reviewed optical stage times of a co-exposure clip."""
    if video in confirmed.index:
        row = confirmed.loc[video]
        times = [row.rise_1pct_s, row.rise_2pct_s, row.rise_3pct_s, row.peak_4pct_s]
        end = row.recovery_3pct_s
    elif video in anchors.index:
        row = anchors.loc[video]
        times = [row.h2_1pct_s, row.h2_2pct_s, row.h2_3pct_s, row.h2_4pct_s]
        end = row.reaction_end_s
    else:
        return None
    # Clips whose stage times were reviewed in the recovery direction, or never
    # filled in, carry no usable ramp.
    if any(pd.isna(t) for t in times) or times != sorted(times) or len(set(times)) < 4:
        return None
    end = max(end, times[3] + 5)
    if time < times[0] or time > end:
        return None
    return 1 + sum(time >= t for t in times[1:])


def annotate(frames: pd.DataFrame, anchors: pd.DataFrame,
             confirmed: pd.DataFrame) -> pd.DataFrame:
    """Add `state`, `h2_level` and `rh_band` columns."""
    state, hydrogen, humidity = [], [], []
    for row in frames.itertuples():
        s = level = band = None
        if row.kind == 'h2_only':
            level = hydrogen_level(row.h2_value)
            if row.condition == 'baseline_recovery':
                s, level = 'initial', 0
            elif level is not None:
                s = 'H2' if level >= 1 else 'initial'
            band = 25
        elif row.kind == 'rh_only':
            band = humidity_band(row.rh_value)
            if band is not None:
                s, level = ('RH' if band >= 40 else 'initial'), 0
        else:
            if row.condition == 'baseline_recovery':
                s, level, band = 'initial', 0, 25
            else:
                level = co_exposure_hydrogen(row.video, row.time, anchors, confirmed)
                if level:
                    # The lowest setpoints are the droplet's dry state, so those
                    # clips are hydrogen-only exposures, not co-exposures.
                    band = int(row.rh_setpoint)
                    s = 'H2' if band <= 30 else 'simultaneous'
        state.append(s)
        hydrogen.append(level)
        humidity.append(band)
    return frames.assign(state=state,
                         h2_level=pd.array(hydrogen, dtype='Int64'),
                         rh_band=pd.array(humidity, dtype='Int64'))


def _dry_frames(sub: pd.DataFrame) -> pd.DataFrame:
    kind = sub.kind.iloc[0]
    if kind == 'h2_only':
        # The hydrogen timelines are ramp endpoints, so every run starts at 0 %.
        return sub[sub.time <= 2.5]
    if kind == 'rh_only':
        return sub[sub.rh_value.fillna(1e9) <= 21]
    return sub[sub.condition == 'baseline_recovery']


def calibration_frames(frames: pd.DataFrame) -> pd.DataFrame:
    """The dry capture for each clip: its own RH 20 %, H2 0 % frames.

    A clip cut from the middle of a session need not contain the dry state. Its
    calibration then comes from elsewhere in the same session, which is what a
    single dry capture per session means in practice.
    """
    chosen = []
    for video, sub in frames.groupby('video'):
        pool = _dry_frames(sub)
        if len(pool) == 0:
            pool = _dry_frames(frames[frames.group == sub.group.iloc[0]])
            if len(pool) == 0:
                raise RuntimeError(f'no dry calibration frame for {video} or its session')
        chosen.append(pool.assign(video=video))
    return pd.concat(chosen)


def co_exposure_reference_window(video: str, anchors: pd.DataFrame,
                                 confirmed: pd.DataFrame) -> tuple[float, float] | None:
    """The humidified, H2-free stretch at the head of a co-exposure clip.

    Each clip starts with the humidity already applied and H2 still at zero, so
    this stretch is the reference an operator would capture before opening the
    H2 flow. It fixes the per-session offset of the flame axis under humidity.
    """
    if video in confirmed.index:
        return 0.0, float(confirmed.loc[video].rise_1pct_s)
    if video in anchors.index:
        row = anchors.loc[video]
        if pd.isna(row.h2_1pct_s):
            return None
        return float(row.reaction_start_s), float(row.h2_1pct_s)
    return None


#: Frames used to fit and to score the quantitation models.
#:
#: Two label-quality rules, both about how the timelines were written rather
#: than about how well anything performs:
#:
#: * The hydrogen timelines state when each level was *reached* on the way up,
#:   and the sensor does not retrace that curve on the way down - at the same
#:   stated level the response axis reads 1.02 rising and -0.17 recovering. So
#:   only the rising phase carries a usable concentration label.
#: * Away from a stated endpoint the level is interpolated, not measured. For
#:   humidity, which ramps slowly between long holds, keeping frames near an
#:   endpoint raises held-out balanced accuracy from 0.594 to 0.692.
SETTLING_WINDOW_S = 10.0


def rising_phase(frames: pd.DataFrame, clips: dict,
                 anchors: pd.DataFrame | None = None,
                 confirmed: pd.DataFrame | None = None) -> pd.Series:
    """True for frames before the clip first reaches its top concentration.

    Co-exposure clips take their peak time from the reviewed stage sheets, which
    is where their concentrations are recorded at all.
    """
    peak = {}
    for video, clip in clips.items():
        timeline = clip.get('hydrogen_timeline') or []
        reached = [segment[1] for segment in timeline if segment[2] == 4]
        peak[video] = min(reached) if reached else float('inf')
    if confirmed is not None:
        for video, row in confirmed.iterrows():
            if pd.notna(row.peak_4pct_s):
                peak[video] = float(row.peak_4pct_s)
    if anchors is not None:
        for video, row in anchors.iterrows():
            if video not in peak or peak[video] == float('inf'):
                if pd.notna(row.h2_4pct_s):
                    peak[video] = float(row.h2_4pct_s)
    return frames.time <= frames.video.map(peak).fillna(float('inf'))


def near_endpoint(frames: pd.DataFrame, clips: dict,
                  window: float | None = None) -> pd.Series:
    """True for frames within `window` seconds of a stated timeline endpoint."""
    window = SETTLING_WINDOW_S if window is None else window
    def distance(row):
        clip = clips.get(row.video)
        if clip is None:
            return float('inf')
        timeline = (clip['hydrogen_timeline'] if row.kind == 'h2_only'
                    else clip['humidity_timeline'])
        if not timeline:
            return float('inf')
        return min(abs(row.time - segment[1]) for segment in timeline)
    return frames.apply(distance, axis=1) <= window
