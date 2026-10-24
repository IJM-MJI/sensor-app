"""Compute each intermediate once per request (and once per initial photo).

Several layers need the sensor rectangles, the crop, the tracker, the joint
features and the RH-only reading. These are pure functions of the two
photographs, so they are computed once and cached here. Failures are cached
too: a later layer that asks again receives the same exception it would have
raised on recomputing.
"""
import copy
import hashlib
from collections import OrderedDict
from threading import RLock

from ..auto_regions import auto_rectangles
from ..reference_regions import ReferenceRegions
from ..simultaneous_reader import crop_pair
from .features import CompactDrop, joint_features
from .rh_only import read_rh_only


class _Lazy:
    """Memoise a zero-argument computation, including the exception it raises."""

    def __init__(self, compute):
        self._compute, self._done, self._value, self._error = compute, False, None, None
        self._lock = RLock()

    def get(self):
        with self._lock:
            if not self._done:
                try:
                    self._value = self._compute()
                except Exception as error:  # re-raised unchanged to every caller
                    self._error = error
                self._done = True
        if self._error is not None:
            raise self._error
        return self._value


class InitialPhoto:
    """State that depends on the initial photograph alone."""

    def __init__(self, initial):
        self.image = initial
        self.rectangles = _Lazy(lambda: auto_rectangles(initial)['rectangles'])
        self._trackers = {}
        self._lock = RLock()
        self.compact = _Lazy(self._compact)

    def tracker(self, first, mapped):
        """A fresh copy of the pristine tracker for this crop (callers may modify it)."""
        key = (first.shape, tuple(tuple(v) for v in mapped.values()))
        with self._lock:
            if key not in self._trackers:
                self._trackers[key] = _Lazy(lambda: ReferenceRegions(first, mapped))
            lazy = self._trackers[key]
        return copy.deepcopy(lazy.get())

    def _compact(self):
        rect = self.rectangles.get()
        first, _, mapped = crop_pair(self.image, self.image, rect)
        return CompactDrop(first, self.tracker(first, mapped))


_initials = OrderedDict()
_initials_lock = RLock()


def initial_photo(initial, keep=8):
    key = (initial.shape, hashlib.sha256(initial.tobytes()).hexdigest())
    with _initials_lock:
        if key not in _initials:
            _initials[key] = InitialPhoto(initial)
            if len(_initials) > keep:
                _initials.popitem(last=False)
        else:
            _initials.move_to_end(key)
        return _initials[key]


class PairContext:
    def __init__(self, initial, reaction):
        self.initial = initial
        self.reaction = reaction
        self._photo = None
        self.features = _Lazy(self._features)
        self.rh_only = _Lazy(lambda: read_rh_only(initial, reaction))

    @property
    def photo(self):
        # Looked up only when a layer needs the photographs: a rejected state
        # hint returns before any image is touched.
        if self._photo is None:
            self._photo = initial_photo(self.initial)
        return self._photo

    def _features(self):
        rect = self.photo.rectangles.get()
        first, second, mapped = crop_pair(self.initial, self.reaction, rect)
        return joint_features(first, second, self.photo.tracker(first, mapped))

    def compact_predict(self, joint):
        compact = self.photo.compact.get()
        _, second, _ = crop_pair(self.initial, self.reaction, self.photo.rectangles.get())
        return compact.predict(second, joint)
