"""Experimental measured-RH model using both tracked indicator colour profiles."""
import numpy as np

from .fold_guard import check as fold_check
from .labels import humidity_label


def build_features(profile, baseline):
    return dict(profile, **{'delta_'+k: v-baseline[k] for k, v in profile.items()})


class RHColorModel:
    def __init__(self, parameters):
        if parameters.get('schema') != 'rh-color-profile-v1':
            raise ValueError('unsupported RH model')
        self.parameters = parameters

    def read(self, profile, baseline, *, verified_rh_only=False):
        if not verified_rh_only:
            raise ValueError('RH-only condition required; flame response is confounded by H2')
        features = build_features(profile, baseline)
        x = np.array([features[k] for k in self.parameters['columns']], dtype=float)
        if not np.isfinite(x).all():
            raise ValueError('nonfinite colour features')
        kind = self.parameters.get('estimator', 'ridge')
        if kind == 'trees':
            x = x.astype(np.float32)  # match sklearn tree input precision
            predictions = []
            for tree in self.parameters['trees']:
                node = 0
                while tree['left'][node] != -1:
                    node = tree['left'][node] if x[tree['feature'][node]] <= tree['threshold'][node] else tree['right'][node]
                predictions.append(tree['value'][node])
            value = float(np.mean(predictions))
        elif kind == 'boosting':
            # A gradient-boosted sum rather than a forest average, and the trees carry
            # their own leaf flags because a boosted tree can be a single leaf. The
            # thresholds are float64 here: this estimator bins its inputs when fitting
            # but compares against unbinned values when predicting.
            value = float(self.parameters['baseline'])
            for tree in self.parameters['trees']:
                node = 0
                while not tree['leaf'][node]:
                    node = (tree['left'][node]
                            if x[tree['feature'][node]] <= tree['threshold'][node]
                            else tree['right'][node])
                value += tree['value'][node]
        else:
            value = float(x@np.array(self.parameters['coefficients'])+self.parameters['intercept'])
        valid = 20 <= value <= 90
        # A reading can be inside the validated range and still be wrong, because the
        # droplet's a* folds back above about RH 95 and a frame from up there reads as
        # mid-range. `fold_guard` catches that from b*, which does not fold.
        fold = fold_check(self.parameters.get('fold_guard'), value, features)
        if valid and not fold['ok']:
            return dict(rh_percent_estimate=value, rh_band=None,
                        status='above_the_colour_fold', fold_guard=fold,
                        color_fractions={k: v for k, v in profile.items()
                                         if k.endswith('_fraction')})
        label = humidity_label(value) if valid else None
        return dict(rh_percent_estimate=value, rh_band=label,
                    status='experimental_rh_only' if valid else 'outside_validated_range',
                    fold_guard=fold,
                    color_fractions={k: v for k, v in profile.items() if k.endswith('_fraction')})
