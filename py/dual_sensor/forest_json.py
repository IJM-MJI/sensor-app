"""ExtraTrees forests as plain JSON, evaluated exactly as scikit-learn 1.9 does.

A pickled forest can only be loaded by a compatible scikit-learn and cannot be
read by anyone checking the model. This stores each tree as arrays (feature,
threshold, children, leaf value) and reproduces sklearn's arithmetic:

- inputs are cast to float32 and compared `x <= threshold` with the float64
  threshold, as in sklearn's tree traversal;
- a tree returns its leaf `value` unchanged (in sklearn >= 1.4 a classifier
  leaf already holds class fractions; predict_proba does not renormalise);
- the forest adds tree outputs in estimator order and divides by the number
  of trees, which is what sklearn does with n_jobs=1. With n_jobs > 1 sklearn
  adds in thread-completion order, so its output can differ in the last bit;
  this module's order is fixed.

Floats go through json's repr, so thresholds and leaf values round-trip
exactly. `export_error` in the freeze record is the maximum difference against
the source estimator, and must be 0.
"""
import numpy as np

FORMAT = 'extra-trees-json-v1'


def export(estimator):
    """Serialise a fitted ExtraTreesRegressor/ExtraTreesClassifier."""
    if estimator.n_outputs_ != 1:
        raise ValueError('only single-output forests are supported')
    classifier = hasattr(estimator, 'classes_')
    trees = []
    for tree in estimator.estimators_:
        t = tree.tree_
        leaf = t.children_left == -1
        values = t.value[:, 0, :] if classifier else t.value[:, 0, 0]
        trees.append(dict(
            feature=[int(f) if not is_leaf else -1 for f, is_leaf in zip(t.feature, leaf)],
            threshold=[float(v) if not is_leaf else 0.0 for v, is_leaf in zip(t.threshold, leaf)],
            left=[int(v) for v in t.children_left],
            right=[int(v) for v in t.children_right],
            missing_left=[bool(v) for v in t.missing_go_to_left],
            value=[(list(map(float, v)) if classifier else float(v)) if is_leaf else None
                   for v, is_leaf in zip(values, leaf)]))
    out = dict(format=FORMAT, kind='classifier' if classifier else 'regressor',
               source=type(estimator).__name__, n_features=int(estimator.n_features_in_),
               trees=trees)
    if classifier:
        out['classes'] = [c.item() if hasattr(c, 'item') else c for c in estimator.classes_]
    return out


class JsonForest:
    """predict / predict_proba with sklearn's signature and arithmetic."""

    def __init__(self, data):
        if data.get('format') != FORMAT:
            raise ValueError('unknown forest format: %r' % data.get('format'))
        self.kind = data['kind']
        self.n_features_in_ = data['n_features']
        if self.kind == 'classifier':
            self.classes_ = np.array(data['classes'])
        self._trees = []
        for t in data['trees']:
            leaf = np.array(t['left']) == -1
            width = len(data['classes']) if self.kind == 'classifier' else 1
            value = np.zeros((len(leaf), width))
            for i in np.flatnonzero(leaf):
                value[i] = t['value'][i]
            self._trees.append((np.array(t['feature']), np.array(t['threshold'], dtype=np.float64),
                                np.array(t['left']), np.array(t['right']),
                                np.array(t['missing_left'], dtype=bool), leaf, value))

    def _matrix(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError('expected %d features' % self.n_features_in_)
        return X

    def _accumulate(self, X):
        X = self._matrix(X)
        rows = np.arange(len(X))
        width = self._trees[0][-1].shape[1]
        total = np.zeros((len(X), width))
        for feature, threshold, left, right, missing_left, leaf, value in self._trees:
            node = np.zeros(len(X), dtype=np.intp)
            active = ~leaf[node]
            while active.any():
                n = node[active]
                x = X[rows[active], feature[n]]
                # sklearn sends NaN to the side recorded at fit time.
                go_left = np.where(np.isnan(x), missing_left[n], x <= threshold[n])
                node[active] = np.where(go_left, left[n], right[n])
                active = ~leaf[node]
            total += value[node]
        total /= len(self._trees)
        return total

    def predict_proba(self, X):
        if self.kind != 'classifier':
            raise AttributeError('predict_proba is only defined for classifiers')
        return self._accumulate(X)

    def predict(self, X):
        out = self._accumulate(X)
        if self.kind == 'classifier':
            return self.classes_.take(np.argmax(out, axis=1), axis=0)
        return out[:, 0]


def export_error(estimator, forest, X):
    """Largest absolute difference between the source forest and its JSON copy."""
    if hasattr(estimator, 'classes_'):
        a, b = estimator.predict_proba(X), forest.predict_proba(X)
        if not np.array_equal(estimator.predict(X), forest.predict(X)):
            return float('inf')
    else:
        a, b = estimator.predict(X), forest.predict(X)
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))) if len(a) else 0.0
