"""Automatic two-photo app route: one explicit function, frozen JSON models.

    from dual_sensor.app_v70 import read_pair
    answer = read_pair(initial_bgr, reaction_bgr, state_hint='H2O_only', h2_expert_probability=0.21)

`state_hint` and `h2_expert_probability` come from the browser's state and H2
classifiers (web/). The answer is the JSON of the app's
/api/read-pair-h2-consensus; check_oracle.py compares it with archived answers.
"""
from .route import POLICY, read_pair

__all__ = ['POLICY', 'read_pair']
