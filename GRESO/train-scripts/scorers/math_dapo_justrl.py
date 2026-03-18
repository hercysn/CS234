"""
math_dapo scorer for JustRL DAPORewardManager.

Wraps JustRL's math_dapo.compute_score so that DAPORewardManager can use
it as a custom_reward_function for ANY data_source (including math500 val
sets whose data_source != 'dapo_math' and therefore don't hit the default
dispatch path).

Reward values: +1.0 correct, -1.0 incorrect.
Always returns {"score": ..., "acc": ..., "pred": ...}.

JustRL DAPORewardManager calls:
    compute_score(data_source=..., solution_str=..., ground_truth=..., extra_info=...)
"""

from verl.utils.reward_score.math_dapo import compute_score as _math_dapo_score


def compute_score(data_source=None, solution_str=None, ground_truth=None,
                  extra_info=None, **kwargs):
    if solution_str is None:
        return {"score": -1.0, "acc": False, "pred": None}
    return _math_dapo_score(solution_str, str(ground_truth))
