"""
Self-contained latex_math scorer for JustRL DAPORewardManager.

Mirrors GRESO's latex_math.compute_score behaviour:
  - 1.0  if correct (symbolic equivalence via math_verify)
  - 0.1  if wrong but response has a boxed answer (format reward)
  - 0.0  if no boxed answer found

JustRL DAPORewardManager calls:
    compute_score(data_source=..., solution_str=..., ground_truth=..., extra_info=...)
"""

from math_verify import parse, verify, LatexExtractionConfig


def _last_boxed_only_string(s):
    idx = s.rfind("\\boxed")
    if idx < 0:
        idx = s.rfind("\\fbox")
        if idx < 0:
            return None
    i, depth = idx, 0
    right = None
    while i < len(s):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                right = i
                break
        i += 1
    return s[idx : right + 1] if right is not None else None


def _remove_boxed(s):
    for prefix in ("\\boxed ", "\\boxed{"):
        if s.startswith(prefix):
            return s[len(prefix) : (-1 if prefix.endswith("{") else len(s))]
    return s


def _math_equivalent(pred, gold):
    def _wrap(x):
        x = str(x).strip()
        if not x.startswith("$"):
            x = "$" + x
        if not x.endswith("$"):
            x = x + "$"
        return x
    return verify(parse(_wrap(pred)), parse(_wrap(gold)))


def compute_score(data_source=None, solution_str=None, ground_truth=None,
                  extra_info=None, **kwargs):
    if solution_str is None:
        return {"score": 0.0, "acc": False}

    boxed = _last_boxed_only_string(solution_str)
    if boxed is None:
        return {"score": 0.0, "acc": False}

    try:
        ans = _remove_boxed(boxed)
        correct = bool(_math_equivalent(ans, ground_truth))
        score = 1.0 if correct else 0.1
    except Exception:
        score, correct = 0.1, False

    return {"score": score, "acc": correct}
