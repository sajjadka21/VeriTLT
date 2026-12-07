from veritlt.eval.cs_metrics import average_precision, evaluate_ranking, r_precision
from veritlt.xai.baselines import string_match_scores


def test_perfect_and_worst_ranking():
    gold = {(0, 0), (1, 0)}
    assert r_precision([(0, 0), (1, 0), (2, 1)], gold) == 1.0
    assert r_precision([(2, 1), (3, 1), (0, 0)], gold) == 0.0
    assert average_precision([(0, 0), (1, 0)], gold) == 1.0


def test_string_match_prefers_mentioned_cells():
    header = ["player", "team"]
    rows = [["alice smith", "red"], ["bob jones", "blue"]]
    s = string_match_scores(header, rows, "bob jones played for the blue team")
    m = evaluate_ranking(s, {(1, 0), (1, 1)})
    assert m["r_precision"] == 1.0
