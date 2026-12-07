from veritlt.lf.executor import (PLACEHOLDER, build_table, execute, fill_placeholders, mask_values,
                                 parse_lf, run, to_str)

HEADER = ["opponent", "result", "attendance"]
ROWS = [
    ["new york giants", "w 23 - 17", "67000"],
    ["atlanta falcons", "l 14 - 10", "39700"],
    ["new orleans saints", "w 26 - 14", "54000"],
    ["new york giants", "w 17 - 13", "27500"],
    ["pittsburgh steelers", "w 17 - 14", "61500"],
]
EAGLES = "eq { avg { filter_str_eq { all_rows ; result ; w } ; attendance } ; 52500 } = true"


def test_parse_roundtrip():
    tree = parse_lf(EAGLES)
    assert to_str(tree) == EAGLES.replace(" = true", "")


def test_eagles_true_and_cells():
    ok, cells = run(EAGLES, HEADER, ROWS)
    assert ok
    wins = {0, 2, 3, 4}
    assert {(r, "result") for r in wins} <= cells
    assert {(r, "attendance") for r in wins} <= cells
    assert (1, "attendance") not in cells        # the lost game is not used


def test_wrong_value_is_false():
    ok, _ = run(EAGLES.replace("52500", "60000"), HEADER, ROWS)
    assert not ok


def test_value_free_fill():
    masked = mask_values(parse_lf(EAGLES))
    assert PLACEHOLDER in to_str(masked)
    filled = fill_placeholders(masked, build_table(HEADER, ROWS))
    assert to_str(filled).endswith("; 52500 }")
    assert execute(filled, build_table(HEADER, ROWS)) == True  # noqa: E712
