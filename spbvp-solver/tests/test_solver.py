import pytest
import spbvp_core as core

@pytest.mark.parametrize("name", list(core.EXAMPLES)[:3])
def test_shishkin_error_decreases(name):
    P = core.make_problem(eps=1e-4, **core.EXAMPLES[name])
    e = [core.solve(P, N)["error"] for N in (64, 256)]
    assert e[1] < e[0] / 2 and e[1] < 0.1

def test_rejects_code_in_formula():
    with pytest.raises(ValueError):
        core.expression("__import__('os')")
