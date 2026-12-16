import pytest
from mission import scene
from sweep import paired


def test_direction_and_exact_probability():
    good = {i: {"success": True} for i in range(6)}
    bad = {i: {"success": False} for i in reversed(range(6))}
    assert paired(good, bad)["sign_p"] == .03125
    assert paired(good, bad)["delta"] == -1
    assert paired(bad, good)["wins"] == 6
    assert paired(good, good)["sign_p"] == 1
    bad.pop(0)
    with pytest.raises(ValueError):
        paired(good, bad)


@pytest.mark.parametrize("name", ["Pillars", "Offset gate"])
def test_seeded_layout(name):
    assert scene(name, 42).obstacles == scene(name, 42).obstacles
    assert scene(name, 42).obstacles != scene(name, 43).obstacles
