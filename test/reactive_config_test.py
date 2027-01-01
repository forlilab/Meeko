from meeko import get_reactive_config


def test_collisions_within_second_set():
    # C1 and S1 both react with the ligand's C1, so a receptor holding
    # both could react with itself
    _, modpairs, collisions = get_reactive_config(
        ["C1"], ["S1", "C1"], eps12=1.0, r12=1.8, r13_scaling=0.5, r14_scaling=0.5
    )
    assert ("C1", "S1") in modpairs
    assert ("C1", "S1") in collisions
    assert ("C1", "C1") in collisions
