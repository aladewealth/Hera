"""v0.4.1 step 4: CPU demo recorder contract (scripts/record_demos_cpu.py)."""
import numpy as np

from scripts.record_demos_cpu import record_episode


def test_record_episode_contract():
    meta, S, A, E = record_episode(("C", 1000, 0.1))
    assert S.shape[1] == 70 and A.shape == E.shape == (len(S), 14)
    assert meta["steps"] == len(S)
    # gripper dims are never noised; arm dims are (label = clean teacher, executed = noisy, clipped)
    np.testing.assert_array_equal(A[:, [6, 13]], E[:, [6, 13]])
    assert np.abs(A[:, :6] - E[:, :6]).mean() > 0.01
    assert np.all(np.abs(E) <= 1.0)
    # prev-action obs dims (44-57) hold the EXECUTED action of the previous step
    np.testing.assert_allclose(S[1:, 44:58], E[:-1], atol=1e-5)


def test_record_episode_plate_pose_same_trajectory():
    """v0.4.2: recording with the plate-pose obs appends 5 dims and leaves the teacher trajectory unchanged."""
    m0, S0, A0, _ = record_episode(("C_rand", 1003, 0.1))
    m1, S1, A1, _ = record_episode(("C_rand", 1003, 0.1, True))
    assert S1.shape == (len(S0), 75)
    np.testing.assert_array_equal(S0, S1[:, :70])
    np.testing.assert_array_equal(A0, A1)
    assert m0["success"] == m1["success"]
