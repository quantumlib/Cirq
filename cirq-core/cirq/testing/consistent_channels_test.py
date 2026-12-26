# Copyright 2022 The Cirq Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import numpy as np
import pytest

import cirq


def test_assert_consistent_channel_valid() -> None:
    channel = cirq.KrausChannel(kraus_ops=(np.array([[0, 1], [0, 0]]), np.array([[1, 0], [0, 0]])))
    cirq.testing.assert_consistent_channel(channel)


def test_assert_consistent_channel_tolerances() -> None:
    # This channel is off by 1e-5 from the identity matrix in the consistency condition.
    channel = cirq.KrausChannel(
        kraus_ops=(np.array([[0, np.sqrt(1 - 1e-5)], [0, 0]]), np.array([[1, 0], [0, 0]]))
    )
    # We are comparing to identity, so rtol is same as atol for non-zero entries.
    cirq.testing.assert_consistent_channel(channel, rtol=1e-5, atol=0)
    with pytest.raises(AssertionError):
        cirq.testing.assert_consistent_channel(channel, rtol=1e-6, atol=0)
    cirq.testing.assert_consistent_channel(channel, rtol=0, atol=1e-5)
    with pytest.raises(AssertionError):
        cirq.testing.assert_consistent_channel(channel, rtol=0, atol=1e-6)


def test_assert_consistent_channel_invalid() -> None:
    channel = cirq.KrausChannel(kraus_ops=(np.array([[1, 1], [0, 0]]), np.array([[1, 0], [0, 0]])))
    with pytest.raises(AssertionError, match=r"cirq.KrausChannel.*2 1"):
        cirq.testing.assert_consistent_channel(channel)


def test_assert_consistent_channel_not_kraus() -> None:
    with pytest.raises(AssertionError, match="12.*has_kraus"):
        cirq.testing.assert_consistent_channel(12)


def test_assert_consistent_mixture_valid() -> None:
    mixture = cirq.X.with_probability(0.1)
    cirq.testing.assert_consistent_mixture(mixture)


def test_assert_consistent_mixture_not_mixture() -> None:
    not_mixture = cirq.amplitude_damp(0.1)
    with pytest.raises(AssertionError, match="has_mixture"):
        cirq.testing.assert_consistent_mixture(not_mixture)


class _MixtureGate(cirq.testing.SingleQubitGate):
    def __init__(self, p, q):
        self._p = p
        self._q = q
        super().__init__()

    def _mixture_(self):
        return (self._p, cirq.unitary(cirq.I)), (self._q, cirq.unitary(cirq.X))


def test_assert_consistent_mixture_not_normalized() -> None:
    mixture = _MixtureGate(0.1, 0.85)
    with pytest.raises(AssertionError, match="sum to 1"):
        cirq.testing.assert_consistent_mixture(mixture)

    mixture = _MixtureGate(0.2, 0.85)
    with pytest.raises(AssertionError, match="sum to 1"):
        cirq.testing.assert_consistent_mixture(mixture)


def test_assert_consistent_mixture_tolerances() -> None:

    # This gate is 1e-5 off being properly normalized.
    mixture = _MixtureGate(0.1, 0.9 - 1e-5)
    # Defaults of rtol=1e-5, atol=1e-8 are fine.
    cirq.testing.assert_consistent_mixture(mixture)

    with pytest.raises(AssertionError, match="sum to 1"):
        cirq.testing.assert_consistent_mixture(mixture, rtol=0, atol=1e-6)

    with pytest.raises(AssertionError, match="sum to 1"):
        cirq.testing.assert_consistent_mixture(mixture, rtol=1e-6, atol=0)


class _FakeChannel(cirq.testing.SingleQubitGate):
    """A gate whose descriptions can be set independently, so that they can disagree."""

    def __init__(self, **results):
        for name, result in results.items():
            setattr(self, f"_{name}_", lambda *args, result=result: result)


_I = np.eye(2)
_X = cirq.unitary(cirq.X)
_Z = cirq.unitary(cirq.Z)
_PHASE_FLIP_KRAUS = (np.sqrt(0.5) * _I, np.sqrt(0.5) * _Z)
_DAMPING_KRAUS = cirq.kraus(cirq.amplitude_damp(0.3))


def _random_kraus(dimension: int, count: int, seed: int) -> list[np.ndarray]:
    """Slices a random unitary into Kraus operators, which guarantees a valid channel."""
    unitary = cirq.testing.random_unitary(dimension * count, random_state=seed)
    return [unitary[i * dimension : (i + 1) * dimension, :dimension] for i in range(count)]


@pytest.mark.parametrize(
    "val",
    [
        cirq.X,
        cirq.CNOT,
        cirq.X**0.3,
        cirq.X.with_probability(0.3),
        cirq.phase_damp(0.3).on(cirq.LineQubit(0)),
        cirq.ResetChannel(dimension=3),
        cirq.MeasurementGate(1, "a"),
        cirq.MixedUnitaryChannel(cirq.mixture(cirq.bit_flip(0.2))),
        cirq.KrausChannel(_DAMPING_KRAUS),
        cirq.StatePreparationChannel(np.array([1, 0, 0, 1]) / np.sqrt(2)),
    ],
)
def test_assert_implements_consistent_channel_valid(val) -> None:
    cirq.testing.assert_implements_consistent_channel(val)


@pytest.mark.parametrize("num_qubits", [1, 2])
@pytest.mark.parametrize("seed", range(5))
def test_assert_implements_consistent_channel_random(num_qubits, seed) -> None:
    kraus = _random_kraus(2**num_qubits, 3, seed)
    cirq.testing.assert_implements_consistent_channel(cirq.KrausChannel(kraus))


@pytest.mark.parametrize("seed", range(5))
def test_kraus_operators_are_compared_as_channels(seed) -> None:
    # Mixing Kraus operators with a unitary changes the operators, but not the channel.
    remix = cirq.testing.random_unitary(2, random_state=seed)
    kraus = tuple(np.einsum("ij,jkl->ikl", remix, np.array(_PHASE_FLIP_KRAUS)))
    assert not np.allclose(kraus, _PHASE_FLIP_KRAUS)
    val = _FakeChannel(kraus=kraus, mixture=((0.5, _I), (0.5, _Z)))
    cirq.testing.assert_implements_consistent_channel(val)


@pytest.mark.parametrize(
    "results, message",
    [
        ({"kraus": _PHASE_FLIP_KRAUS, "mixture": ((0.5, _I), (0.5, _X))}, "cirq.mixture and"),
        ({"kraus": (_X,), "mixture": ((1.0, _X),), "unitary": _Z}, "cirq.unitary and"),
        ({"kraus": (_I,), "mixture": ((1.5, _I), (-0.5, _X))}, "negative mixture probability"),
        ({"kraus": _DAMPING_KRAUS, "has_mixture": True}, "has_mixture returned True"),
        ({"mixture": ((0.5, _I), (0.5, _X)), "has_mixture": False}, "has_mixture returned False"),
        ({"kraus": _DAMPING_KRAUS, "has_kraus": False}, "has_kraus returned False"),
        ({"kraus": _DAMPING_KRAUS, "has_unitary": True}, "has_unitary returned True"),
        ({}, "no Kraus representation"),
    ],
)
def test_assert_has_consistent_channel_protocols_invalid(results, message) -> None:
    with pytest.raises(AssertionError, match=message):
        cirq.testing.assert_has_consistent_channel_protocols(_FakeChannel(**results))


def test_assert_has_consistent_channel_representations_superoperator() -> None:
    check = cirq.testing.assert_has_consistent_channel_representations
    good = cirq.kraus_to_superoperator(_DAMPING_KRAUS)
    check(_FakeChannel(kraus=_DAMPING_KRAUS, superoperator=good))
    check(_FakeChannel(kraus=_DAMPING_KRAUS, superoperator=NotImplemented))
    check(cirq.Moment(cirq.amplitude_damp(0.3).on(cirq.LineQubit(0))))
    with pytest.raises(AssertionError, match="_superoperator_ is inconsistent"):
        check(_FakeChannel(kraus=_DAMPING_KRAUS, superoperator=np.eye(4)))


def test_assert_implements_consistent_channel_checks_apply_channel() -> None:
    class BadShortcut(cirq.testing.SingleQubitGate):
        def _kraus_(self):
            return _DAMPING_KRAUS

        def _apply_channel_(self, args: cirq.ApplyChannelArgs):
            return args.target_tensor

    with pytest.raises(AssertionError, match="Not equal to tolerance"):
        cirq.testing.assert_implements_consistent_channel(BadShortcut())


def test_assert_implements_consistent_channel_not_normalized() -> None:
    with pytest.raises(AssertionError, match="did not sum to identity"):
        cirq.testing.assert_implements_consistent_channel(_FakeChannel(kraus=(0.5 * _I,)))


def test_assert_kraus_operators_are_minimal() -> None:
    cirq.testing.assert_kraus_operators_are_minimal(_FakeChannel(kraus=(_I, 0 * _I)))

    redundant = _FakeChannel(kraus=(np.sqrt(0.5) * _X, np.sqrt(0.5) * _X))
    with pytest.raises(AssertionError, match="has 2 nonzero Kraus operators, but only needs 1"):
        cirq.testing.assert_kraus_operators_are_minimal(redundant)
    with pytest.raises(AssertionError, match="only needs 1"):
        cirq.testing.assert_implements_consistent_channel(redundant, check_unital_mixture=False)
    cirq.testing.assert_implements_consistent_channel(
        redundant, check_minimal_kraus=False, check_unital_mixture=False
    )


def test_assert_unital_qubit_channel_has_mixture() -> None:
    # Regression test for https://github.com/quantumlib/Cirq/issues/4578
    hidden = _FakeChannel(kraus=_PHASE_FLIP_KRAUS)
    with pytest.raises(AssertionError, match="is unital, but"):
        cirq.testing.assert_unital_qubit_channel_has_mixture(hidden)
    with pytest.raises(AssertionError, match="is unital, but"):
        cirq.testing.assert_implements_consistent_channel(hidden)
    cirq.testing.assert_implements_consistent_channel(hidden, check_unital_mixture=False)


def test_unital_qutrit_channel_does_not_need_mixture() -> None:
    # The Werner-Holevo channel is unital, but is not a mixture of unitaries.
    kraus = np.zeros((3, 3, 3))
    for k, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
        kraus[k, i, j] = np.sqrt(0.5)
        kraus[k, j, i] = -np.sqrt(0.5)

    class WernerHolevo(cirq.Gate):
        def _qid_shape_(self):
            return (3,)

        def _kraus_(self):
            return tuple(kraus)

    np.testing.assert_allclose(sum(k @ k.T for k in kraus), np.eye(3), atol=1e-8)
    cirq.testing.assert_implements_consistent_channel(WernerHolevo())
