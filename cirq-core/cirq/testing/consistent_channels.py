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

from typing import Any

import numpy as np

import cirq


def assert_consistent_channel(gate: Any, rtol: float = 1e-5, atol: float = 1e-8) -> None:
    """Asserts that a given gate has Kraus operators and that they are properly normalized."""
    assert cirq.has_kraus(gate), f"Given gate {gate!r} does not return True for cirq.has_kraus."
    kraus_ops = cirq.kraus(gate)
    assert cirq.is_cptp(kraus_ops=kraus_ops, rtol=rtol, atol=atol), (
        f"Kraus operators for {gate!r} did not sum to identity up to expected tolerances. "
        f"Summed to {sum(m.T.conj() @ m for m in kraus_ops)}"
    )


def assert_consistent_mixture(gate: Any, rtol: float = 1e-5, atol: float = 1e-8) -> None:
    """Asserts that a given gate is a mixture and the mixture probabilities sum to one."""
    assert cirq.has_mixture(gate), f"Give gate {gate!r} does not return for cirq.has_mixture."
    mixture = cirq.mixture(gate)
    total = np.sum(np.fromiter((k for k, v in mixture), dtype=float))
    assert np.abs(1 - total) <= atol + rtol * np.abs(total), (
        f"The mixture for gate {gate!r} did not return coefficients that sum to 1. Summed to "
        f"{total}."
    )


def _assert_claim_is_true(name: str, claimed: bool, actual: Any, val: Any) -> None:
    """Asserts that a has_* protocol says yes exactly when a value is available."""
    __tracebackhide__ = True
    assert claimed == (actual is not None), (
        f"cirq.has_{name} returned {claimed} for {val!r}, but cirq.{name} "
        f"{'did not return' if actual is None else 'returned'} a value."
    )


def assert_has_consistent_channel_protocols(
    val: Any, *, rtol: float = 1e-5, atol: float = 1e-8
) -> None:
    """Asserts that the kraus, mixture and unitary protocols describe the same channel.

    Also asserts that has_kraus, has_mixture and has_unitary are truthful.

    Kraus operators are not unique, so the descriptions are compared through their Choi
    matrices, which are unique for a given channel.

    Args:
        val: The value under test, usually a gate or an operation.
        rtol: Relative error tolerance.
        atol: Absolute error tolerance.

    Raises:
        AssertionError: If two protocols disagree.
    """
    __tracebackhide__ = True

    # Check unitary first, because cirq.mixture and cirq.kraus rely on cirq.has_unitary.
    unitary = cirq.unitary(val, None)
    _assert_claim_is_true("unitary", cirq.has_unitary(val), unitary, val)
    mixture = cirq.mixture(val, None)
    _assert_claim_is_true("mixture", cirq.has_mixture(val), mixture, val)
    kraus = cirq.kraus(val, None)
    _assert_claim_is_true("kraus", cirq.has_kraus(val), kraus, val)

    assert kraus is not None, f"{val!r} has no Kraus representation."
    choi = cirq.kraus_to_choi(kraus)

    if mixture is not None:
        assert all(p >= 0 for p, _ in mixture), f"{val!r} has a negative mixture probability."
        np.testing.assert_allclose(
            cirq.kraus_to_choi([np.sqrt(p) * u for p, u in mixture]),
            choi,
            rtol=rtol,
            atol=atol,
            err_msg=f"cirq.mixture and cirq.kraus describe different channels for {val!r}.",
        )

    if unitary is not None:
        np.testing.assert_allclose(
            cirq.kraus_to_choi([unitary]),
            choi,
            rtol=rtol,
            atol=atol,
            err_msg=f"cirq.unitary and cirq.kraus describe different channels for {val!r}.",
        )


def assert_kraus_operators_are_minimal(val: Any, *, atol: float = 1e-8) -> None:
    """Asserts that a channel uses as few Kraus operators as possible.

    The smallest possible number of Kraus operators equals the rank of the Choi matrix.
    Operators that are numerically zero are not counted, because channels often produce
    them at boundary parameters such as a noise probability of 0.

    Args:
        val: The value under test, usually a gate or an operation.
        atol: Squared norms and Choi eigenvalues at or below this value count as zero.

    Raises:
        AssertionError: If the channel has redundant Kraus operators.
    """
    __tracebackhide__ = True

    kraus = cirq.kraus(val)
    count = sum(np.linalg.norm(k) ** 2 > atol for k in kraus)
    rank = np.linalg.matrix_rank(cirq.kraus_to_choi(kraus), tol=atol, hermitian=True)
    assert count == rank, f"{val!r} has {count} nonzero Kraus operators, but only needs {rank}."


def assert_unital_qubit_channel_has_mixture(val: Any, *, atol: float = 1e-8) -> None:
    """Asserts that a unital channel on one qubit has a mixture representation.

    A channel is unital if it maps the identity to itself. Every unital channel on a single
    qubit is a mixture of unitaries. This is false in higher dimensions, so other shapes are
    not checked. Measurements are not checked either, because they also record a result.

    Args:
        val: The value under test, usually a gate or an operation.
        atol: Absolute error tolerance for deciding whether the channel is unital.

    Raises:
        AssertionError: If the channel is a unital qubit channel without a mixture.
    """
    __tracebackhide__ = True

    if cirq.qid_shape(val) != (2,) or cirq.is_measurement(val):
        return
    image_of_identity = sum(k @ k.conj().T for k in cirq.kraus(val))
    if np.allclose(image_of_identity, np.eye(2), rtol=0, atol=atol):
        assert cirq.has_mixture(val), f"{val!r} is unital, but cirq.has_mixture returned False."


def assert_has_consistent_channel_representations(
    val: Any, *, rtol: float = 1e-5, atol: float = 1e-8
) -> None:
    """Asserts that the Kraus, Choi and superoperator forms describe the same channel.

    Args:
        val: The value under test, usually a gate or an operation.
        rtol: Relative error tolerance.
        atol: Absolute error tolerance.

    Raises:
        AssertionError: If two representations disagree.
    """
    __tracebackhide__ = True

    kraus = [np.asarray(k, dtype=np.complex128) for k in cirq.kraus(val)]
    choi = cirq.kraus_to_choi(kraus)
    superoperator = cirq.kraus_to_superoperator(kraus)

    comparisons = [
        ("operation_to_choi", cirq.operation_to_choi(val), choi),
        ("superoperator_to_choi", cirq.superoperator_to_choi(superoperator), choi),
        ("choi_to_kraus", cirq.kraus_to_choi(cirq.choi_to_kraus(choi, atol=atol)), choi),
        ("operation_to_superoperator", cirq.operation_to_superoperator(val), superoperator),
        ("choi_to_superoperator", cirq.choi_to_superoperator(choi), superoperator),
    ]
    getter = getattr(val, "_superoperator_", None)
    result = NotImplemented if getter is None else getter()
    if result is not NotImplemented:
        comparisons.append(("_superoperator_", result, superoperator))

    for name, actual, expected in comparisons:
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=rtol,
            atol=atol,
            err_msg=f"{name} is inconsistent with cirq.kraus for {val!r}.",
        )


def assert_implements_consistent_channel(
    val: Any,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    check_minimal_kraus: bool = True,
    check_unital_mixture: bool = True,
) -> None:
    """Asserts that every description of a channel is valid and that they all agree.

    Args:
        val: The value under test, usually a gate or an operation.
        rtol: Relative error tolerance.
        atol: Absolute error tolerance.
        check_minimal_kraus: Whether to require a minimal number of Kraus operators.
        check_unital_mixture: Whether to require unital qubit channels to have a mixture.

    Raises:
        AssertionError: If any check fails.
    """
    __tracebackhide__ = True

    assert_consistent_channel(val, rtol=rtol, atol=atol)
    assert_has_consistent_channel_protocols(val, rtol=rtol, atol=atol)
    assert_has_consistent_channel_representations(val, rtol=rtol, atol=atol)
    if hasattr(val, "_apply_channel_"):
        cirq.testing.assert_has_consistent_apply_channel(val, atol=atol)
    if check_minimal_kraus:
        assert_kraus_operators_are_minimal(val, atol=atol)
    if check_unital_mixture:
        assert_unital_qubit_channel_has_mixture(val, atol=atol)
