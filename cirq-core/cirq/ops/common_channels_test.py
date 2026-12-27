# Copyright 2018 The Cirq Developers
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

import re

import numpy as np
import pytest

import cirq
from cirq.protocols.act_on_protocol_test import ExampleSimulationState

X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]])

no_precision = cirq.CircuitDiagramInfoArgs(
    known_qubits=None,
    known_qubit_count=None,
    use_unicode_characters=True,
    precision=None,
    label_map=None,
)

round_to_6_prec = cirq.CircuitDiagramInfoArgs(
    known_qubits=None,
    known_qubit_count=None,
    use_unicode_characters=True,
    precision=6,
    label_map=None,
)

round_to_2_prec = cirq.CircuitDiagramInfoArgs(
    known_qubits=None,
    known_qubit_count=None,
    use_unicode_characters=True,
    precision=2,
    label_map=None,
)


def assert_mixtures_equal(actual, expected) -> None:
    """Assert equal for tuple of mixed scalar and array types."""
    for a, e in zip(actual, expected):
        np.testing.assert_almost_equal(a[0], e[0])
        np.testing.assert_almost_equal(a[1], e[1])


def test_asymmetric_depolarizing_channel() -> None:
    d = cirq.asymmetric_depolarize(0.1, 0.2, 0.3)
    np.testing.assert_almost_equal(
        cirq.kraus(d),
        (np.sqrt(0.4) * np.eye(2), np.sqrt(0.1) * X, np.sqrt(0.2) * Y, np.sqrt(0.3) * Z),
    )
    cirq.testing.assert_consistent_channel(d)
    cirq.testing.assert_consistent_mixture(d)

    assert cirq.AsymmetricDepolarizingChannel(p_x=0, p_y=0.1, p_z=0).num_qubits() == 1


def test_asymmetric_depolarizing_mixture() -> None:
    d = cirq.asymmetric_depolarize(0.1, 0.2, 0.3)
    assert_mixtures_equal(cirq.mixture(d), ((0.4, np.eye(2)), (0.1, X), (0.2, Y), (0.3, Z)))
    assert cirq.has_mixture(d)


def test_asymmetric_depolarizing_channel_repr() -> None:
    cirq.testing.assert_equivalent_repr(cirq.AsymmetricDepolarizingChannel(0.1, 0.2, 0.3))


def test_asymmetric_depolarizing_channel_str() -> None:
    assert (
        str(cirq.asymmetric_depolarize(0.1, 0.2, 0.3))
        == "asymmetric_depolarize(error_probabilities={'I': 0.3999999999999999, "
        "'X': 0.1, 'Y': 0.2, 'Z': 0.3})"
    )


def test_asymmetric_depolarizing_channel_eq() -> None:
    a = cirq.asymmetric_depolarize(0.0099999, 0.01)
    b = cirq.asymmetric_depolarize(0.01, 0.0099999)
    c = cirq.asymmetric_depolarize(0.0, 0.0, 0.0)

    assert cirq.approx_eq(a, b, atol=1e-2)
    assert not cirq.approx_eq(a, cirq.X)

    et = cirq.testing.EqualsTester()
    et.make_equality_group(lambda: c)
    et.add_equality_group(cirq.asymmetric_depolarize(0.0, 0.0, 0.1))
    et.add_equality_group(cirq.asymmetric_depolarize(0.0, 0.1, 0.0))
    et.add_equality_group(cirq.asymmetric_depolarize(0.1, 0.0, 0.0))
    et.add_equality_group(cirq.asymmetric_depolarize(0.1, 0.2, 0.3))
    et.add_equality_group(cirq.asymmetric_depolarize(0.3, 0.4, 0.3))
    et.add_equality_group(cirq.asymmetric_depolarize(1.0, 0.0, 0.0))
    et.add_equality_group(cirq.asymmetric_depolarize(0.0, 1.0, 0.0))
    et.add_equality_group(cirq.asymmetric_depolarize(0.0, 0.0, 1.0))


@pytest.mark.parametrize(
    'p_x,p_y,p_z', ((-0.1, 0.0, 0.0), (0.0, -0.1, 0.0), (0.0, 0.0, -0.1), (0.1, -0.1, 0.1))
)
def test_asymmetric_depolarizing_channel_negative_probability(p_x, p_y, p_z) -> None:
    with pytest.raises(ValueError, match='was less than 0'):
        cirq.asymmetric_depolarize(p_x, p_y, p_z)


@pytest.mark.parametrize(
    'p_x,p_y,p_z', ((1.1, 0.0, 0.0), (0.0, 1.1, 0.0), (0.0, 0.0, 1.1), (0.1, 0.9, 0.1))
)
def test_asymmetric_depolarizing_channel_bigly_probability(p_x, p_y, p_z) -> None:
    with pytest.raises(ValueError, match='was greater than 1'):
        cirq.asymmetric_depolarize(p_x, p_y, p_z)


def test_asymmetric_depolarizing_channel_text_diagram() -> None:
    a = cirq.asymmetric_depolarize(1 / 9, 2 / 9, 3 / 9)
    assert cirq.circuit_diagram_info(a, args=no_precision) == cirq.CircuitDiagramInfo(
        wire_symbols=('A(0.1111111111111111,0.2222222222222222,0.3333333333333333)',)
    )
    assert cirq.circuit_diagram_info(a, args=round_to_6_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('A(0.111111,0.222222,0.333333)',)
    )
    assert cirq.circuit_diagram_info(a, args=round_to_2_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('A(0.11,0.22,0.33)',)
    )


def test_depolarizing_channel() -> None:
    d = cirq.depolarize(0.3)
    np.testing.assert_almost_equal(
        cirq.kraus(d),
        (np.sqrt(0.7) * np.eye(2), np.sqrt(0.1) * X, np.sqrt(0.1) * Y, np.sqrt(0.1) * Z),
    )
    cirq.testing.assert_consistent_channel(d)
    cirq.testing.assert_consistent_mixture(d)


def test_depolarizing_channel_two_qubits() -> None:
    d = cirq.depolarize(0.15, n_qubits=2)
    np.testing.assert_almost_equal(
        cirq.kraus(d),
        (
            np.sqrt(0.85) * np.eye(4),
            np.sqrt(0.01) * np.kron(np.eye(2), X),
            np.sqrt(0.01) * np.kron(np.eye(2), Y),
            np.sqrt(0.01) * np.kron(np.eye(2), Z),
            np.sqrt(0.01) * np.kron(X, np.eye(2)),
            np.sqrt(0.01) * np.kron(X, X),
            np.sqrt(0.01) * np.kron(X, Y),
            np.sqrt(0.01) * np.kron(X, Z),
            np.sqrt(0.01) * np.kron(Y, np.eye(2)),
            np.sqrt(0.01) * np.kron(Y, X),
            np.sqrt(0.01) * np.kron(Y, Y),
            np.sqrt(0.01) * np.kron(Y, Z),
            np.sqrt(0.01) * np.kron(Z, np.eye(2)),
            np.sqrt(0.01) * np.kron(Z, X),
            np.sqrt(0.01) * np.kron(Z, Y),
            np.sqrt(0.01) * np.kron(Z, Z),
        ),
    )
    cirq.testing.assert_consistent_channel(d)
    cirq.testing.assert_consistent_mixture(d)

    assert d.num_qubits() == 2
    cirq.testing.assert_has_diagram(
        cirq.Circuit(d(*cirq.LineQubit.range(2))),
        """
0: ───D(0.15)───
      │
1: ───#2────────
        """,
    )


def test_depolarizing_mixture() -> None:
    d = cirq.depolarize(0.3)
    assert_mixtures_equal(cirq.mixture(d), ((0.7, np.eye(2)), (0.1, X), (0.1, Y), (0.1, Z)))
    assert cirq.has_mixture(d)


def test_depolarizing_mixture_two_qubits() -> None:
    d = cirq.depolarize(0.15, n_qubits=2)
    assert_mixtures_equal(
        cirq.mixture(d),
        (
            (0.85, np.eye(4)),
            (0.01, np.kron(np.eye(2), X)),
            (0.01, np.kron(np.eye(2), Y)),
            (0.01, np.kron(np.eye(2), Z)),
            (0.01, np.kron(X, np.eye(2))),
            (0.01, np.kron(X, X)),
            (0.01, np.kron(X, Y)),
            (0.01, np.kron(X, Z)),
            (0.01, np.kron(Y, np.eye(2))),
            (0.01, np.kron(Y, X)),
            (0.01, np.kron(Y, Y)),
            (0.01, np.kron(Y, Z)),
            (0.01, np.kron(Z, np.eye(2))),
            (0.01, np.kron(Z, X)),
            (0.01, np.kron(Z, Y)),
            (0.01, np.kron(Z, Z)),
        ),
    )
    assert cirq.has_mixture(d)


def test_depolarizing_channel_repr() -> None:
    cirq.testing.assert_equivalent_repr(cirq.DepolarizingChannel(0.3))


def test_depolarizing_channel_repr_two_qubits() -> None:
    cirq.testing.assert_equivalent_repr(cirq.DepolarizingChannel(0.3, n_qubits=2))


def test_depolarizing_channel_str() -> None:
    assert str(cirq.depolarize(0.3)) == 'depolarize(p=0.3)'


def test_depolarizing_channel_str_two_qubits() -> None:
    assert str(cirq.depolarize(0.3, n_qubits=2)) == 'depolarize(p=0.3,n_qubits=2)'


def test_deprecated_on_each_for_depolarizing_channel_one_qubit() -> None:
    q0 = cirq.LineQubit.range(1)
    op = cirq.DepolarizingChannel(p=0.1, n_qubits=1)

    op.on_each(q0)
    op.on_each([q0])
    with pytest.raises(ValueError, match="Gate was called with type different than Qid"):
        op.on_each('bogus object')


def test_deprecated_on_each_for_depolarizing_channel_two_qubits() -> None:
    q0, q1, q2, q3, q4, q5 = cirq.LineQubit.range(6)
    op = cirq.DepolarizingChannel(p=0.1, n_qubits=2)

    op.on_each([(q0, q1)])
    op.on_each([(q0, q1), (q2, q3)])
    op.on_each(zip([q0, q2, q4], [q1, q3, q5]))
    op.on_each((q0, q1))
    op.on_each([q0, q1])
    with pytest.raises(ValueError, match='Inputs to multi-qubit gates must be Sequence'):
        op.on_each(q0, q1)
    with pytest.raises(ValueError, match='All values in sequence should be Qids'):
        op.on_each([('bogus object 0', 'bogus object 1')])
    with pytest.raises(ValueError, match='All values in sequence should be Qids'):
        op.on_each(['01'])
    with pytest.raises(ValueError, match='All values in sequence should be Qids'):
        op.on_each([(False, None)])


def test_depolarizing_channel_apply_two_qubits() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.DepolarizingChannel(p=0.1, n_qubits=2)
    op(q0, q1)


@pytest.mark.parametrize('n_qubits', [1, 2, 3])
def test_depolarizing_channel_apply_channel_consistency(n_qubits: int) -> None:
    max_mix_p = 1.0 - 1.0 / (4**n_qubits)
    for p in (0.0, 0.01, 0.3, max_mix_p, 1.0):
        cirq.testing.assert_has_consistent_apply_channel(cirq.depolarize(p, n_qubits=n_qubits))


@pytest.mark.parametrize(
    'total_qubits,axes', [(1, (0,)), (2, (0, 1)), (3, (0,)), (3, (2,)), (3, (0, 2)), (3, (2, 0))]
)
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
@pytest.mark.parametrize('non_contiguous', [False, True])
def test_depolarizing_channel_apply_channel_embedded(
    total_qubits: int, axes: tuple[int, ...], dtype: type[np.complexfloating], non_contiguous: bool
) -> None:
    n_qubits = len(axes)
    dim = 1 << total_qubits
    rho = cirq.testing.random_density_matrix(dim, random_state=0)
    rho_tensor = rho.reshape((2,) * (2 * total_qubits))
    right_axes = tuple(a + total_qubits for a in axes)
    max_mix_p = 1.0 - 1.0 / (4**n_qubits)
    atol = 1e-6 if dtype is np.complex64 else 1e-12
    for p in (0.0, 0.25, max_mix_p, 1.0):
        channel = cirq.depolarize(p, n_qubits=n_qubits)
        target = rho_tensor.astype(dtype, copy=True)
        if non_contiguous:
            # Exercise non-contiguous memory layout while keeping logical axis order.
            perm = list(reversed(range(target.ndim)))
            target = np.ascontiguousarray(target.transpose(perm)).transpose(perm)
        args = cirq.ApplyChannelArgs(
            target_tensor=target,
            out_buffer=np.full_like(target, np.nan),
            auxiliary_buffer0=np.full_like(target, np.nan),
            auxiliary_buffer1=np.full_like(target, np.nan),
            left_axes=axes,
            right_axes=right_axes,
        )
        actual = cirq.apply_channel(channel, args)
        assert actual is target
        assert actual.dtype == dtype
        expected = sum(
            cirq.targeted_conjugate_about(k.reshape((2,) * (2 * n_qubits)), rho_tensor, axes)
            for k in cirq.kraus(channel)
        )
        np.testing.assert_allclose(actual, expected, atol=atol)


def test_depolarizing_channel_apply_channel_complex64_trace_preservation() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    rng = np.random.default_rng(0)
    circuit = cirq.Circuit()
    for _ in range(1000):
        a, b = rng.uniform(0, 2 * np.pi, size=2)
        circuit.append(
            [
                cirq.rx(a).on(q0),
                cirq.ry(b).on(q1),
                cirq.depolarize(0.0022, n_qubits=2).on(q0, q1),
                cirq.depolarize(0.0022, n_qubits=2).on(q1, q2),
                cirq.depolarize(1e-10).on(q0),
            ]
        )
    sim = cirq.DensityMatrixSimulator(dtype=np.complex64)
    rho = sim.simulate(circuit, qubit_order=(q0, q1, q2)).final_density_matrix
    assert rho.dtype == np.complex64
    assert abs(np.trace(rho).real - 1.0) < 1e-5


def test_asymmetric_depolarizing_channel_apply_two_qubits() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.AsymmetricDepolarizingChannel(error_probabilities={'XX': 0.1})
    op(q0, q1)


def test_depolarizing_channel_eq() -> None:
    a = cirq.depolarize(p=0.0099999)
    b = cirq.depolarize(p=0.01)
    c = cirq.depolarize(0.0)

    assert cirq.approx_eq(a, b, atol=1e-2)
    assert not cirq.approx_eq(a, cirq.X)

    et = cirq.testing.EqualsTester()

    et.make_equality_group(lambda: c)
    et.add_equality_group(cirq.depolarize(0.1))
    et.add_equality_group(cirq.depolarize(0.9))
    et.add_equality_group(cirq.depolarize(1.0))
    et.add_equality_group(cirq.depolarize(1.0, n_qubits=2))


def test_depolarizing_channel_invalid_probability() -> None:
    with pytest.raises(ValueError, match=re.escape('p(I) was greater than 1.')):
        cirq.depolarize(-0.1)
    with pytest.raises(ValueError, match=re.escape('p(I) was less than 0.')):
        cirq.depolarize(1.1)


def test_depolarizing_channel_text_diagram() -> None:
    d = cirq.depolarize(0.1234567)
    assert cirq.circuit_diagram_info(d, args=round_to_6_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('D(0.123457)',)
    )
    assert cirq.circuit_diagram_info(d, args=round_to_2_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('D(0.12)',)
    )
    assert cirq.circuit_diagram_info(d, args=no_precision) == cirq.CircuitDiagramInfo(
        wire_symbols=('D(0.1234567)',)
    )


def test_depolarizing_channel_text_diagram_two_qubits() -> None:
    d = cirq.depolarize(0.1234567, n_qubits=2)
    assert cirq.circuit_diagram_info(d, args=round_to_6_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('D(0.123457)', '#2')
    )
    assert cirq.circuit_diagram_info(d, args=round_to_2_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('D(0.12)', '#2')
    )
    assert cirq.circuit_diagram_info(d, args=no_precision) == cirq.CircuitDiagramInfo(
        wire_symbols=('D(0.1234567)', '#2')
    )


def test_generalized_amplitude_damping_channel() -> None:
    d = cirq.generalized_amplitude_damp(0.1, 0.3)
    np.testing.assert_almost_equal(
        cirq.kraus(d),
        (
            np.sqrt(0.1) * np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - 0.3)]]),
            np.sqrt(0.1) * np.array([[0.0, np.sqrt(0.3)], [0.0, 0.0]]),
            np.sqrt(0.9) * np.array([[np.sqrt(1.0 - 0.3), 0.0], [0.0, 1.0]]),
            np.sqrt(0.9) * np.array([[0.0, 0.0], [np.sqrt(0.3), 0.0]]),
        ),
    )
    cirq.testing.assert_consistent_channel(d)
    assert not cirq.has_mixture(d)


def test_generalized_amplitude_damping_repr() -> None:
    cirq.testing.assert_equivalent_repr(cirq.GeneralizedAmplitudeDampingChannel(0.1, 0.3))


def test_generalized_amplitude_damping_str() -> None:
    assert (
        str(cirq.generalized_amplitude_damp(0.1, 0.3))
        == 'generalized_amplitude_damp(p=0.1,gamma=0.3)'
    )


def test_generalized_amplitude_damping_channel_eq() -> None:
    a = cirq.generalized_amplitude_damp(0.0099999, 0.01)
    b = cirq.generalized_amplitude_damp(0.01, 0.0099999)

    assert cirq.approx_eq(a, b, atol=1e-2)
    assert not cirq.approx_eq(a, cirq.X)

    et = cirq.testing.EqualsTester()
    c = cirq.generalized_amplitude_damp(0.0, 0.0)
    et.make_equality_group(lambda: c)
    et.add_equality_group(cirq.generalized_amplitude_damp(0.1, 0.0))
    et.add_equality_group(cirq.generalized_amplitude_damp(0.0, 0.1))
    et.add_equality_group(cirq.generalized_amplitude_damp(0.6, 0.4))
    et.add_equality_group(cirq.generalized_amplitude_damp(0.8, 0.2))


@pytest.mark.parametrize('p, gamma', ((-0.1, 0.0), (0.0, -0.1), (0.1, -0.1), (-0.1, 0.1)))
def test_generalized_amplitude_damping_channel_negative_probability(p, gamma) -> None:
    with pytest.raises(ValueError, match='was less than 0'):
        cirq.generalized_amplitude_damp(p, gamma)


@pytest.mark.parametrize('p,gamma', ((1.1, 0.0), (0.0, 1.1), (1.1, 1.1)))
def test_generalized_amplitude_damping_channel_bigly_probability(p, gamma) -> None:
    with pytest.raises(ValueError, match='was greater than 1'):
        cirq.generalized_amplitude_damp(p, gamma)


def test_generalized_amplitude_damping_channel_text_diagram() -> None:
    a = cirq.generalized_amplitude_damp(0.1, 0.39558391)
    assert cirq.circuit_diagram_info(a, args=round_to_6_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('GAD(0.1,0.395584)',)
    )
    assert cirq.circuit_diagram_info(a, args=round_to_2_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('GAD(0.1,0.4)',)
    )
    assert cirq.circuit_diagram_info(a, args=no_precision) == cirq.CircuitDiagramInfo(
        wire_symbols=('GAD(0.1,0.39558391)',)
    )


def test_amplitude_damping_channel() -> None:
    d = cirq.amplitude_damp(0.3)
    np.testing.assert_almost_equal(
        cirq.kraus(d),
        (
            np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - 0.3)]]),
            np.array([[0.0, np.sqrt(0.3)], [0.0, 0.0]]),
        ),
    )
    cirq.testing.assert_consistent_channel(d)
    assert not cirq.has_mixture(d)


@pytest.mark.parametrize('gamma', [0.0, 0.1, 0.5, 0.9, 1.0])
def test_amplitude_damp_consistency(gamma: float) -> None:
    cirq.testing.assert_has_consistent_apply_channel(cirq.amplitude_damp(gamma))


@pytest.mark.parametrize('gamma', [0.0, 0.1, 0.5, 0.9, 1.0])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
@pytest.mark.parametrize('qubit_axis', [0, 1])
def test_amplitude_damping_apply_channel_dtype(gamma: float, dtype, qubit_axis: int) -> None:
    channel = cirq.amplitude_damp(gamma)
    rng = np.random.default_rng(0)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    rho = np.outer(state, state.conj())
    rho = (rho / np.trace(rho)).astype(dtype)
    target = rho.reshape(2, 2, 2, 2).copy()

    args = cirq.ApplyChannelArgs(
        target_tensor=target,
        out_buffer=np.full_like(target, np.nan),
        auxiliary_buffer0=np.full_like(target, np.nan),
        auxiliary_buffer1=np.full_like(target, np.nan),
        left_axes=[qubit_axis],
        right_axes=[qubit_axis + 2],
    )
    actual = channel._apply_channel_(args)
    assert actual is target
    actual = actual.reshape(4, 4)
    if qubit_axis == 0:
        kraus_ops = [np.kron(k, np.eye(2)) for k in cirq.kraus(channel)]
    else:
        kraus_ops = [np.kron(np.eye(2), k) for k in cirq.kraus(channel)]
    expected = sum(k @ rho @ k.conj().T for k in kraus_ops)

    np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert actual.dtype == dtype


@pytest.mark.parametrize('gamma', [0.0, 0.0008, 0.01, 0.1, 0.5, 0.7, 0.9, 1.0])
def test_amplitude_damping_apply_channel_trace_preservation(gamma: float) -> None:
    channel = cirq.amplitude_damp(gamma)
    rng = np.random.default_rng(0)
    state = rng.normal(size=2) + 1j * rng.normal(size=2)
    rho = np.outer(state, state.conj())
    target = (rho / np.trace(rho)).astype(np.complex64)
    args = cirq.ApplyChannelArgs(
        target_tensor=target,
        out_buffer=np.full_like(target, np.nan),
        auxiliary_buffer0=np.full_like(target, np.nan),
        auxiliary_buffer1=np.full_like(target, np.nan),
        left_axes=[0],
        right_axes=[1],
    )
    for _ in range(1000):
        result = channel._apply_channel_(args)
    assert result is target
    assert abs(np.trace(target).real - 1.0) < 1e-5


@pytest.mark.parametrize('gamma', [0.3, 1.0])
def test_amplitude_damping_apply_channel_non_contiguous(gamma: float) -> None:
    channel = cirq.amplitude_damp(gamma)
    rng = np.random.default_rng(0)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    rho = np.outer(state, state.conj())
    rho = (rho / np.trace(rho)).astype(np.complex64)
    base = rho.reshape(2, 2, 2, 2)
    target = np.ascontiguousarray(base.transpose(3, 2, 1, 0)).transpose(3, 2, 1, 0)
    assert not target.flags.c_contiguous

    args = cirq.ApplyChannelArgs(
        target_tensor=target,
        out_buffer=np.full_like(target, np.nan),
        auxiliary_buffer0=np.full_like(target, np.nan),
        auxiliary_buffer1=np.full_like(target, np.nan),
        left_axes=[1],
        right_axes=[3],
    )
    actual = channel._apply_channel_(args)
    assert actual is target
    kraus_ops = [np.kron(np.eye(2), k) for k in cirq.kraus(channel)]
    expected = sum(k @ rho @ k.conj().T for k in kraus_ops)

    np.testing.assert_allclose(actual.reshape(4, 4), expected, atol=1e-6)


def test_amplitude_damping_channel_repr() -> None:
    cirq.testing.assert_equivalent_repr(cirq.AmplitudeDampingChannel(0.3))


def test_amplitude_damping_channel_str() -> None:
    assert str(cirq.amplitude_damp(0.3)) == 'amplitude_damp(gamma=0.3)'


def test_amplitude_damping_channel_eq() -> None:
    a = cirq.amplitude_damp(0.0099999)
    b = cirq.amplitude_damp(0.01)
    c = cirq.amplitude_damp(0.0)

    assert cirq.approx_eq(a, b, atol=1e-2)
    assert not cirq.approx_eq(a, cirq.X)

    et = cirq.testing.EqualsTester()
    et.make_equality_group(lambda: c)
    et.add_equality_group(cirq.amplitude_damp(0.1))
    et.add_equality_group(cirq.amplitude_damp(0.4))
    et.add_equality_group(cirq.amplitude_damp(0.6))
    et.add_equality_group(cirq.amplitude_damp(0.8))


def test_amplitude_damping_channel_invalid_probability() -> None:
    with pytest.raises(ValueError, match='was less than 0'):
        cirq.amplitude_damp(-0.1)
    with pytest.raises(ValueError, match='was greater than 1'):
        cirq.amplitude_damp(1.1)


def test_amplitude_damping_channel_text_diagram() -> None:
    ad = cirq.amplitude_damp(0.38059322)
    assert cirq.circuit_diagram_info(ad, args=round_to_6_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('AD(0.380593)',)
    )
    assert cirq.circuit_diagram_info(ad, args=round_to_2_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('AD(0.38)',)
    )
    assert cirq.circuit_diagram_info(ad, args=no_precision) == cirq.CircuitDiagramInfo(
        wire_symbols=('AD(0.38059322)',)
    )


def test_reset_channel() -> None:
    r = cirq.reset(cirq.LineQubit(0))
    np.testing.assert_almost_equal(
        cirq.kraus(r), (np.array([[1.0, 0.0], [0.0, 0]]), np.array([[0.0, 1.0], [0.0, 0.0]]))
    )
    cirq.testing.assert_consistent_channel(r)
    assert not cirq.has_mixture(r)

    assert cirq.num_qubits(r) == 1
    assert cirq.qid_shape(r) == (2,)

    r = cirq.reset(cirq.LineQid(0, dimension=3))
    np.testing.assert_almost_equal(
        cirq.kraus(r),
        (
            np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]]),
            np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]]),
            np.array([[0, 0, 1], [0, 0, 0], [0, 0, 0]]),
        ),
    )  # yapf: disable
    cirq.testing.assert_consistent_channel(r)
    assert not cirq.has_mixture(r)
    assert cirq.qid_shape(r) == (3,)


def test_reset_channel_equality() -> None:
    assert cirq.reset(cirq.LineQubit(0)).gate == cirq.ResetChannel()
    assert cirq.reset(cirq.LineQid(0, 3)).gate == cirq.ResetChannel(3)


def test_reset_channel_repr() -> None:
    cirq.testing.assert_equivalent_repr(cirq.ResetChannel())
    cirq.testing.assert_equivalent_repr(cirq.ResetChannel(3))


def test_reset_channel_str() -> None:
    assert str(cirq.ResetChannel()) == 'reset'
    assert str(cirq.ResetChannel(3)) == 'reset'


def test_reset_channel_text_diagram() -> None:
    assert cirq.circuit_diagram_info(cirq.ResetChannel()) == cirq.CircuitDiagramInfo(
        wire_symbols=('R',)
    )
    assert cirq.circuit_diagram_info(cirq.ResetChannel(3)) == cirq.CircuitDiagramInfo(
        wire_symbols=('R',)
    )


def test_reset_act_on() -> None:
    with pytest.raises(TypeError, match="Failed to act"):
        cirq.act_on(cirq.ResetChannel(), ExampleSimulationState(), qubits=())

    args = cirq.StateVectorSimulationState(
        available_buffer=np.empty(shape=(2, 2, 2, 2, 2), dtype=np.complex64),
        qubits=cirq.LineQubit.range(5),
        prng=np.random.default_rng(),
        initial_state=cirq.one_hot(
            index=(1, 1, 1, 1, 1), shape=(2, 2, 2, 2, 2), dtype=np.complex64
        ),
        dtype=np.complex64,
    )

    cirq.act_on(cirq.ResetChannel(), args, [cirq.LineQubit(1)])
    assert args.log_of_measurement_results == {}
    np.testing.assert_allclose(
        args.target_tensor,
        cirq.one_hot(index=(1, 0, 1, 1, 1), shape=(2, 2, 2, 2, 2), dtype=np.complex64),
    )

    cirq.act_on(cirq.ResetChannel(), args, [cirq.LineQubit(1)])
    assert args.log_of_measurement_results == {}
    np.testing.assert_allclose(
        args.target_tensor,
        cirq.one_hot(index=(1, 0, 1, 1, 1), shape=(2, 2, 2, 2, 2), dtype=np.complex64),
    )


def test_reset_each() -> None:
    qubits = cirq.LineQubit.range(8)
    for n in range(len(qubits) + 1):
        ops = cirq.reset_each(*qubits[:n])
        assert len(ops) == n
        for i, op in enumerate(ops):
            assert isinstance(op.gate, cirq.ResetChannel)
            assert op.qubits == (qubits[i],)


def test_reset_consistency() -> None:
    two_d_chan = cirq.ResetChannel()
    cirq.testing.assert_has_consistent_apply_channel(two_d_chan)
    three_d_chan = cirq.ResetChannel(dimension=3)
    cirq.testing.assert_has_consistent_apply_channel(three_d_chan)


def test_phase_damping_channel() -> None:
    d = cirq.phase_damp(0.3)
    np.testing.assert_almost_equal(
        cirq.kraus(d),
        (
            np.array([[1.0, 0.0], [0.0, np.sqrt(1 - 0.3)]]),
            np.array([[0.0, 0.0], [0.0, np.sqrt(0.3)]]),
        ),
    )
    cirq.testing.assert_consistent_channel(d)
    cirq.testing.assert_consistent_mixture(d)


@pytest.mark.parametrize('gamma, p', [(0.75, 0.25), (0.36, 0.1)])
def test_phase_damping_mixture(gamma, p) -> None:
    d = cirq.phase_damp(gamma)
    assert cirq.has_mixture(d)
    assert_mixtures_equal(cirq.mixture(d), ((1 - p, np.eye(2)), (p, Z)))


def test_phase_damping_mixture_small_gamma() -> None:
    (_, _), (p, _) = cirq.mixture(cirq.phase_damp(1e-15))
    np.testing.assert_allclose(p, 2.5e-16, rtol=1e-6)


@pytest.mark.parametrize('gamma', [0.0, 0.1, 0.5, 0.9, 1.0])
def test_phase_damping_mixture_matches_kraus(gamma: float) -> None:
    d = cirq.phase_damp(gamma)
    mixture_kraus = [np.sqrt(p) * u for p, u in cirq.mixture(d)]
    np.testing.assert_allclose(cirq.kraus_to_choi(cirq.kraus(d)), cirq.kraus_to_choi(mixture_kraus))


def test_phase_damping_channel_repr() -> None:
    cirq.testing.assert_equivalent_repr(cirq.PhaseDampingChannel(0.3))


def test_phase_damping_channel_str() -> None:
    assert str(cirq.phase_damp(0.3)) == 'phase_damp(gamma=0.3)'


def test_phase_damping_channel_eq() -> None:
    a = cirq.phase_damp(0.0099999)
    b = cirq.phase_damp(0.01)
    c = cirq.phase_damp(0.0)

    assert cirq.approx_eq(a, b, atol=1e-2)
    assert not cirq.approx_eq(a, cirq.X)

    et = cirq.testing.EqualsTester()
    et.make_equality_group(lambda: c)
    et.add_equality_group(cirq.phase_damp(0.1))
    et.add_equality_group(cirq.phase_damp(0.4))
    et.add_equality_group(cirq.phase_damp(0.6))
    et.add_equality_group(cirq.phase_damp(0.8))


def test_phase_damping_channel_invalid_probability() -> None:
    with pytest.raises(ValueError, match='was less than 0'):
        cirq.phase_damp(-0.1)
    with pytest.raises(ValueError, match='was greater than 1'):
        cirq.phase_damp(1.1)


def test_phase_damping_channel_text_diagram() -> None:
    pd = cirq.phase_damp(0.1000009)
    assert cirq.circuit_diagram_info(pd, args=round_to_6_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('PD(0.100001)',)
    )
    assert cirq.circuit_diagram_info(pd, args=round_to_2_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('PD(0.1)',)
    )
    assert cirq.circuit_diagram_info(pd, args=no_precision) == cirq.CircuitDiagramInfo(
        wire_symbols=('PD(0.1000009)',)
    )


@pytest.mark.parametrize('gamma', [0.0, 0.001, 0.5, 0.9, 1.0])
def test_phase_damp_consistency(gamma: float) -> None:
    cirq.testing.assert_has_consistent_apply_channel(cirq.PhaseDampingChannel(gamma=gamma))


@pytest.mark.parametrize('total_qubits,axis', [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
@pytest.mark.parametrize('non_contiguous', [False, True])
def test_phase_damp_apply_channel_embedded(
    total_qubits: int, axis: int, dtype: type[np.complexfloating], non_contiguous: bool
) -> None:
    dim = 1 << total_qubits
    rho = cirq.testing.random_density_matrix(dim, random_state=1)
    rho_tensor = rho.reshape((2,) * (2 * total_qubits))
    atol = 1e-6 if dtype is np.complex64 else 1e-12
    for gamma in (0.0, 0.001, 0.3, 1.0):
        channel = cirq.phase_damp(gamma)
        target = rho_tensor.astype(dtype, copy=True)
        if non_contiguous:
            # Exercise non-contiguous memory layout while keeping logical axis order.
            perm = list(reversed(range(target.ndim)))
            target = np.ascontiguousarray(target.transpose(perm)).transpose(perm)
        args = cirq.ApplyChannelArgs(
            target_tensor=target,
            out_buffer=np.full_like(target, np.nan),
            auxiliary_buffer0=np.full_like(target, np.nan),
            auxiliary_buffer1=np.full_like(target, np.nan),
            left_axes=(axis,),
            right_axes=(axis + total_qubits,),
        )
        actual = cirq.apply_channel(channel, args)
        assert actual is target
        assert actual.dtype == dtype
        expected = sum(
            cirq.targeted_conjugate_about(k.reshape((2, 2)), rho_tensor, (axis,))
            for k in cirq.kraus(channel)
        )
        np.testing.assert_allclose(actual, expected, atol=atol)


def test_phase_flip_channel() -> None:
    d = cirq.phase_flip(0.3)
    np.testing.assert_almost_equal(
        cirq.kraus(d), (np.sqrt(1.0 - 0.3) * np.eye(2), np.sqrt(0.3) * Z)
    )
    cirq.testing.assert_consistent_channel(d)
    cirq.testing.assert_consistent_mixture(d)


def test_phase_flip_mixture() -> None:
    d = cirq.phase_flip(0.3)
    assert_mixtures_equal(cirq.mixture(d), ((0.7, np.eye(2)), (0.3, Z)))
    assert cirq.has_mixture(d)


def test_phase_flip_overload() -> None:
    d = cirq.phase_flip()
    d2 = cirq.phase_flip(0.3)
    assert str(d) == 'Z'
    assert str(d2) == 'phase_flip(p=0.3)'


def test_phase_flip_channel_repr() -> None:
    cirq.testing.assert_equivalent_repr(cirq.PhaseFlipChannel(0.3))


def test_phase_flip_channel_str() -> None:
    assert str(cirq.phase_flip(0.3)) == 'phase_flip(p=0.3)'


def test_phase_flip_channel_eq() -> None:
    a = cirq.phase_flip(0.0099999)
    b = cirq.phase_flip(0.01)
    c = cirq.phase_flip(0.0)

    assert cirq.approx_eq(a, b, atol=1e-2)
    assert not cirq.approx_eq(a, cirq.X)

    et = cirq.testing.EqualsTester()
    et.make_equality_group(lambda: c)
    et.add_equality_group(cirq.phase_flip(0.1))
    et.add_equality_group(cirq.phase_flip(0.4))
    et.add_equality_group(cirq.phase_flip(0.6))
    et.add_equality_group(cirq.phase_flip(0.8))


def test_phase_flip_channel_invalid_probability() -> None:
    with pytest.raises(ValueError, match='was less than 0'):
        cirq.phase_flip(-0.1)
    with pytest.raises(ValueError, match='was greater than 1'):
        cirq.phase_flip(1.1)


def test_phase_flip_channel_text_diagram() -> None:
    pf = cirq.phase_flip(0.987654)
    assert cirq.circuit_diagram_info(pf, args=round_to_6_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('PF(0.987654)',)
    )
    assert cirq.circuit_diagram_info(pf, args=round_to_2_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('PF(0.99)',)
    )
    assert cirq.circuit_diagram_info(pf, no_precision) == cirq.CircuitDiagramInfo(
        wire_symbols=('PF(0.987654)',)
    )


def test_bit_flip_channel() -> None:
    d = cirq.bit_flip(0.3)
    np.testing.assert_almost_equal(
        cirq.kraus(d), (np.sqrt(1.0 - 0.3) * np.eye(2), np.sqrt(0.3) * X)
    )
    cirq.testing.assert_consistent_channel(d)
    cirq.testing.assert_consistent_mixture(d)


def test_bit_flip_mixture() -> None:
    d = cirq.bit_flip(0.3)
    assert_mixtures_equal(cirq.mixture(d), ((0.7, np.eye(2)), (0.3, X)))
    assert cirq.has_mixture(d)


def test_bit_flip_overload() -> None:
    d = cirq.bit_flip()
    d2 = cirq.bit_flip(0.3)
    assert str(d) == 'X'
    assert str(d2) == 'bit_flip(p=0.3)'


def test_bit_flip_channel_repr() -> None:
    cirq.testing.assert_equivalent_repr(cirq.BitFlipChannel(0.3))


def test_bit_flip_channel_str() -> None:
    assert str(cirq.bit_flip(0.3)) == 'bit_flip(p=0.3)'


def test_bit_flip_channel_eq() -> None:
    a = cirq.bit_flip(0.0099999)
    b = cirq.bit_flip(0.01)
    c = cirq.bit_flip(0.0)

    assert cirq.approx_eq(a, b, atol=1e-2)
    assert not cirq.approx_eq(a, cirq.X)

    et = cirq.testing.EqualsTester()
    et.make_equality_group(lambda: c)
    et.add_equality_group(cirq.bit_flip(0.1))
    et.add_equality_group(cirq.bit_flip(0.4))
    et.add_equality_group(cirq.bit_flip(0.6))
    et.add_equality_group(cirq.bit_flip(0.8))


def test_bit_flip_channel_invalid_probability() -> None:
    with pytest.raises(ValueError, match='was less than 0'):
        cirq.bit_flip(-0.1)
    with pytest.raises(ValueError, match='was greater than 1'):
        cirq.bit_flip(1.1)


def test_bit_flip_channel_text_diagram() -> None:
    bf = cirq.bit_flip(0.1234567)
    assert cirq.circuit_diagram_info(bf, args=round_to_6_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('BF(0.123457)',)
    )
    assert cirq.circuit_diagram_info(bf, args=round_to_2_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('BF(0.12)',)
    )
    assert cirq.circuit_diagram_info(bf, args=no_precision) == cirq.CircuitDiagramInfo(
        wire_symbols=('BF(0.1234567)',)
    )


def test_stabilizer_supports_depolarize() -> None:
    with pytest.raises(TypeError, match="act_on"):
        for _ in range(100):
            cirq.act_on(cirq.depolarize(3 / 4), ExampleSimulationState(), qubits=())

    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.depolarize(3 / 4).on(q), cirq.measure(q, key='m'))
    m = np.sum(cirq.StabilizerSampler().sample(c, repetitions=100)['m'])
    assert 5 < m < 95


def test_default_asymmetric_depolarizing_channel() -> None:
    d = cirq.asymmetric_depolarize()
    assert d.p_i == 1.0
    assert d.p_x == 0.0
    assert d.p_y == 0.0
    assert d.p_z == 0.0
    assert d.num_qubits() == 1


def test_bad_error_probabilities_gate() -> None:
    with pytest.raises(ValueError, match='AB is not made solely of I, X, Y, Z.'):
        cirq.asymmetric_depolarize(error_probabilities={'AB': 1.0})
    with pytest.raises(ValueError, match='Y must have 2 Pauli gates.'):
        cirq.asymmetric_depolarize(error_probabilities={'IX': 0.8, 'Y': 0.2})


def test_bad_probs() -> None:
    with pytest.raises(ValueError, match=re.escape('p(X) was greater than 1.')):
        cirq.asymmetric_depolarize(error_probabilities={'X': 1.1, 'Y': -0.1})
    with pytest.raises(ValueError, match=re.escape('Probabilities do not add up to 1')):
        cirq.asymmetric_depolarize(error_probabilities={'X': 0.7, 'Y': 0.6})


def test_missing_prob_mass() -> None:
    with pytest.raises(ValueError, match='Probabilities do not add up to 1'):
        cirq.asymmetric_depolarize(error_probabilities={'X': 0.1, 'I': 0.2})
    d = cirq.asymmetric_depolarize(error_probabilities={'X': 0.1})
    np.testing.assert_almost_equal(d.error_probabilities['I'], 0.9)


def test_multi_asymmetric_depolarizing_channel() -> None:
    d = cirq.asymmetric_depolarize(error_probabilities={'II': 0.8, 'XX': 0.2})
    np.testing.assert_almost_equal(
        cirq.kraus(d), (np.sqrt(0.8) * np.eye(4), np.sqrt(0.2) * np.kron(X, X))
    )
    cirq.testing.assert_consistent_channel(d)
    cirq.testing.assert_consistent_mixture(d)
    np.testing.assert_equal(d._num_qubits_(), 2)

    with pytest.raises(ValueError, match="num_qubits should be 1"):
        assert d.p_i == 1.0
    with pytest.raises(ValueError, match="num_qubits should be 1"):
        assert d.p_x == 0.0
    with pytest.raises(ValueError, match="num_qubits should be 1"):
        assert d.p_y == 0.0
    with pytest.raises(ValueError, match="num_qubits should be 1"):
        assert d.p_z == 0.0


def test_multi_asymmetric_depolarizing_mixture() -> None:
    d = cirq.asymmetric_depolarize(error_probabilities={'II': 0.8, 'XX': 0.2})
    assert_mixtures_equal(cirq.mixture(d), ((0.8, np.eye(4)), (0.2, np.kron(X, X))))
    assert cirq.has_mixture(d)
    np.testing.assert_equal(d._num_qubits_(), 2)


def test_multi_asymmetric_depolarizing_channel_repr() -> None:
    cirq.testing.assert_equivalent_repr(
        cirq.AsymmetricDepolarizingChannel(error_probabilities={'II': 0.8, 'XX': 0.2})
    )


def test_multi_asymmetric_depolarizing_eq() -> None:
    a = cirq.asymmetric_depolarize(error_probabilities={'I': 0.8, 'X': 0.2})
    b = cirq.asymmetric_depolarize(error_probabilities={'II': 0.8, 'XX': 0.2})

    assert not cirq.approx_eq(a, b)

    a = cirq.asymmetric_depolarize(error_probabilities={'II': 0.8, 'XX': 0.2})
    b = cirq.asymmetric_depolarize(error_probabilities={'II': 2 / 3, 'XX': 1 / 3})

    assert not cirq.approx_eq(a, b)

    a = cirq.asymmetric_depolarize(error_probabilities={'II': 2 / 3, 'ZZ': 1 / 3})
    b = cirq.asymmetric_depolarize(error_probabilities={'II': 2 / 3, 'XX': 1 / 3})

    assert not cirq.approx_eq(a, b)

    a = cirq.asymmetric_depolarize(0.1, 0.2)
    b = cirq.asymmetric_depolarize(error_probabilities={'II': 2 / 3, 'XX': 1 / 3})

    assert not cirq.approx_eq(a, b)

    a = cirq.asymmetric_depolarize(error_probabilities={'II': 0.667, 'XX': 0.333})
    b = cirq.asymmetric_depolarize(error_probabilities={'II': 2 / 3, 'XX': 1 / 3})

    assert cirq.approx_eq(a, b, atol=1e-3)

    a = cirq.asymmetric_depolarize(error_probabilities={'II': 0.667, 'XX': 0.333})
    b = cirq.asymmetric_depolarize(error_probabilities={'XX': 1 / 3, 'II': 2 / 3})

    assert cirq.approx_eq(a, b, atol=1e-3)

    assert not cirq.approx_eq(a, cirq.X)


def test_multi_asymmetric_depolarizing_channel_str() -> None:
    assert str(cirq.asymmetric_depolarize(error_probabilities={'II': 0.8, 'XX': 0.2})) == (
        "asymmetric_depolarize(error_probabilities={'II': 0.8, 'XX': 0.2})"
    )


def test_multi_asymmetric_depolarizing_channel_text_diagram() -> None:
    a = cirq.asymmetric_depolarize(error_probabilities={'II': 2 / 3, 'XX': 1 / 3})
    assert cirq.circuit_diagram_info(a, args=no_precision) == cirq.CircuitDiagramInfo(
        wire_symbols=('A(II:0.6666666666666666, XX:0.3333333333333333)', '(1)')
    )
    assert cirq.circuit_diagram_info(a, args=round_to_6_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('A(II:0.666667, XX:0.333333)', '(1)')
    )
    assert cirq.circuit_diagram_info(a, args=round_to_2_prec) == cirq.CircuitDiagramInfo(
        wire_symbols=('A(II:0.67, XX:0.33)', '(1)')
    )
    assert cirq.circuit_diagram_info(a, args=no_precision) == cirq.CircuitDiagramInfo(
        wire_symbols=('A(II:0.6666666666666666, XX:0.3333333333333333)', '(1)')
    )


def test_reset_stabilizer() -> None:
    assert cirq.has_stabilizer_effect(cirq.reset(cirq.LineQubit(0)))
