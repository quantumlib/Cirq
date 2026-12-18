# Copyright 2019 The Cirq Developers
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

import dataclasses
from collections import OrderedDict
from collections.abc import Hashable, Iterable, Sequence
from typing import cast

import numpy as np

import cirq
from cirq_google.api import v2
from cirq_google.api.v2 import result_pb2


@dataclasses.dataclass
class MeasureInfo:
    """Extra info about a single measurement within a circuit.

    Attributes:
        key: String identifying this measurement.
        qubits: List of measured qubits, in order.
        instances: The number of times a given key occurs in a circuit.
        invert_mask: a list of Booleans describing whether the results should
            be flipped for each of the qubits in the qubits field.
        tags: Tags applied to this measurement gate.
    """

    key: str
    qubits: list[cirq.GridQubit]
    instances: int
    invert_mask: list[bool]
    tags: list[Hashable]


def find_measurements(program: cirq.AbstractCircuit) -> list[MeasureInfo]:
    """Find measurements in the given program (circuit).

    Returns:
        List of Measurement objects with named measurements in this program.

    Raises:
        NotImplementedError: If the program is of a type that is not recognized.
        ValueError: If there is a duplicate measurement key.
    """
    if not isinstance(program, cirq.AbstractCircuit):
        raise NotImplementedError(f'Unrecognized program type: {type(program)}')

    measurements: dict[str, MeasureInfo] = {}
    for moment in program:
        for op in moment:
            if isinstance(op.gate, cirq.MeasurementGate):
                m = MeasureInfo(
                    key=op.gate.key,
                    qubits=_grid_qubits(op),
                    instances=1,
                    invert_mask=list(op.gate.full_invert_mask()),
                    tags=list(op.tags),
                )
                prev_m = measurements.get(m.key)
                if prev_m is None:
                    measurements[m.key] = m
                else:
                    if (
                        m.qubits != prev_m.qubits
                        or m.invert_mask != prev_m.invert_mask
                        or m.tags != prev_m.tags
                    ):
                        raise ValueError(f"Incompatible repeated keys: {m}, {prev_m}")
                    prev_m.instances += 1
    return list(measurements.values())


def _grid_qubits(op: cirq.Operation) -> list[cirq.GridQubit]:
    if not all(isinstance(q, cirq.GridQubit) for q in op.qubits):
        raise ValueError(f'Expected GridQubits: {op.qubits}')
    return cast(list[cirq.GridQubit], list(op.qubits))


def pack_bits(bits: np.ndarray) -> bytes:
    """Pack bits given as a NumPy array of bools into bytes."""
    # Pad length to multiple of 8 if needed.
    pad = -len(bits) % 8
    if pad:
        bits = np.pad(bits, (0, pad), 'constant')

    # Pack in little-endian bit order.
    bits = bits.reshape((-1, 8))[:, ::-1]
    byte_arr = np.packbits(bits, axis=1).reshape(-1)

    return byte_arr.tobytes()


def unpack_bits(data: bytes, repetitions: int) -> np.ndarray:
    """Unpack bits from a byte array into NumPy array of bools."""
    byte_arr = np.frombuffer(data, dtype='uint8').reshape((len(data), 1))
    bits = np.unpackbits(byte_arr, axis=1)[:, ::-1].reshape(-1).astype(bool)
    return bits[:repetitions]


def results_to_proto(
    trial_sweeps: Iterable[Iterable[cirq.Result]],
    measurements: list[MeasureInfo],
    *,
    out: result_pb2.Result | None = None,
    omit_params: bool = False,
) -> result_pb2.Result:
    """Converts trial results from multiple sweeps to v2 Protobuf message.

    Args:
        trial_sweeps: Iterable over sweeps and then over trial results within
            each sweep.
        measurements: List of info about measurements in the program.
        out: Optional message to populate. If not given, create a new message.
        omit_params: If true, omit `ParameterDict.assignments` from each
            `ParameterizedResult` and set `out.params_omitted = True` to reduce
            response payload size and speed up overall execution.

    Raises:
        ValueError: If the number of repetitions in trial results were not all the same.
    """
    if out is None:
        out = result_pb2.Result()
    if omit_params:
        out.params_omitted = True
    for trial_sweep in trial_sweeps:
        sweep_result = out.sweep_results.add()
        for i, trial_result in enumerate(trial_sweep):
            if i == 0:
                sweep_result.repetitions = trial_result.repetitions
            elif trial_result.repetitions != sweep_result.repetitions:
                raise ValueError('Different numbers of repetitions in one sweep.')
            reps = sweep_result.repetitions
            pr = sweep_result.parameterized_results.add()
            if not omit_params:
                pr.params.assignments.update(trial_result.params.param_dict)
            for m in measurements:
                mr = pr.measurement_results.add()
                mr.key = m.key
                mr.instances = m.instances
                m_data = trial_result.records[m.key]
                for i, qubit in enumerate(m.qubits):
                    qmr = mr.qubit_measurement_results.add()
                    qmr.qubit.id = v2.qubit_to_proto_id(qubit)
                    qmr.results = pack_bits(m_data[:, :, i].reshape(reps * m.instances))
    return out


def results_from_proto(
    msg: result_pb2.Result,
    measurements: list[MeasureInfo] | None = None,
    sweeps: Sequence[cirq.Sweep] | None = None,
) -> Sequence[Sequence[cirq.Result]]:
    """Converts a v2 result proto into List of list of trial results.

    Args:
        msg: v2 Result message to convert.
        measurements: List of info about expected measurements in the program.
            This may be used for custom ordering of the result. If no
            measurement config is provided, then all results will be returned
            in the order specified within the result.
        sweeps: Optional sequence of sweeps corresponding to `msg.sweep_results`.
            Used to populate `Result.params` when
            `ParameterizedResult.params.assignments` is empty (for example, when
            omitted via `omit_result_params`). Non-empty
            `ParameterizedResult.params.assignments` always take precedence. If
            `len(sweeps) == 1` and `len(msg.sweep_results) > 1`, the single sweep
            is broadcast across all sweep results; otherwise `len(sweeps)` must
            equal `len(msg.sweep_results)` and each sweep's length must match
            its `SweepResult.parameterized_results`.

    Returns:
        A list containing a list of trial results for each sweep.

    Raises:
        ValueError: If `sweeps` is provided and its length does not match
            `msg.sweep_results` (other than 1-to-N broadcasting), if a sweep's
            length does not match `SweepResult.parameterized_results`, or if a
            qubit already exists in the measurement results.
    """

    measure_map = {m.key: m for m in measurements} if measurements else None
    sweep_list: Sequence[cirq.Sweep | None]
    if sweeps is not None:
        if len(sweeps) == 1 and len(msg.sweep_results) > 1:
            sweep_list = list(sweeps) * len(msg.sweep_results)
        elif len(sweeps) == len(msg.sweep_results):
            sweep_list = sweeps
        else:
            raise ValueError(
                f'Number of sweeps ({len(sweeps)}) does not match number of '
                f'sweep_results ({len(msg.sweep_results)}).'
            )
    else:
        sweep_list = [None] * len(msg.sweep_results)
    return [
        _trial_sweep_from_proto(sweep_result, measure_map, sweep)
        for sweep_result, sweep in zip(msg.sweep_results, sweep_list)
    ]


def _trial_sweep_from_proto(
    msg: result_pb2.SweepResult,
    measure_map: dict[str, MeasureInfo] | None = None,
    sweep: cirq.Sweep | None = None,
) -> Sequence[cirq.Result]:
    """Converts a SweepResult proto into List of list of trial results.

    Args:
        msg: v2 Result message to convert.
        measure_map: A mapping of measurement keys to a measurement
            configuration containing qubit ordering. If no measurement config is
            provided, then all results will be returned in the order specified
            within the result.
        sweep: Optional sweep used to populate `Result.params` when
            `ParameterizedResult.params.assignments` is empty. Non-empty
            `ParameterizedResult.params.assignments` take precedence.

    Returns:
        A list containing a list of trial results for the sweep.

    Raises:
        ValueError: If `sweep` is provided and its length does not match
            `msg.parameterized_results`, or if a qubit already exists in the
            measurement results.
    """

    resolvers: list[cirq.ParamResolver] | None = None
    if sweep is not None:
        if len(sweep) != len(msg.parameterized_results):
            raise ValueError(
                f'Sweep length ({len(sweep)}) does not match number of '
                f'parameterized_results ({len(msg.parameterized_results)}).'
            )
        resolvers = list(sweep)
    trial_sweep: list[cirq.Result] = []
    for idx, pr in enumerate(msg.parameterized_results):
        records: dict[str, np.ndarray] = {}
        for mr in pr.measurement_results:
            instances = max(mr.instances, 1)
            qubit_results: OrderedDict[cirq.GridQubit, np.ndarray] = OrderedDict()
            for qmr in mr.qubit_measurement_results:
                qubit = v2.grid_qubit_from_proto_id(qmr.qubit.id)
                if qubit in qubit_results:
                    raise ValueError(f'Qubit already exists: {qubit}.')
                qubit_results[qubit] = unpack_bits(qmr.results, msg.repetitions * instances)
            if measure_map:
                ordered_results = [qubit_results[qubit] for qubit in measure_map[mr.key].qubits]
            else:
                ordered_results = list(qubit_results.values())
            shape = (msg.repetitions, instances, len(qubit_results))
            records[mr.key] = np.array(ordered_results).transpose().reshape(shape)
        if pr.params.assignments or resolvers is None:
            params = cirq.ParamResolver(dict(pr.params.assignments))
        else:
            params = resolvers[idx]
        trial_sweep.append(cirq.ResultDict(params=params, records=records))
    return trial_sweep
