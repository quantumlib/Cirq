# Copyright 2021 The Cirq Developers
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

"""Support for serializing and deserializing cirq_google.api.v2 protos."""

from __future__ import annotations

import functools
import inspect
import warnings
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any

import sympy

import cirq
from cirq.ops.pauli_string import SingleQubitPauliStringGateOperation
from cirq_google.api import v2
from cirq_google.experimental.ops import CouplerPulse
from cirq_google.ops import (
    AnalogDetuneCouplerOnly,
    AnalogDetuneQubit,
    CompressDurationTag,
    DynamicalDecouplingTag,
    FSimViaModelTag,
    InternalGate,
    InternalTag,
    LeakageISWAP,
    LZSResetViaResonator,
    MultilevelResetViaResonator,
    MultiStepMultiLevelReset,
    NoSyncTag,
    PhysicalZTag,
    SycamoreGate,
    TwoPulseFSimTag,
    WaitGateWithUnit,
    WillowGate,
)
from cirq_google.ops.calibration_tag import CalibrationTag
from cirq_google.serialization import (
    arg_func_langs,
    op_deserializer,
    op_serializer,
    serializer,
    stimcirq_deserializer,
    stimcirq_serializer,
    tag_deserializer,
    tag_serializer,
)

# The name used in program.proto to identify the serializer as CircuitSerializer.
# "v2.5" refers to the most current v2.Program proto format.
# CircuitSerializer is the dedicated serializer for the v2.5 format.
_SERIALIZER_NAME = 'v2_5'


def _is_circuit_op(op: cirq.Operation) -> bool:
    if isinstance(op.untagged, cirq.CircuitOperation):
        return True
    if isinstance(op.untagged, cirq.ClassicallyControlledOperation):
        try:
            return isinstance(op.untagged.without_classical_controls(), cirq.CircuitOperation)
        except NotImplementedError:
            return False
    return False


_SQ_GATE_TYPES = {
    cirq.XPowGate: cirq.XPowGate,
    cirq.YPowGate: cirq.YPowGate,
    cirq.ZPowGate: cirq.ZPowGate,
    type(cirq.X): cirq.XPowGate,
    type(cirq.Y): cirq.YPowGate,
    type(cirq.Z): cirq.ZPowGate,
}


def _op_cache_key(op: cirq.Operation) -> Any:
    """Returns a fast structural hash key for common Cirq operations, or None.

    Avoids ABC isinstance checks and Operation.__hash__ / _value_equality_hash on
    the hot path for standard gate operations (including tagged operations).
    """
    if type(op) is cirq.TaggedOperation:
        sub_key = _op_cache_key(op.sub_operation)
        if sub_key is None:
            return None
        tags = op.tags
        try:
            hash(tags)
        except TypeError:
            return None
        return (cirq.TaggedOperation, sub_key, tags)
    if type(op) is not cirq.GateOperation and type(op) is not SingleQubitPauliStringGateOperation:
        return None
    g: Any = op._gate
    tg = type(g)
    qubits = op._qubits
    if (sq_tg := _SQ_GATE_TYPES.get(tg)) is not None:
        return (sq_tg, g._exponent, qubits)
    if tg is cirq.CZPowGate or tg is cirq.ISwapPowGate or tg is cirq.HPowGate:
        return (tg, g._exponent, qubits)
    if tg is cirq.PhasedXZGate:
        return (tg, g._x_exponent, g._z_exponent, g._axis_phase_exponent, qubits)
    if tg is cirq.PhasedXPowGate:
        return (tg, g._phase_exponent, g._exponent, qubits)
    if tg is cirq.IdentityGate:
        return (tg, g._qid_shape, qubits)
    if tg is cirq.FSimGate:
        return (tg, g._theta, g._phi, qubits)
    if tg is cirq.MeasurementGate:
        return (tg, g.key, g.invert_mask, qubits)
    return None


class CircuitSerializer(serializer.Serializer):
    """A class for serializing and deserializing programs and operations.

    This class is for serializing cirq_google.api.v2. protos using one
    message type per gate type.  It serializes qubits by adding a field
    into the constants table.  Usage is by passing a `cirq.Circuit`
    to the `serialize()` method of the class, which will produce a
    `Program` proto.  Likewise, the `deserialize` method will produce
    a `cirq.Circuit` object from a `Program` proto.

    Args:
        op_serializer: Optional custom serializer for serializing unknown gates.
        op_deserializer: Optional custom deserializer for deserializing unknown gates.
        tag_serializer: Optional custom serializer for serializing unknown tags.
        tag_deserializer: Optional custom deserializer for deserializing unknown tags.
    """

    def __init__(
        self,
        op_serializer: op_serializer.OpSerializer | None = None,
        op_deserializer: op_deserializer.OpDeserializer | None = None,
        tag_serializer: tag_serializer.TagSerializer | None = None,
        tag_deserializer: tag_deserializer.TagDeserializer | None = None,
        **kwargs,
    ):
        """Construct the circuit serializer object."""
        super().__init__(gate_set_name=_SERIALIZER_NAME)
        self.op_serializer = op_serializer
        self.op_deserializer = op_deserializer
        self.tag_serializer = tag_serializer
        self.tag_deserializer = tag_deserializer
        self.stimcirq_serializer = stimcirq_serializer.StimCirqSerializer()
        self.stimcirq_deserializer = stimcirq_deserializer.StimCirqDeserializer()

    def serialize(
        self, program: cirq.AbstractCircuit, msg: v2.program_pb2.Program | None = None
    ) -> v2.program_pb2.Program:
        """Serialize a Circuit to cirq_google.api.v2.Program proto.

        Args:
            program: The Circuit to serialize.
            msg: An optional proto object to populate with the serialization
                results.

        Raises:
            NotImplementedError: If the program is of a type that is not supported.
        """
        if not isinstance(program, (cirq.Circuit, cirq.FrozenCircuit)):
            raise NotImplementedError(f'Unrecognized program type: {type(program)}')
        raw_constants: dict[Any, int] = {}
        moment_constants: dict[Any, int] = {}
        op_constants: dict[Any, int] = {}
        if msg is None:
            msg = v2.program_pb2.Program()
        msg.language.gate_set = self.name
        # Arg function language is no longer used, but written for backwards compatibility.
        msg.language.arg_function_language = 'exp'
        self._serialize_circuit(
            program,
            msg.circuit,
            constants=msg.constants,
            raw_constants=raw_constants,
            moment_constants=moment_constants,
            op_constants=op_constants,
        )
        return msg

    def serialize_multi_program(
        self,
        multi_program: Sequence[cirq.AbstractCircuit] | Mapping[str, cirq.AbstractCircuit],
        msg: v2.program_pb2.Program | None = None,
    ) -> v2.program_pb2.Program:
        """Serialize multiple related circuits to cirq_google.api.v2.Program proto.

        Args:
            multi_program: A collection of circuits to serialize.  This
                should take the form of either a sequence of circuits (such as a list)
                or a mapping from a key string to circuits.
            msg: An optional proto object to populate with the serialization
                results.

        Raises:
            NotImplementedError: If the program is of a type that is not supported.
            ValueError: If the function returns something not a circuit.
        """
        raw_constants: dict[Any, int] = {}
        moment_constants: dict[Any, int] = {}
        op_constants: dict[Any, int] = {}
        if msg is None:
            msg = v2.program_pb2.Program()
        msg.language.gate_set = self.name
        msg.language.arg_function_language = 'exp'
        if isinstance(multi_program, Mapping):
            for key, program in multi_program.items():
                new_program = msg.keyed_circuits.add()
                new_program.key = key
                self._serialize_circuit(
                    program,
                    new_program.circuit,
                    constants=msg.constants,
                    raw_constants=raw_constants,
                    moment_constants=moment_constants,
                    op_constants=op_constants,
                )
        elif isinstance(multi_program, Sequence):
            for program in multi_program:
                new_program = msg.keyed_circuits.add()
                self._serialize_circuit(
                    program,
                    new_program.circuit,
                    constants=msg.constants,
                    raw_constants=raw_constants,
                    moment_constants=moment_constants,
                    op_constants=op_constants,
                )
        else:
            raise NotImplementedError(f'Unrecognized program type: {type(multi_program)}')
        return msg

    def serialize_circuit_function(
        self,
        circuit_function: (
            Callable[..., cirq.AbstractCircuit] | Callable[..., Mapping[str, cirq.AbstractCircuit]]
        ),
        sweep: cirq.Sweep,
        msg: v2.program_pb2.Program | None = None,
    ) -> v2.program_pb2.Program:
        """Serialize multiple related circuits to cirq_google.api.v2.Program proto.

        Args:
            circuit_function: A function returning circuits to serialize.
                This function should return a circuit or mapping from string to
                a circuit.  The arguments in this function should match a (subset of)
                the parameters in the accompanied sweep call.  The function will
                be unrolled for each combination of sweep parameters.
            sweep:  If a function is passed in, this will be the sweep to call on the
                function.
            msg: An optional proto object to populate with the serialization
                results.

        Raises:
            NotImplementedError: If the program is of a type that is not supported.
            ValueError: If the function returns something not a circuit.
        """
        raw_constants: dict[Any, int] = {}
        moment_constants: dict[Any, int] = {}
        op_constants: dict[Any, int] = {}
        if msg is None:
            msg = v2.program_pb2.Program()
        msg.language.gate_set = self.name
        msg.language.arg_function_language = 'exp'
        if not callable(circuit_function):
            raise NotImplementedError(f'Unrecognized program type: {type(circuit_function)}')

        sig = inspect.signature(circuit_function)
        if all(p.kind != inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            # func does not accept **kwds, call with named parameters only.
            names = set(sig.parameters)
        else:
            # func accepts **kwds, call with all parameters from resolver.
            names = None
        for param_tuple in sweep.param_tuples():
            if names is None:
                circuit_or_map = circuit_function(**dict(param_tuple))
            else:
                circuit_or_map = circuit_function(**{k: v for k, v in param_tuple if k in names})
            if isinstance(circuit_or_map, cirq.AbstractCircuit):
                circuit_tuples: Sequence[tuple[str, cirq.AbstractCircuit]] = [("", circuit_or_map)]
            elif isinstance(circuit_or_map, Mapping):
                circuit_tuples = list(circuit_or_map.items())
            else:
                raise ValueError(f'Function returned unrecognized type: {type(circuit_or_map)}')
            for key, circuit in circuit_tuples:
                new_program = msg.keyed_circuits.add()
                new_program.key = key
                for key, val in param_tuple:
                    arg_func_langs.arg_to_proto(val, out=new_program.args[key])
                self._serialize_circuit(
                    circuit,
                    new_program.circuit,
                    constants=msg.constants,
                    raw_constants=raw_constants,
                    moment_constants=moment_constants,
                    op_constants=op_constants,
                )
        return msg

    def _serialize_circuit(
        self,
        circuit: cirq.AbstractCircuit,
        msg: v2.program_pb2.Circuit,
        *,
        constants: list[v2.program_pb2.Constant],
        raw_constants: dict[Any, int],
        moment_constants: dict[Any, int] | None = None,
        op_constants: dict[Any, int] | None = None,
    ) -> None:
        msg.scheduling_strategy = v2.program_pb2.Circuit.MOMENT_BY_MOMENT
        moment_constants = {} if moment_constants is None else moment_constants
        op_constants = {} if op_constants is None else op_constants
        # Fast path for repeated identical Moment object references (e.g. circuit * N).
        # Keep the Moment alive alongside its index so GC cannot recycle id(moment).
        moment_id_cache: dict[int, tuple[cirq.Moment, int]] = {}

        for moment in circuit:
            moment_id = id(moment)
            cached_moment = moment_id_cache.get(moment_id)
            if cached_moment is not None and cached_moment[0] is moment:
                msg.moment_indices.append(cached_moment[1])
                continue
            op_indices: list[int] = []
            zero_qubit_op_indices: list[int] = []
            has_zero_qubit_circuit_op = False
            moment_proto: v2.program_pb2.Moment | None = None

            for op in moment.operations:
                use_custom_op_serializer = bool(
                    self.op_serializer and self.op_serializer.can_serialize_operation(op)
                )
                if not use_custom_op_serializer and (op_key := _op_cache_key(op)) is not None:
                    op_index = op_constants.get(op_key)
                    if op_index is None:
                        op_pb = v2.program_pb2.Operation()
                        self._serialize_gate_op(
                            op, op_pb, constants=constants, raw_constants=raw_constants
                        )
                        constants.append(v2.program_pb2.Constant(operation_value=op_pb))
                        op_index = len(constants) - 1
                        op_constants[op_key] = op_index
                    op_indices.append(op_index)
                    if not op.qubits:
                        zero_qubit_op_indices.append(op_index)
                    continue

                if _is_circuit_op(op):
                    if moment_proto is None:
                        moment_proto = v2.program_pb2.Moment()
                    self._serialize_maybe_controlled_circuit_op(
                        op,
                        moment_proto.circuit_operations.add(),
                        constants=constants,
                        raw_constants=raw_constants,
                        moment_constants=moment_constants,
                        op_constants=op_constants,
                    )
                    if not op.qubits:
                        has_zero_qubit_circuit_op = True
                else:
                    op_index = raw_constants.get(op)
                    if op_index is None:
                        op_pb = v2.program_pb2.Operation()
                        if use_custom_op_serializer and self.op_serializer is not None:
                            self.op_serializer.to_proto(
                                op, op_pb, constants=constants, raw_constants=raw_constants
                            )
                        elif self.stimcirq_serializer.can_serialize_operation(op):
                            self.stimcirq_serializer.to_proto(
                                op, op_pb, constants=constants, raw_constants=raw_constants
                            )
                        else:
                            self._serialize_gate_op(
                                op, op_pb, constants=constants, raw_constants=raw_constants
                            )
                        constants.append(v2.program_pb2.Constant(operation_value=op_pb))
                        op_index = len(constants) - 1
                        raw_constants[op] = op_index
                    op_indices.append(op_index)
                    if not op.qubits:
                        zero_qubit_op_indices.append(op_index)

            tag_indices: list[int] = []
            if moment.tags:
                for tag in moment.tags:
                    tag_index = self._serialize_tag_index(
                        tag, constants=constants, raw_constants=raw_constants
                    )
                    if tag_index is not None:
                        tag_indices.append(tag_index)

            # Deduplicate moments by their sorted operation constant indices (and tags)
            # instead of hashing cirq.Moment, which sorts Operations and hashes each op.
            sorted_op_indices = tuple(sorted(op_indices))
            if moment_proto is not None:
                c_ops = [c.SerializeToString() for c in moment_proto.circuit_operations]
                moment_key: Any = (
                    b'c',
                    sorted_op_indices,
                    tuple(zero_qubit_op_indices),
                    tuple(tag_indices),
                    tuple(c_ops) if has_zero_qubit_circuit_op else tuple(sorted(c_ops)),
                )
            elif zero_qubit_op_indices or tag_indices:
                moment_key = (sorted_op_indices, tuple(zero_qubit_op_indices), tuple(tag_indices))
            else:
                moment_key = sorted_op_indices

            moment_index = moment_constants.get(moment_key)
            if moment_index is None:
                if moment_proto is None:
                    moment_proto = v2.program_pb2.Moment(
                        operation_indices=op_indices, tag_indices=tag_indices
                    )
                else:
                    moment_proto.operation_indices.extend(op_indices)
                    moment_proto.tag_indices.extend(tag_indices)
                constants.append(v2.program_pb2.Constant(moment_value=moment_proto))
                moment_index = len(constants) - 1
                moment_constants[moment_key] = moment_index
            moment_id_cache[moment_id] = (moment, moment_index)
            msg.moment_indices.append(moment_index)

        # Serialize any circuit tags
        for tag in circuit.tags:
            self._serialize_tag(tag, msg, constants=constants, raw_constants=raw_constants)

    def _serialize_maybe_controlled_circuit_op(
        self,
        op: cirq.Operation,
        msg: v2.program_pb2.CircuitOperation,
        *,
        constants: list[v2.program_pb2.Constant],
        raw_constants: dict[Any, int],
        moment_constants: dict[Any, int] | None = None,
        op_constants: dict[Any, int] | None = None,
    ) -> None:
        self._serialize_circuit_op(
            op.untagged.without_classical_controls(),  # type: ignore[arg-type]
            msg,
            constants=constants,
            raw_constants=raw_constants,
            moment_constants=moment_constants,
            op_constants=op_constants,
        )
        for control in op.classical_controls:
            arg_func_langs.condition_to_proto(control, out=msg.conditioned_on.add())

    def _serialize_op_to_constant_index(
        self,
        op: cirq.Operation,
        *,
        constants: list[v2.program_pb2.Constant],
        raw_constants: dict[Any, int],
    ) -> int:
        if (op_index := raw_constants.get(op, None)) is not None:
            return op_index
        op_pb = v2.program_pb2.Operation()
        if self.op_serializer and self.op_serializer.can_serialize_operation(op):
            self.op_serializer.to_proto(op, op_pb, constants=constants, raw_constants=raw_constants)
        elif self.stimcirq_serializer.can_serialize_operation(op):
            self.stimcirq_serializer.to_proto(
                op, op_pb, constants=constants, raw_constants=raw_constants
            )
        else:
            self._serialize_gate_op(op, op_pb, constants=constants, raw_constants=raw_constants)
        constants.append(v2.program_pb2.Constant(operation_value=op_pb))
        op_index = len(constants) - 1
        raw_constants[op] = op_index
        return op_index

    def _serialize_control_flow_op(
        self,
        op: cirq.If | cirq.While,
        msg: v2.program_pb2.IfOperation | v2.program_pb2.WhileOperation,
        *,
        constants: list[v2.program_pb2.Constant],
        raw_constants: dict[Any, int],
    ) -> None:
        for condition in op.conditions:
            arg_func_langs.condition_to_proto(condition, out=msg.conditions.add())
        if _is_circuit_op(op.sub_operation):
            self._serialize_maybe_controlled_circuit_op(
                op.sub_operation,
                msg.circuit_operation,
                constants=constants,
                raw_constants=raw_constants,
            )
        else:
            msg.operation_constant_index = self._serialize_op_to_constant_index(
                op.sub_operation, constants=constants, raw_constants=raw_constants
            )

    def _serialize_gate_op(
        self,
        op: cirq.Operation,
        msg: v2.program_pb2.Operation,
        *,
        constants: list[v2.program_pb2.Constant],
        raw_constants: dict[Any, int],
    ) -> v2.program_pb2.Operation:
        """Serialize an Operation to cirq_google.api.v2.Operation proto.

        Args:
            op: The operation to serialize.
            msg: An optional proto object to populate with the serialization
                results.
            constants: The list of previously-serialized Constant protos.
            raw_constants: A map raw objects to their respective indices in
                `constants`.

        Returns:
            The cirq.google.api.v2.Operation proto.

        Raises:
            ValueError: If the operation cannot be serialized.
        """
        untagged_op = op.untagged
        if isinstance(untagged_op, cirq.ClassicallyControlledOperation):
            for control in untagged_op.classical_controls:
                arg_func_langs.condition_to_proto(control, out=msg.conditioned_on.add())
            untagged_op = untagged_op.without_classical_controls().untagged
        gate = untagged_op.gate
        serialize_qubits = True
        if isinstance(untagged_op, cirq.SetVariable):
            msg.set_variable.target = untagged_op.target.name
            arg_func_langs.arg_to_proto(untagged_op.expression, out=msg.set_variable.expression)
        elif isinstance(untagged_op, cirq.If):
            self._serialize_control_flow_op(
                untagged_op, msg.if_operation, constants=constants, raw_constants=raw_constants
            )
            serialize_qubits = False
        elif isinstance(untagged_op, cirq.While):
            self._serialize_control_flow_op(
                untagged_op, msg.while_operation, constants=constants, raw_constants=raw_constants
            )
            serialize_qubits = False
        elif isinstance(gate, InternalGate):
            arg_func_langs.internal_gate_arg_to_proto(gate, out=msg.internalgate)
        elif isinstance(gate, cirq.XPowGate):
            arg_func_langs.float_arg_to_proto(gate.exponent, out=msg.xpowgate.exponent)
        elif isinstance(gate, cirq.YPowGate):
            arg_func_langs.float_arg_to_proto(gate.exponent, out=msg.ypowgate.exponent)
        elif isinstance(gate, cirq.ZPowGate):
            arg_func_langs.float_arg_to_proto(gate.exponent, out=msg.zpowgate.exponent)
            if any(isinstance(tag, PhysicalZTag) for tag in op.tags):
                msg.zpowgate.is_physical_z = True
        elif isinstance(gate, cirq.PhasedXPowGate):
            arg_func_langs.float_arg_to_proto(
                gate.phase_exponent, out=msg.phasedxpowgate.phase_exponent
            )
            arg_func_langs.float_arg_to_proto(gate.exponent, out=msg.phasedxpowgate.exponent)
        elif isinstance(gate, cirq.PhasedXZGate):
            arg_func_langs.float_arg_to_proto(gate.x_exponent, out=msg.phasedxzgate.x_exponent)
            arg_func_langs.float_arg_to_proto(gate.z_exponent, out=msg.phasedxzgate.z_exponent)
            arg_func_langs.float_arg_to_proto(
                gate.axis_phase_exponent, out=msg.phasedxzgate.axis_phase_exponent
            )
        elif isinstance(gate, cirq.ops.SingleQubitCliffordGate):
            arg_func_langs.clifford_tableau_arg_to_proto(
                gate._clifford_tableau, out=msg.singlequbitcliffordgate.tableau
            )
        elif isinstance(gate, cirq.ops.IdentityGate):
            msg.identitygate.qid_shape.extend(cirq.qid_shape(gate))
        elif isinstance(gate, cirq.HPowGate):
            arg_func_langs.float_arg_to_proto(gate.exponent, out=msg.hpowgate.exponent)
        elif isinstance(gate, cirq.CZPowGate):
            arg_func_langs.float_arg_to_proto(gate.exponent, out=msg.czpowgate.exponent)
        elif isinstance(gate, cirq.ISwapPowGate):
            arg_func_langs.float_arg_to_proto(gate.exponent, out=msg.iswappowgate.exponent)
        elif isinstance(gate, SycamoreGate):
            msg.iswaplikegate.original_gate = v2.program_pb2.ISwapLikeGate.OriginalCirqGate.SYCAMORE
        elif isinstance(gate, WillowGate):
            msg.iswaplikegate.original_gate = v2.program_pb2.ISwapLikeGate.OriginalCirqGate.WILLOW
        elif isinstance(gate, cirq.FSimGate):
            arg_func_langs.float_arg_to_proto(gate.theta, out=msg.fsimgate.theta)
            arg_func_langs.float_arg_to_proto(gate.phi, out=msg.fsimgate.phi)
            has_model_tag = any(isinstance(tag, FSimViaModelTag) for tag in op.tags)
            has_two_pulse_tag = any(isinstance(tag, TwoPulseFSimTag) for tag in op.tags)
            if has_model_tag and has_two_pulse_tag:
                raise ValueError(
                    'FSimViaModelTag and TwoPulseFSimTag cannot be added to the same FSim gate'
                )
            if has_model_tag:
                msg.fsimgate.translate_via_model = True
            if has_two_pulse_tag:
                msg.fsimgate.translate_to_two_pulse = True
        elif isinstance(gate, cirq.MeasurementGate):
            arg_func_langs.arg_to_proto(gate.key, out=msg.measurementgate.key)
            if len(gate.invert_mask):
                # Do not serialize empty invert mask until servers support empty tuples
                arg_func_langs.arg_to_proto(gate.invert_mask, out=msg.measurementgate.invert_mask)
        elif isinstance(gate, WaitGateWithUnit):  # WaitGateWithUnit is subclass of WaitGate.
            arg_func_langs.arg_to_proto(gate._duration, out=msg.wait_gate_with_unit.duration)
            msg.wait_gate_with_unit.qid_shape.extend(gate._qid_shape)
        elif isinstance(gate, cirq.WaitGate):
            arg_func_langs.float_arg_to_proto(
                gate.duration.total_nanos(), out=msg.waitgate.duration_nanos
            )
        elif isinstance(gate, cirq.ResetChannel):
            arg_func_langs.arg_to_proto(gate.dimension, out=msg.resetgate.arguments['dimension'])
        elif isinstance(
            gate, (MultilevelResetViaResonator, LZSResetViaResonator, MultiStepMultiLevelReset)
        ):
            msg.resetgate.reset_type = type(gate).__name__
        elif isinstance(gate, CouplerPulse):
            arg_func_langs.float_arg_to_proto(
                gate.hold_time.total_picos(), out=msg.couplerpulsegate.hold_time_ps
            )
            arg_func_langs.float_arg_to_proto(
                gate.rise_time.total_picos(), out=msg.couplerpulsegate.rise_time_ps
            )
            arg_func_langs.float_arg_to_proto(
                gate.padding_time.total_picos(), out=msg.couplerpulsegate.padding_time_ps
            )
            arg_func_langs.float_arg_to_proto(
                gate.coupling_mhz, out=msg.couplerpulsegate.coupling_mhz
            )
            arg_func_langs.float_arg_to_proto(
                gate.q0_detune_mhz, out=msg.couplerpulsegate.q0_detune_mhz
            )
            arg_func_langs.float_arg_to_proto(
                gate.q1_detune_mhz, out=msg.couplerpulsegate.q1_detune_mhz
            )
        elif isinstance(gate, cirq.DepolarizingChannel):
            arg_func_langs.float_arg_to_proto(
                gate.p, out=msg.noisechannel.depolarizingchannel.probability
            )
            msg.noisechannel.depolarizingchannel.num_qubits = len(op.qubits)
        elif isinstance(gate, cirq.RandomGateChannel):
            arg_func_langs.float_arg_to_proto(
                gate.probability, out=msg.noisechannel.randomgatechannel.probability
            )
            self._serialize_gate_op(
                gate.sub_gate(*op.qubits),
                msg=msg.noisechannel.randomgatechannel.sub_gate,
                constants=constants,
                raw_constants=raw_constants,
            )
        elif isinstance(gate, AnalogDetuneQubit):
            arg_func_langs.arg_to_proto(gate.length, out=msg.analog_detune_qubit.length)
            arg_func_langs.arg_to_proto(gate.w, out=msg.analog_detune_qubit.w)
            arg_func_langs.arg_to_proto(gate.target_freq, out=msg.analog_detune_qubit.target_freq)
            arg_func_langs.arg_to_proto(gate.prev_freq, out=msg.analog_detune_qubit.prev_freq)
            arg_func_langs.dict_to_arg_mapping_proto(
                gate.neighbor_coupler_g_dict, out=msg.analog_detune_qubit.neighbor_coupler_g_dict  # type: ignore[arg-type]
            )
            arg_func_langs.dict_to_arg_mapping_proto(
                gate.prev_neighbor_coupler_g_dict,  # type: ignore[arg-type]
                out=msg.analog_detune_qubit.prev_neighbor_coupler_g_dict,
            )
            msg.analog_detune_qubit.linear_rise = gate.linear_rise
        elif isinstance(gate, AnalogDetuneCouplerOnly):
            arg_func_langs.arg_to_proto(gate.length, out=msg.analog_detune_coupler_only.length)
            arg_func_langs.arg_to_proto(gate.w, out=msg.analog_detune_coupler_only.w)
            arg_func_langs.arg_to_proto(gate.g_0, out=msg.analog_detune_coupler_only.g_0)
            arg_func_langs.arg_to_proto(gate.g_max, out=msg.analog_detune_coupler_only.g_max)
            arg_func_langs.arg_to_proto(
                gate.g_ramp_exponent, out=msg.analog_detune_coupler_only.g_ramp_exponent
            )
            msg.analog_detune_coupler_only.neighbor_qubits_freq.extend(
                [arg_func_langs.arg_to_proto(q) for q in gate.neighbor_qubits_freq]
            )
            msg.analog_detune_coupler_only.prev_neighbor_qubits_freq.extend(
                [arg_func_langs.arg_to_proto(q) for q in gate.prev_neighbor_qubits_freq]
            )
            msg.analog_detune_coupler_only.interpolate_coupling_cal = gate.interpolate_coupling_cal
            msg.analog_detune_coupler_only.analog_cal_for_pulseshaping = (
                gate.analog_cal_for_pulseshaping
            )
        else:
            raise ValueError(f'Cannot serialize op {op!r} of type {type(gate)}')

        if serialize_qubits:
            for qubit in op.qubits:
                if qubit not in raw_constants:
                    constants.append(
                        v2.program_pb2.Constant(qubit=arg_func_langs.qubit_to_proto(qubit))
                    )
                    raw_constants[qubit] = len(constants) - 1
                msg.qubit_constant_index.append(raw_constants[qubit])

        for tag in op.tags:
            self._serialize_tag(tag, msg, constants=constants, raw_constants=raw_constants)

        return msg

    def _serialize_tag_index(
        self,
        tag: Hashable,
        *,
        constants: list[v2.program_pb2.Constant],
        raw_constants: dict[Any, int],
    ) -> int | None:
        if (tag_index := raw_constants.get(tag, None)) is not None:
            return tag_index
        constant = v2.program_pb2.Constant()
        if self.tag_serializer and self.tag_serializer.can_serialize_tag(tag):
            self.tag_serializer.to_proto(
                tag, msg=constant.tag_value, constants=constants, raw_constants=raw_constants
            )
        elif getattr(tag, 'to_proto', None) is not None:
            tag.to_proto(constant.tag_value)  # type: ignore[attr-defined]
        else:
            # Try to serialize raw values like strings
            try:
                arg_func_langs.arg_to_proto(tag, out=constant.tag_value.raw_value)
            except ValueError:
                # Re-raise with a more precise message
                raise ValueError(f'Unrecognized Tag {tag}, cannot serialize.')
        if constant.WhichOneof('const_value'):
            constants.append(constant)
            tag_index = len(constants) - 1
            if raw_constants is not None:
                raw_constants[tag] = tag_index
            return tag_index
        return None

    def _serialize_tag(
        self,
        tag: Hashable,
        msg: v2.program_pb2.Operation | v2.program_pb2.Moment | v2.program_pb2.Circuit,
        *,
        constants: list[v2.program_pb2.Constant],
        raw_constants: dict[Any, int],
    ):
        tag_index = self._serialize_tag_index(tag, constants=constants, raw_constants=raw_constants)
        if tag_index is not None:
            msg.tag_indices.append(tag_index)

    def _serialize_circuit_op(
        self,
        op: cirq.CircuitOperation,
        msg: v2.program_pb2.CircuitOperation | None = None,
        *,
        constants: list[v2.program_pb2.Constant] | None = None,
        raw_constants: dict[Any, int] | None = None,
        moment_constants: dict[Any, int] | None = None,
        op_constants: dict[Any, int] | None = None,
    ) -> v2.program_pb2.CircuitOperation:
        """Serialize a CircuitOperation to cirq.google.api.v2.CircuitOperation proto.

        Args:
            op: The circuit operation to serialize.
            msg: An optional proto object to populate with the serialization
                results.
            constants: The list of previously-serialized Constant protos.
            raw_constants: A map raw objects to their respective indices in
                `constants`.
            moment_constants: Optional map from canonical moment key to index
                in `constants`.
            op_constants: Optional map from canonical operation key to index
                in `constants`.

        Returns:
            The cirq.google.api.v2.CircuitOperation proto.

        Raises:
            ValueError: If `constant` or `raw_constants` are not specified.
        """
        circuit = op.circuit
        if constants is None or raw_constants is None:
            raise ValueError(
                'CircuitOp serialization requires a constants list and a corresponding '
                'map of pre-serialization values to indices (raw_constants).'
            )
        serializer = op_serializer.CircuitOpSerializer()
        if circuit not in raw_constants:
            subcircuit_msg = v2.program_pb2.Circuit()
            self._serialize_circuit(
                circuit,
                subcircuit_msg,
                constants=constants,
                raw_constants=raw_constants,
                moment_constants=moment_constants,
                op_constants=op_constants,
            )
            constants.append(v2.program_pb2.Constant(circuit_value=subcircuit_msg))
            raw_constants[circuit] = len(constants) - 1
        return serializer.to_proto(op, msg, constants=constants, raw_constants=raw_constants)

    def deserialize_multi_program(
        self, proto: v2.program_pb2.Program
    ) -> Sequence[tuple[str, tuple[tuple[str, Any], ...], cirq.AbstractCircuit]]:
        """Deserialize multiple circuits from a KeyedCircuit in a Program proto.

        This unrolls the KeyedCircuit message with a Program proto into a list
        of circuits.  Returned is a list of tuples in the form:
        (key, (args,...), circuit).

        If the original input was a map, key will be populated.
        If the input was a function, args will be populated with the input parameters.
        If the input was a function that returned a map of circuits, then both
        will be populated."""
        deserialized_constants: list[Any] = self._deserialize_constants(proto)
        return_circuits: list[tuple[str, tuple[tuple[str, Any], ...], cirq.AbstractCircuit]] = []
        for keyed_circuit in proto.keyed_circuits:
            key = keyed_circuit.key
            param_tuples = tuple(
                (param, arg_func_langs.arg_from_proto(arg))
                for param, arg in keyed_circuit.args.items()
            )
            circuit = self._deserialize_circuit(
                keyed_circuit.circuit,
                constants=proto.constants,
                deserialized_constants=deserialized_constants,
            )
            return_circuits.append((key, param_tuples, circuit))
        return return_circuits

    def deserialize(self, proto: v2.program_pb2.Program) -> cirq.Circuit:
        """Deserialize a Circuit from a cirq_google.api.v2.Program.

        Args:
            proto: A dictionary representing a cirq_google.api.v2.Program proto.

        Returns:
            The deserialized Circuit

        Raises:
            ValueError: If the given proto has no language or the language gate set mismatches
                that specified in as the name of this serialized gate set. Also if deserializing
                a schedule is attempted.
            NotImplementedError: If the program proto does not contain a circuit or schedule.
        """
        which = proto.WhichOneof('program')
        if which == 'circuit':
            deserialized_constants: list[Any] = self._deserialize_constants(proto)
            circuit = self._deserialize_circuit(
                proto.circuit,
                constants=proto.constants,
                deserialized_constants=deserialized_constants,
            )
            return circuit
        if which == 'schedule':
            raise ValueError('Deserializing a schedule is no longer supported.')

        raise NotImplementedError('Program proto does not contain a circuit.')

    def _deserialize_constants(self, proto: v2.program_pb2.Program) -> list[Any]:
        deserialized_constants: list[Any] = []
        for constant in proto.constants:
            which_const = constant.WhichOneof('const_value')
            if which_const == 'string_value':
                # No longer used, but kept for backwards compatibility.
                deserialized_constants.append(constant.string_value)  # pragma: nocover
            elif which_const == 'circuit_value':
                circuit = self._deserialize_circuit(
                    constant.circuit_value,
                    constants=proto.constants,
                    deserialized_constants=deserialized_constants,
                )
                deserialized_constants.append(circuit.freeze())
            elif which_const == 'qubit':
                deserialized_constants.append(arg_func_langs.qubit_from_proto(constant.qubit))
            elif which_const == 'operation_value':
                if self.op_deserializer and self.op_deserializer.can_deserialize_proto(
                    constant.operation_value
                ):
                    op_pb = self.op_deserializer.from_proto(
                        constant.operation_value,
                        constants=proto.constants,
                        deserialized_constants=deserialized_constants,
                    )
                elif self.stimcirq_deserializer.can_deserialize_proto(constant.operation_value):
                    op_pb = self.stimcirq_deserializer.from_proto(
                        constant.operation_value,
                        constants=proto.constants,
                        deserialized_constants=deserialized_constants,
                    )
                else:
                    op_pb = self._deserialize_gate_op(
                        constant.operation_value,
                        constants=proto.constants,
                        deserialized_constants=deserialized_constants,
                    )
                deserialized_constants.append(op_pb)
            elif which_const == 'moment_value':
                deserialized_constants.append(
                    self._deserialize_moment(
                        constant.moment_value,
                        constants=proto.constants,
                        deserialized_constants=deserialized_constants,
                    )
                )
            elif which_const == 'tag_value':
                if self.tag_deserializer and self.tag_deserializer.can_deserialize_proto(
                    constant.tag_value
                ):
                    deserialized_constants.append(
                        self.tag_deserializer.from_proto(
                            constant.tag_value,
                            constants=proto.constants,
                            deserialized_constants=deserialized_constants,
                        )
                    )
                else:
                    deserialized_constants.append(self._deserialize_tag(constant.tag_value))
            else:
                msg = f'Unrecognized constant type {which_const}, ignoring.'  # pragma: no cover
                warnings.warn(msg)  # pragma: no cover
                deserialized_constants.append(None)  # pragma: no cover
        return deserialized_constants

    def _deserialize_circuit(
        self,
        circuit_proto: v2.program_pb2.Circuit,
        *,
        constants: list[v2.program_pb2.Constant],
        deserialized_constants: list[Any],
    ) -> cirq.Circuit:
        moments = []
        tags = []
        if circuit_proto.moments and circuit_proto.moment_indices:
            raise ValueError(
                'Circuit message must not have "moments" and '
                '"moment_indices" fields set at the same time.'
            )
        for moment_proto in circuit_proto.moments:
            moments.append(
                self._deserialize_moment(
                    moment_proto, constants=constants, deserialized_constants=deserialized_constants
                )
            )
        for moment_index in circuit_proto.moment_indices:
            moments.append(deserialized_constants[moment_index])

        for tag_index in circuit_proto.tag_indices:
            tags.append(deserialized_constants[tag_index])
        return cirq.Circuit(moments, tags=tags)

    def _deserialize_moment(
        self,
        moment_proto: v2.program_pb2.Moment,
        *,
        constants: list[v2.program_pb2.Constant],
        deserialized_constants: list[Any],
    ) -> cirq.Moment:
        moment_ops = []
        tags = []
        for op in moment_proto.operations:
            if self.op_deserializer and self.op_deserializer.can_deserialize_proto(op):
                gate_op = self.op_deserializer.from_proto(
                    op, constants=constants, deserialized_constants=deserialized_constants
                )
            elif self.stimcirq_deserializer.can_deserialize_proto(op):
                gate_op = self.stimcirq_deserializer.from_proto(
                    op, constants=constants, deserialized_constants=deserialized_constants
                )
            else:
                gate_op = self._deserialize_gate_op(
                    op, constants=constants, deserialized_constants=deserialized_constants
                )
            moment_ops.append(gate_op)
        for op in moment_proto.circuit_operations:
            moment_ops.append(
                self._deserialize_circuit_op(
                    op, constants=constants, deserialized_constants=deserialized_constants
                )
            )
        for operation_index in moment_proto.operation_indices:
            moment_ops.append(deserialized_constants[operation_index])

        for tag_index in moment_proto.tag_indices:
            tags.append(deserialized_constants[tag_index])
        moment = cirq.Moment(moment_ops, tags=tuple(tags))
        return moment

    def _deserialize_gate_op(
        self,
        operation_proto: v2.program_pb2.Operation,
        *,
        constants: list[v2.program_pb2.Constant] | None = None,
        deserialized_constants: list[Any] | None = None,
    ) -> cirq.Operation:
        """Deserialize an Operation from a cirq_google.api.v2.Operation.

        Args:
            operation_proto: A dictionary representing a
                cirq.google.api.v2.Operation proto.
            constants: The list of Constant protos referenced by constant
                table indices in `proto`.
            deserialized_constants: The deserialized contents of `constants`.
                cirq_google.api.v2.Operation proto.

        Returns:
            The deserialized Operation.

        Raises:
            ValueError: If the operation cannot be deserialized.
        """
        if deserialized_constants is not None:
            qubits = [deserialized_constants[q] for q in operation_proto.qubit_constant_index]
        else:
            qubits = []
        for q in operation_proto.qubits:
            # Preserve previous functionality in case
            # constants table was not used
            qubits.append(arg_func_langs.qubit_from_proto(q))

        which_gate_type = operation_proto.WhichOneof('gate_value')

        if which_gate_type == 'xpowgate':
            op = cirq.XPowGate(
                exponent=arg_func_langs.float_arg_from_proto(
                    operation_proto.xpowgate.exponent, required_arg_name=None
                )
                or 0.0
            )(*qubits)
        elif which_gate_type == 'ypowgate':
            op = cirq.YPowGate(
                exponent=arg_func_langs.float_arg_from_proto(
                    operation_proto.ypowgate.exponent, required_arg_name=None
                )
                or 0.0
            )(*qubits)
        elif which_gate_type == 'zpowgate':
            op = cirq.ZPowGate(
                exponent=arg_func_langs.float_arg_from_proto(
                    operation_proto.zpowgate.exponent, required_arg_name=None
                )
                or 0.0
            )(*qubits)
            if operation_proto.zpowgate.is_physical_z:
                op = op.with_tags(PhysicalZTag())
        elif which_gate_type == 'hpowgate':
            op = cirq.HPowGate(
                exponent=arg_func_langs.float_arg_from_proto(
                    operation_proto.hpowgate.exponent, required_arg_name=None
                )
                or 0.0
            )(*qubits)
        elif which_gate_type == 'identitygate':
            op = cirq.IdentityGate(qid_shape=tuple(operation_proto.identitygate.qid_shape))(*qubits)
        elif which_gate_type == 'singlequbitcliffordgate':
            tableau = arg_func_langs.clifford_tableau_from_proto(
                operation_proto.singlequbitcliffordgate.tableau
            )
            op = cirq.ops.SingleQubitCliffordGate.from_clifford_tableau(tableau)(*qubits)
        elif which_gate_type == 'phasedxpowgate':
            exponent = (
                arg_func_langs.float_arg_from_proto(
                    operation_proto.phasedxpowgate.exponent, required_arg_name=None
                )
                or 0.0
            )
            phase_exponent = (
                arg_func_langs.float_arg_from_proto(
                    operation_proto.phasedxpowgate.phase_exponent, required_arg_name=None
                )
                or 0.0
            )
            op = cirq.PhasedXPowGate(exponent=exponent, phase_exponent=phase_exponent)(*qubits)
        elif which_gate_type == 'phasedxzgate':
            x_exponent = (
                arg_func_langs.float_arg_from_proto(
                    operation_proto.phasedxzgate.x_exponent, required_arg_name=None
                )
                or 0.0
            )
            z_exponent = (
                arg_func_langs.float_arg_from_proto(
                    operation_proto.phasedxzgate.z_exponent, required_arg_name=None
                )
                or 0.0
            )
            axis_phase_exponent = (
                arg_func_langs.float_arg_from_proto(
                    operation_proto.phasedxzgate.axis_phase_exponent, required_arg_name=None
                )
                or 0.0
            )
            op = cirq.PhasedXZGate(
                x_exponent=x_exponent,
                z_exponent=z_exponent,
                axis_phase_exponent=axis_phase_exponent,
            )(*qubits)
        elif which_gate_type == 'czpowgate':
            op = cirq.CZPowGate(
                exponent=arg_func_langs.float_arg_from_proto(
                    operation_proto.czpowgate.exponent, required_arg_name=None
                )
                or 0.0
            )(*qubits)
        elif which_gate_type == 'iswappowgate':
            op = cirq.ISwapPowGate(
                exponent=arg_func_langs.float_arg_from_proto(
                    operation_proto.iswappowgate.exponent, required_arg_name=None
                )
                or 0.0
            )(*qubits)
        elif which_gate_type == 'iswaplikegate':
            if (
                operation_proto.iswaplikegate.original_gate
                == v2.program_pb2.ISwapLikeGate.OriginalCirqGate.WILLOW
            ):
                op = WillowGate()(*qubits)
            else:
                op = SycamoreGate()(*qubits)
        elif which_gate_type == 'fsimgate':
            theta = arg_func_langs.float_arg_from_proto(
                operation_proto.fsimgate.theta, required_arg_name=None
            )
            phi = arg_func_langs.float_arg_from_proto(
                operation_proto.fsimgate.phi, required_arg_name=None
            )
            if isinstance(theta, (int, float, sympy.Basic)) and isinstance(
                phi, (int, float, sympy.Basic)
            ):
                op = cirq.FSimGate(theta=theta, phi=phi)(*qubits)
            else:
                raise ValueError('theta and phi must be specified for FSimGate')
            if operation_proto.fsimgate.translate_via_model:
                op = op.with_tags(FSimViaModelTag())
            if operation_proto.fsimgate.translate_to_two_pulse:
                op = op.with_tags(TwoPulseFSimTag())
        elif which_gate_type == 'measurementgate':
            key = arg_func_langs.arg_from_proto(
                operation_proto.measurementgate.key, required_arg_name=None
            )
            parsed_invert_mask = arg_func_langs.arg_from_proto(
                operation_proto.measurementgate.invert_mask, required_arg_name=None
            )
            if (
                isinstance(parsed_invert_mask, (list, tuple)) or parsed_invert_mask is None
            ) and isinstance(key, str):
                invert_mask: tuple[bool, ...] = ()
                if parsed_invert_mask is not None:
                    invert_mask = tuple(bool(x) for x in parsed_invert_mask)
                op = cirq.MeasurementGate(num_qubits=len(qubits), key=key, invert_mask=invert_mask)(
                    *qubits
                )
            else:
                raise ValueError(f'Incorrect types for measurement gate {parsed_invert_mask} {key}')

        elif which_gate_type == 'waitgate':
            total_nanos = arg_func_langs.float_arg_from_proto(
                operation_proto.waitgate.duration_nanos, required_arg_name=None
            )
            op = cirq.WaitGate(
                duration=cirq.Duration(nanos=total_nanos or 0.0), num_qubits=len(qubits)
            )(*qubits)
        elif which_gate_type == 'resetgate':
            dimensions_proto = operation_proto.resetgate.arguments.get('dimension', None)
            if dimensions_proto is not None:
                dimensions = arg_func_langs.arg_from_proto(dimensions_proto)
            else:
                dimensions = 2
            if not isinstance(dimensions, int):
                # This should always be int, if serialized from cirq.
                raise ValueError(f"dimensions {dimensions} for ResetChannel must be an integer!")
            match operation_proto.resetgate.reset_type:
                case "LZSResetViaResonator":
                    op = LZSResetViaResonator()(*qubits)
                case "MultilevelResetViaResonator":
                    op = MultilevelResetViaResonator()(*qubits)
                case "MultiStepMultiLevelReset":
                    op = MultiStepMultiLevelReset()(*qubits)
                case _:
                    op = cirq.ResetChannel(dimension=dimensions)(*qubits)
        elif which_gate_type == 'internalgate':
            msg = operation_proto.internalgate
            match str(msg.name):
                # Add new custom cirq_google gates here:
                case "LZSResetViaResonator":
                    # Can be removed once resetgate deployed (about 9/2026)
                    gate: cirq.Gate = LZSResetViaResonator()
                case "MultilevelResetViaResonator":
                    # Can be removed once resetgate deployed (about 9/2026)
                    gate = MultilevelResetViaResonator()
                case "LeakageISWAPPhaseMatched":
                    gate = LeakageISWAP(phase_matched=True)
                case "LeakageISWAPUnmatched":
                    gate = LeakageISWAP(phase_matched=False)
                case _:
                    gate = arg_func_langs.internal_gate_from_proto(msg)
            op = gate(*qubits)
        elif which_gate_type == 'couplerpulsegate':
            gate = CouplerPulse(
                hold_time=cirq.Duration(
                    picos=arg_func_langs.float_arg_from_proto(
                        operation_proto.couplerpulsegate.hold_time_ps, required_arg_name=None
                    )
                    or 0.0
                ),
                rise_time=cirq.Duration(
                    picos=arg_func_langs.float_arg_from_proto(
                        operation_proto.couplerpulsegate.rise_time_ps, required_arg_name=None
                    )
                    or 0.0
                ),
                padding_time=cirq.Duration(
                    picos=arg_func_langs.float_arg_from_proto(
                        operation_proto.couplerpulsegate.padding_time_ps, required_arg_name=None
                    )
                    or 0.0
                ),
                coupling_mhz=arg_func_langs.float_arg_from_proto(
                    operation_proto.couplerpulsegate.coupling_mhz, required_arg_name=None
                )
                or 0.0,
                q0_detune_mhz=arg_func_langs.float_arg_from_proto(
                    operation_proto.couplerpulsegate.q0_detune_mhz, required_arg_name=None
                )
                or 0.0,
                q1_detune_mhz=arg_func_langs.float_arg_from_proto(
                    operation_proto.couplerpulsegate.q1_detune_mhz, required_arg_name=None
                )
                or 0.0,
            )
            op = gate(*qubits)
        elif which_gate_type == 'noisechannel':
            which_channel_type = operation_proto.noisechannel.WhichOneof('channel_value')
            if which_channel_type == 'depolarizingchannel':
                p = arg_func_langs.float_arg_from_proto(
                    operation_proto.noisechannel.depolarizingchannel.probability
                )
                if not isinstance(p, float):
                    raise ValueError(
                        f"Depolarizing noise probability {p} cannot be symbol or None"
                    )  # pragma: nocover
                num_qubits = operation_proto.noisechannel.depolarizingchannel.num_qubits
                if num_qubits <= 0:
                    raise ValueError(
                        f"Depolarizing noise gate must have positive num_qubits: {num_qubits}"
                    )  # pragma: nocover
                op = cirq.DepolarizingChannel(p=p, n_qubits=num_qubits)(*qubits)
            elif which_channel_type == 'randomgatechannel':
                p = arg_func_langs.float_arg_from_proto(
                    operation_proto.noisechannel.randomgatechannel.probability
                )
                sub_gate = self._deserialize_gate_op(
                    operation_proto.noisechannel.randomgatechannel.sub_gate,
                    constants=constants,
                    deserialized_constants=deserialized_constants,
                )
                if sub_gate is None or sub_gate.gate is None:
                    raise ValueError(
                        f"Not a valid gate for RandomGateChannel: {operation_proto}"
                    )  # pragma: nocover
                op = cirq.RandomGateChannel(probability=p, sub_gate=sub_gate.gate)(*qubits)
            else:
                raise ValueError(
                    f'Unsupported serialized noise channel with type "{which_channel_type}".'
                    f'\n\noperation_proto:\n{operation_proto}'
                )  # pragma: nocover
        elif which_gate_type == 'analog_detune_qubit':
            adq_gate = AnalogDetuneQubit(
                length=arg_func_langs.arg_from_proto(operation_proto.analog_detune_qubit.length),
                w=arg_func_langs.arg_from_proto(operation_proto.analog_detune_qubit.w),
                target_freq=arg_func_langs.arg_from_proto(
                    operation_proto.analog_detune_qubit.target_freq
                ),
                prev_freq=arg_func_langs.arg_from_proto(
                    operation_proto.analog_detune_qubit.prev_freq
                ),
                neighbor_coupler_g_dict=arg_func_langs.dict_from_arg_mapping_proto(  # type: ignore[arg-type]
                    operation_proto.analog_detune_qubit.neighbor_coupler_g_dict
                ),
                prev_neighbor_coupler_g_dict=arg_func_langs.dict_from_arg_mapping_proto(  # type: ignore[arg-type]
                    operation_proto.analog_detune_qubit.prev_neighbor_coupler_g_dict
                ),
                linear_rise=operation_proto.analog_detune_qubit.linear_rise,
            )
            op = adq_gate(*qubits)
        elif which_gate_type == 'analog_detune_coupler_only':
            if nf := operation_proto.analog_detune_coupler_only.neighbor_qubits_freq:
                neighbor_qubits_freq = tuple(arg_func_langs.arg_from_proto(f) for f in nf)
            else:
                neighbor_qubits_freq = (None, None)  # pragma: no cover
            if pnf := operation_proto.analog_detune_coupler_only.prev_neighbor_qubits_freq:
                prev_neighbor_qubits_freq = tuple(arg_func_langs.arg_from_proto(f) for f in pnf)
            else:
                prev_neighbor_qubits_freq = (None, None)  # pragma: no cover

            adco_gate = AnalogDetuneCouplerOnly(
                length=arg_func_langs.arg_from_proto(
                    operation_proto.analog_detune_coupler_only.length
                ),
                w=arg_func_langs.arg_from_proto(operation_proto.analog_detune_coupler_only.w),
                g_0=arg_func_langs.arg_from_proto(operation_proto.analog_detune_coupler_only.g_0),
                g_max=arg_func_langs.arg_from_proto(
                    operation_proto.analog_detune_coupler_only.g_max
                ),
                g_ramp_exponent=arg_func_langs.arg_from_proto(
                    operation_proto.analog_detune_coupler_only.g_ramp_exponent
                ),
                neighbor_qubits_freq=neighbor_qubits_freq,  # type: ignore[arg-type]
                prev_neighbor_qubits_freq=prev_neighbor_qubits_freq,  # type: ignore[arg-type]
                interpolate_coupling_cal=operation_proto.analog_detune_coupler_only.interpolate_coupling_cal,
                analog_cal_for_pulseshaping=operation_proto.analog_detune_coupler_only.analog_cal_for_pulseshaping,
            )
            op = adco_gate(*qubits)
        elif which_gate_type == 'wait_gate_with_unit':
            wg = WaitGateWithUnit(
                duration=arg_func_langs.arg_from_proto(
                    operation_proto.wait_gate_with_unit.duration
                ),
                qid_shape=operation_proto.wait_gate_with_unit.qid_shape,
            )
            op = wg(*qubits)
        elif which_gate_type == 'set_variable':
            target_name = operation_proto.set_variable.target
            if not target_name:
                raise ValueError('SetVariable target must be a non-empty symbol name.')
            expr = arg_func_langs.arg_from_proto(
                operation_proto.set_variable.expression, required_arg_name='expression'
            )
            if not isinstance(expr, (sympy.Basic, *arg_func_langs.FLOAT_TYPES)):
                raise TypeError(f'Expected a serialized SymPy argument, got {type(expr)}.')
            sympy_expr = expr if isinstance(expr, sympy.Basic) else sympy.sympify(expr)
            op = cirq.SetVariable(target=sympy.Symbol(target_name), expression=sympy_expr)
        elif which_gate_type == 'if_operation':
            conditions, sub_op = self._deserialize_control_flow_op(
                operation_proto.if_operation,
                constants=constants,
                deserialized_constants=deserialized_constants,
            )
            op = cirq.If(conditions, sub_op)
        elif which_gate_type == 'while_operation':
            conditions, sub_op = self._deserialize_control_flow_op(
                operation_proto.while_operation,
                constants=constants,
                deserialized_constants=deserialized_constants,
            )
            op = cirq.While(conditions, sub_op)
        else:
            raise ValueError(
                f'Unsupported serialized gate with type "{which_gate_type}".'
                f'\n\noperation_proto:\n{operation_proto}'
            )

        which = operation_proto.WhichOneof('token')
        if which == 'token_constant_index':
            if not constants:
                raise ValueError(
                    'Proto has references to constants table '
                    'but none was passed in, value ='
                    f'{operation_proto}'
                )
            op = op.with_tags(
                CalibrationTag(constants[operation_proto.token_constant_index].string_value)
            )
        elif which == 'token_value':
            op = op.with_tags(CalibrationTag(operation_proto.token_value))

        # Add conditions to op
        if operation_proto.conditioned_on:
            conditions = []
            for condition in operation_proto.conditioned_on:
                conditions.append(arg_func_langs.condition_from_proto(condition))
                op = op.with_classical_controls(*conditions)

        # Add tags to op
        if operation_proto.tag_indices and deserialized_constants is not None:
            tags = [
                deserialized_constants[tag_index]
                for tag_index in operation_proto.tag_indices
                if deserialized_constants[tag_index] not in op.tags
                and deserialized_constants[tag_index] is not None
            ]
        else:
            tags = []
            for tag in operation_proto.tags:
                if tag not in op.tags:
                    if self.tag_deserializer and self.tag_deserializer.can_deserialize_proto(tag):
                        tags.append(
                            self.tag_deserializer.from_proto(
                                tag,
                                constants=constants or [],
                                deserialized_constants=deserialized_constants or [],
                            )
                        )
                    elif (new_tag := self._deserialize_tag(tag)) is not None:
                        tags.append(new_tag)

        return op.with_tags(*tags)

    def _deserialize_control_flow_op(
        self,
        proto: v2.program_pb2.IfOperation | v2.program_pb2.WhileOperation,
        *,
        constants: list[v2.program_pb2.Constant] | None,
        deserialized_constants: list[Any] | None,
    ) -> tuple[list[cirq.Condition], cirq.Operation]:
        conditions = [arg_func_langs.condition_from_proto(c) for c in proto.conditions]
        which_sub = proto.WhichOneof('sub_operation')
        if which_sub == 'operation_constant_index':
            if deserialized_constants is None:
                raise ValueError(
                    'Control-flow operation references constants table, '
                    'but deserialized_constants was not provided.'
                )
            idx = proto.operation_constant_index
            if idx < 0 or idx >= len(deserialized_constants):
                raise ValueError(
                    f'Constant index {idx} in control-flow operation is out of range '
                    f'(length {len(deserialized_constants)}).'
                )
            sub_op = deserialized_constants[idx]
            if not isinstance(sub_op, cirq.Operation):
                raise ValueError(
                    f'Constant at index {idx} was expected to be an Operation, '
                    f'but has type {type(sub_op)}.'
                )
        elif which_sub == 'circuit_operation':
            if constants is None or deserialized_constants is None:
                raise ValueError(
                    'Control-flow circuit_operation requires constants and deserialized_constants.'
                )
            sub_op = self._deserialize_circuit_op(
                proto.circuit_operation,
                constants=constants,
                deserialized_constants=deserialized_constants,
            )
        else:
            raise ValueError(f'Control-flow operation is missing sub_operation:\n{proto}')
        return conditions, sub_op

    def _deserialize_circuit_op(
        self,
        operation_proto: v2.program_pb2.CircuitOperation,
        *,
        constants: list[v2.program_pb2.Constant],
        deserialized_constants: list[Any],
    ) -> cirq.Operation:
        """Deserialize a CircuitOperation from a
            cirq.google.api.v2.CircuitOperation.

        Args:
            operation_proto: A dictionary representing a
                cirq.google.api.v2.CircuitOperation proto.
            constants: The list of Constant protos referenced by constant
                table indices in `proto`.
            deserialized_constants: The deserialized contents of `constants`.

        Returns:
            The deserialized CircuitOperation.
        """
        return op_deserializer.CircuitOpDeserializer().from_proto(
            operation_proto, constants=constants, deserialized_constants=deserialized_constants
        )

    def _deserialize_tag(self, msg: v2.program_pb2.Tag):
        which = msg.WhichOneof('tag')
        if which == 'dynamical_decoupling':
            return DynamicalDecouplingTag.from_proto(msg)
        elif which == 'physical_z':
            return PhysicalZTag()
        elif which == 'fsim_via_model':
            return FSimViaModelTag()
        elif which == 'two_pulse_fsim':
            return TwoPulseFSimTag()
        elif which == 'calibration_tag':
            return CalibrationTag.from_proto(msg)
        elif which == 'internal_tag':
            return InternalTag.from_proto(msg)
        elif which == 'compress_duration':
            return CompressDurationTag()
        elif which == 'no_sync':
            return NoSyncTag.from_proto(msg)
        elif which == 'raw_value':
            return arg_func_langs.arg_from_proto(msg.raw_value)
        else:
            warnings.warn(f'Unknown tag {msg=}, ignoring')
            return None


@functools.cache
def _stimcirq_json_resolvers():
    """Retrieves stimcirq JSON resolvers if stimcirq is installed.
    Returns an empty dict if not installed."""
    try:
        import stimcirq

        return stimcirq.JSON_RESOLVERS_DICT
    except ModuleNotFoundError:  # pragma: no cover
        return {}  # pragma: no cover


CIRCUIT_SERIALIZER = CircuitSerializer()
