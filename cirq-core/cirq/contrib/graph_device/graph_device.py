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

"""Device and edge classes for representing quantum devices as hypergraphs."""

from __future__ import annotations

import abc
import itertools
from collections.abc import Hashable, Iterable
from typing import Any, cast, NoReturn, TYPE_CHECKING

from cirq import devices, ops, value
from cirq._doc import document
from cirq.contrib.graph_device.hypergraph import UndirectedHypergraph

if TYPE_CHECKING:
    import cirq


class UndirectedGraphDeviceEdge(metaclass=abc.ABCMeta):
    """Abstract base class for an edge label of an `UndirectedGraphDevice`.

    Each edge in a device graph represents a set of qubits on which an operation
    may act. Subclass `UndirectedGraphDeviceEdge` to specify custom allowed gate
    sets (via `validate_operation`) or operation-dependent durations (via
    `duration_of`). For edges that accept any operation, see
    `FixedDurationUndirectedGraphDeviceEdge` and
    `UnconstrainedUndirectedGraphDeviceEdge`.
    """

    @abc.abstractmethod
    def duration_of(self, operation: ops.Operation) -> value.Duration:
        """Returns the execution duration of `operation` on this edge.

        Args:
            operation: The operation whose duration is requested.

        Returns:
            The `cirq.Duration` of the operation on this edge.
        """

    @abc.abstractmethod
    def validate_operation(self, operation: ops.Operation) -> None:
        """Validates that `operation` is allowed on this edge.

        Args:
            operation: The operation to validate.

        Raises:
            ValueError: If `operation` is not permitted on this edge.
        """


@value.value_equality
class FixedDurationUndirectedGraphDeviceEdge(UndirectedGraphDeviceEdge):
    """An edge of an undirected graph device on which every operation is
    allowed and has the same duration."""

    def __init__(self, duration: value.Duration) -> None:
        """Initializes a fixed-duration device edge.

        Args:
            duration: The fixed `cirq.Duration` assigned to every operation on
                this edge.
        """
        self._duration = duration

    def duration_of(self, operation: ops.Operation) -> value.Duration:
        """Returns the fixed duration configured for this edge."""
        return self._duration

    def validate_operation(self, operation: ops.Operation) -> None:
        """Allows any operation on this edge without raising an error."""

    def _value_equality_values_(self):
        return self._duration


class _UnconstrainedUndirectedGraphDeviceEdge(UndirectedGraphDeviceEdge):
    """A device edge that allows everything."""

    def duration_of(self, operation: ops.Operation) -> value.Duration:
        return value.Duration(picos=0)

    def validate_operation(self, operation: ops.Operation) -> None:
        pass

    def __eq__(self, other):
        return self.__class__ == other.__class__


UnconstrainedUndirectedGraphDeviceEdge = _UnconstrainedUndirectedGraphDeviceEdge()
document(
    UnconstrainedUndirectedGraphDeviceEdge,
    """An `UndirectedGraphDeviceEdge` that allows any operation with zero duration.""",
)


def is_undirected_device_graph(graph: UndirectedHypergraph) -> bool:
    """Checks whether `graph` is a valid device graph for `UndirectedGraphDevice`.

    A valid undirected device graph is an `UndirectedHypergraph` whose vertices
    are all `cirq.Qid` instances and whose edge labels are each either `None` or
    a `cirq.contrib.graph_device.graph_device.UndirectedGraphDeviceEdge`.

    Args:
        graph: The object to validate.

    Returns:
        `True` if `graph` satisfies the device graph requirements, `False`
        otherwise.
    """
    if not isinstance(graph, UndirectedHypergraph):
        return False
    if not all(isinstance(v, ops.Qid) for v in graph.vertices):
        return False
    for label in graph.labelled_edges.values():
        if not (label is None or isinstance(label, UndirectedGraphDeviceEdge)):
            return False
    return True


def is_crosstalk_graph(graph: UndirectedHypergraph) -> bool:
    """Checks whether `graph` is a valid crosstalk graph for `UndirectedGraphDevice`.

    A valid crosstalk graph is an `UndirectedHypergraph` whose vertices are
    `frozenset`s of `cirq.Qid` instances (representing device edges), whose
    hyperedges each contain at least two vertices, and whose edge labels are
    each either `None` or a callable.

    Args:
        graph: The object to validate.

    Returns:
        `True` if `graph` satisfies the crosstalk graph requirements, `False`
        otherwise.
    """
    if not isinstance(graph, UndirectedHypergraph):
        return False
    for vertex in graph.vertices:
        if not isinstance(vertex, frozenset):
            return False
        if not all(isinstance(v, ops.Qid) for v in vertex):
            return False
    for edge, label in graph.labelled_edges.items():
        if len(edge) < 2:
            return False
        if not ((label is None) or callable(label)):
            return False
    return True


def raise_crosstalk_error(*ops: ops.Operation) -> NoReturn:
    """Raises a `ValueError` reporting crosstalk among the given operations.

    Args:
        *ops: Operations involved in the crosstalk violation.

    Raises:
        ValueError: Always raised with the offending operations in the message.
    """
    raise ValueError(f'crosstalk on {ops}')


class UndirectedGraphDevice(devices.Device):
    """A device whose properties are represented by an edge-labelled graph.

    Each (undirected) hyperedge of `device_graph` is a set of `cirq.Qid`s
    labelled by a
    `cirq.contrib.graph_device.graph_device.UndirectedGraphDeviceEdge` or
    `None`. The edge label determines which operations are allowed on those
    qubits and their durations. Use `UnconstrainedUndirectedGraphDeviceEdge`
    for edges that allow any operation with zero duration; `None`-labelled
    edges are accepted by `is_undirected_device_graph` as unlabelled
    placeholders, but calling `validate_operation` or `duration_of` requires an
    `UndirectedGraphDeviceEdge` instance.

    Each (undirected) hyperedge of `crosstalk_graph` connects two or more
    device edges (represented as `frozenset`s of qubits) and is labelled either
    by a callable or `None`. During `validate_moment`, callables are invoked via
    `validate_crosstalk` with an operation on an incident edge and combinations
    of other operations in the same moment, and should raise a `ValueError` if
    they cannot execute simultaneously. A `None` label raises a `ValueError` via
    `cirq.contrib.graph_device.graph_device.raise_crosstalk_error` whenever an
    operation acts on an incident edge (even if no other operations are in the
    moment).

    Notes:

    *   The crosstalk graph is allowed to have vertices (i.e. qubit sets) that
        do not exist as edges in `device_graph`.

    *   `duration_of` does not check that the operation is valid; call
        `validate_operation` to check validity.

    *   Two `UndirectedGraphDevice` instances can be merged with `+` or `+=`,
        combining both their device graphs and crosstalk graphs (with labels
        from the right-hand operand overwriting duplicates).

    Example:

    >>> import cirq
    >>> from cirq.contrib import graph_device
    >>> q0, q1, q2, q3 = cirq.LineQubit.range(4)
    >>> edge = graph_device.FixedDurationUndirectedGraphDeviceEdge(
    ...     cirq.Duration(nanos=20)
    ... )
    >>> device_graph = graph_device.UndirectedHypergraph(
    ...     labelled_edges={(q0, q1): edge, (q2, q3): edge}
    ... )
    >>> crosstalk_pair = {frozenset((q0, q1)), frozenset((q2, q3))}
    >>> def no_parallel_cnots(op1, op2):
    ...     if (
    ...         {frozenset(op1.qubits), frozenset(op2.qubits)} == crosstalk_pair
    ...         and op1.gate == cirq.CNOT
    ...         and op2.gate == cirq.CNOT
    ...     ):
    ...         raise ValueError('Simultaneous CNOTs not allowed')
    >>> crosstalk_graph = graph_device.UndirectedHypergraph(
    ...     labelled_edges={(frozenset((q0, q1)), frozenset((q2, q3))): no_parallel_cnots}
    ... )
    >>> device = graph_device.UndirectedGraphDevice(
    ...     device_graph=device_graph, crosstalk_graph=crosstalk_graph
    ... )
    >>> device.validate_moment(cirq.Moment(cirq.CNOT(q0, q1), cirq.CZ(q2, q3)))
    >>> device.validate_moment(cirq.Moment(cirq.CNOT(q0, q1), cirq.CNOT(q2, q3)))
    Traceback (most recent call last):
        ...
    ValueError: Simultaneous CNOTs not allowed
    """

    def __init__(
        self,
        device_graph: UndirectedHypergraph | None = None,
        crosstalk_graph: UndirectedHypergraph | None = None,
    ) -> None:
        """Initializes an `UndirectedGraphDevice`.

        Args:
            device_graph: An undirected hypergraph whose vertices are qubits
                (`cirq.Qid`) and whose labelled edges determine allowable
                operations and their durations. Defaults to an empty hypergraph.
            crosstalk_graph: An undirected hypergraph whose vertices are
                `frozenset`s of qubits (device edges) and whose labelled edges
                specify simultaneity constraints thereon. Defaults to an empty
                hypergraph.

        Raises:
            TypeError: If `device_graph` is not a valid undirected device graph
                or `crosstalk_graph` is not a valid crosstalk graph.
        """

        if device_graph is None:
            device_graph = UndirectedHypergraph()
        if not is_undirected_device_graph(device_graph):
            raise TypeError(f'not is_undirected_device_graph({device_graph})')
        if crosstalk_graph is None:
            crosstalk_graph = UndirectedHypergraph()
        if not is_crosstalk_graph(crosstalk_graph):
            raise TypeError(f'not is_crosstalk_graph({crosstalk_graph})')

        self.device_graph = device_graph
        self.crosstalk_graph = crosstalk_graph

    @property
    def qubits(self) -> tuple[cirq.Qid, ...]:
        """Returns a sorted tuple of all qubits in the device graph."""
        return cast(tuple['cirq.Qid', ...], tuple(sorted(self.device_graph.vertices)))

    @property
    def edges(self) -> tuple[frozenset[Hashable], ...]:
        """Returns a tuple of all edges (qubit `frozenset`s) in the device graph."""
        return tuple(sorted(self.device_graph.edges))

    @property
    def labelled_edges(self) -> dict[frozenset, Any]:
        """Returns a shallow copy mapping each device graph edge to its label."""
        return self.device_graph.labelled_edges

    def get_device_edge_from_op(self, operation: ops.Operation) -> UndirectedGraphDeviceEdge:
        """Returns the edge label associated with `operation`'s qubits.

        Args:
            operation: The operation whose qubit set is looked up in
                `device_graph`.

        Returns:
            The label stored on the edge `frozenset(operation.qubits)` (an
            `UndirectedGraphDeviceEdge` or `None`).

        Raises:
            KeyError: If `frozenset(operation.qubits)` is not an edge in
                `device_graph`.
        """
        return self.device_graph.labelled_edges[frozenset(operation.qubits)]

    def duration_of(self, operation: ops.Operation) -> value.Duration:
        """Returns the duration of `operation` without validating it.

        Args:
            operation: The operation whose duration is requested.

        Returns:
            The `cirq.Duration` reported by the edge label for
            `operation.qubits`.

        Raises:
            KeyError: If `frozenset(operation.qubits)` is not an edge in
                `device_graph`.
            AttributeError: If the edge label in `device_graph` is `None` (or
                `operation` has no `qubits` attribute).
        """
        return self.get_device_edge_from_op(operation).duration_of(operation)

    def validate_operation(self, operation: ops.Operation) -> None:
        """Validates that `operation` acts on a device edge and is allowed there.

        Args:
            operation: The operation to validate.

        Raises:
            ValueError: If `operation.qubits` is not an edge in `device_graph`
                or the edge's `validate_operation` rejects `operation`.
            Exception: Propagates any other error raised while accessing
                `operation.qubits` or invoking the edge label (for example,
                `AttributeError` if `operation` has no `qubits` attribute or
                the edge label is `None`).
        """
        try:
            device_edge = self.get_device_edge_from_op(operation)
        except Exception as error:
            if frozenset(operation.qubits) not in self.device_graph.edges:
                raise ValueError(f'{operation.qubits} not in device graph edges') from error
            raise  # pragma: no cover
        device_edge.validate_operation(operation)

    def validate_crosstalk(
        self, operation: ops.Operation, other_operations: Iterable[ops.Operation]
    ) -> None:
        """Checks crosstalk constraints involving `operation` and `other_operations`.

        For each hyperedge in `crosstalk_graph` incident to
        `frozenset(operation.qubits)`, if its label is `None` this raises a
        `ValueError` via
        `cirq.contrib.graph_device.graph_device.raise_crosstalk_error` (even if
        `other_operations` is empty). Otherwise, the callable label is invoked
        with `(operation, *combo)` for every combination of
        `len(crosstalk_edge) - 1` operations from `other_operations` regardless
        of which qubits those other operations act on; validators should
        inspect operation qubits if they only apply to specific partner edges.

        Args:
            operation: The operation being checked for crosstalk.
            other_operations: Other operations executing in the same moment.

        Raises:
            ValueError: If a crosstalk constraint is violated.
        """
        adjacent_crosstalk_edges = frozenset(
            self.crosstalk_graph._adjacency_lists.get(frozenset(operation.qubits), ())
        )
        for crosstalk_edge in adjacent_crosstalk_edges:
            # pylint: disable=unreachable
            label = self.crosstalk_graph.labelled_edges[crosstalk_edge]
            validator = (
                raise_crosstalk_error(operation, *other_operations) if (label is None) else label
            )
            for crosstalk_operations in itertools.combinations(
                other_operations, len(crosstalk_edge) - 1
            ):
                validator(operation, *crosstalk_operations)

    def validate_moment(self, moment: cirq.Moment) -> None:
        """Validates all operations in `moment` and their crosstalk constraints.

        Args:
            moment: The moment to validate.

        Raises:
            ValueError: If any operation is invalid on its device edge or any
                crosstalk constraint is violated.
        """
        super().validate_moment(moment)
        ops = moment.operations
        for i, op in enumerate(ops):
            other_ops = ops[:i] + ops[i + 1 :]
            self.validate_crosstalk(op, other_ops)

    def __eq__(self, other):
        return (self.device_graph == other.device_graph) and (
            self.crosstalk_graph == other.crosstalk_graph
        )

    def __iadd__(self, other):
        self.device_graph += other.device_graph
        self.crosstalk_graph += other.crosstalk_graph
        return self

    def __copy__(self):
        return self.__class__(
            device_graph=self.device_graph.__copy__(),
            crosstalk_graph=self.crosstalk_graph.__copy__(),
        )

    def __add__(self, other):
        """Returns a new device merging both device and crosstalk graphs.

        Edges present in both devices take their label from `other`.
        """
        device_sum = self.__copy__()
        device_sum += other
        return device_sum
