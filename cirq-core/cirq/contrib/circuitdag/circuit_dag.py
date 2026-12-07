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

import functools
from collections.abc import Callable, Iterator
from typing import Any, cast, Generic, TypeVar

import networkx

import cirq
from cirq import ops

T = TypeVar('T')


@functools.total_ordering
class Unique(Generic[T]):
    """A wrapper for a value that doesn't compare equal to other instances.

    For example: 5 == 5 but Unique(5) != Unique(5).

    Unique is used by CircuitDag to wrap operations because nodes in a graph
    are considered the same node if they compare equal to each other.  For
    example, `X(q0)` in one moment of a circuit, and `X(q0)` in another moment
    of the circuit are each wrapped by their own
    `cirq.contrib.circuitdag.Unique(X(q0))` so they are distinct nodes in the
    graph.

    An instance is equal only to itself, and it is hashable.  Instances can also
    be sorted, but the resulting order is arbitrary: it is based on the identity
    of the instances and not on the wrapped values.

    Attributes:
        val: The wrapped value.
    """

    def __init__(self, val: T) -> None:
        """Initializes a Unique.

        Args:
            val: The value to wrap.
        """
        self.val = val

    def __repr__(self) -> str:
        return f'cirq.contrib.circuitdag.Unique({id(self)}, {self.val!r})'

    def __lt__(self, other) -> bool:
        if not isinstance(other, type(self)):
            return NotImplemented
        return id(self) < id(other)


def _disjoint_qubits(op1: cirq.Operation, op2: cirq.Operation) -> bool:
    """Returns true only if the operations have no qubits in common."""
    return set(op1.qubits).isdisjoint(op2.qubits)


class CircuitDag(networkx.DiGraph):
    """A representation of a Circuit as a directed acyclic graph.

    Nodes of the graph are instances of Unique containing each operation of a
    circuit.

    Edges of the graph are tuples of nodes.  Each edge specifies a required
    application order between two operations.  The first must be applied before
    the second.

    Graphs built with `append`, `from_ops`, or `from_circuit` are transitively
    closed: if operation A must be applied before B, and B before C, then the
    graph contains the edge (A, C) in addition to (A, B) and (B, C).  Neither
    this property nor the absence of cycles is enforced when a graph is built
    or changed by other means, such as `incoming_graph_data` or `add_edge`.
    Calling `to_circuit`, or iterating over `ordered_nodes`, `all_operations`,
    or `findall_nodes_until_blocked`, loops forever (possibly after yielding
    some nodes) if the graph contains a cycle.

    The `can_reorder` predicate decides which pairs of operations are directly
    ordered; the remaining edges follow by transitivity.  By default, two
    operations can be reordered only if they have no qubits in common.  The
    default predicate does not account for dependencies through measurement
    keys, such as classically controlled operations.  With the default
    predicate, `to_circuit` can place a classically controlled operation before
    the measurement it depends on; supply a custom `can_reorder` for circuits
    with measurement-key dependencies.  The graph does not store the moment
    structure of a circuit.

    Because CircuitDag is a subclass of `networkx.DiGraph`, the NetworkX graph
    methods and algorithms can be used with it.  Note that CircuitDags made by
    inherited methods such as `copy()`, `reverse()`, and `subgraph()` use the
    default `can_reorder` predicate, not the predicate of the original graph.
    Two CircuitDags are equal if and only if there is an isomorphism between
    their graphs that maps each node to a node containing an equal operation;
    their `can_reorder` predicates are not compared.

    Because the graph is transitively closed, it can have O(n^2) edges for n
    operations (for example, n operations on a single qubit produce
    n(n - 1) / 2 edges).  Building a graph with `from_ops` or `from_circuit`
    makes O(n^2) calls to `can_reorder`, and equality comparison (`==`) runs a
    graph-isomorphism check, which can be slow on large graphs.

    For example, the order of the first two operations below does not matter
    because they act on different qubits:

    >>> import cirq
    >>> from cirq.contrib import circuitdag
    >>> q0, q1 = cirq.LineQubit.range(2)
    >>> dag1 = circuitdag.CircuitDag.from_ops(cirq.H(q0), cirq.X(q1), cirq.CNOT(q0, q1))
    >>> dag2 = circuitdag.CircuitDag.from_ops(cirq.X(q1), cirq.H(q0), cirq.CNOT(q0, q1))
    >>> dag1 == dag2
    True
    >>> print(dag1.to_circuit())
    0: ───H───@───
              │
    1: ───X───X───

    Attributes:
        can_reorder: Predicate taking two operations `(earlier, later)` and
            returning whether they may be reordered when adding operations
            with `append`.  Defaults to `CircuitDag.disjoint_qubits`.
    """

    disjoint_qubits = staticmethod(_disjoint_qubits)

    def __init__(
        self,
        incoming_graph_data: Any = None,
        *,
        can_reorder: Callable[[cirq.Operation, cirq.Operation], bool] = _disjoint_qubits,
    ) -> None:
        """Initializes a CircuitDag.

        Args:
            incoming_graph_data: Data to initialize the graph.  This can be any
                value supported by `networkx.DiGraph()`, e.g., an edge list or
                another graph.  Its nodes must be `Unique` instances that wrap
                operations; this is not checked.  If it is another CircuitDag,
                its `can_reorder` predicate is not copied; pass it explicitly
                if it is needed.
            can_reorder: A predicate that determines if two operations may be
                reordered when operations are added with `append` (or via
                `from_ops` / `from_circuit`).  Direct edges are created for pairs
                of operations where this returns False; further edges are added
                to keep the graph transitively closed.  It is called with the
                earlier operation as the first argument and the later operation
                as the second argument.  It is not applied to
                `incoming_graph_data`.

                The default predicate allows reordering only when the operations
                don't share common qubits.
        """
        super().__init__(incoming_graph_data)
        self.can_reorder = can_reorder

    @staticmethod
    def make_node(op: cirq.Operation) -> Unique:
        """Wraps an operation in a `Unique` for use as a node of the graph.

        Args:
            op: The operation to wrap.

        Returns:
            A new node containing `op`.  The node is not added to any graph.
        """
        return Unique(op)

    @staticmethod
    def from_circuit(
        circuit: cirq.Circuit,
        can_reorder: Callable[[cirq.Operation, cirq.Operation], bool] = _disjoint_qubits,
    ) -> CircuitDag:
        """Creates a CircuitDag from the operations of a circuit.

        Args:
            circuit: The circuit to represent as a graph.
            can_reorder: A predicate that determines if two operations may be
                reordered.  See the constructor for details.

        Returns:
            A CircuitDag with one node for each operation in `circuit`.
        """
        return CircuitDag.from_ops(circuit.all_operations(), can_reorder=can_reorder)

    @staticmethod
    def from_ops(
        *operations: cirq.OP_TREE,
        can_reorder: Callable[[cirq.Operation, cirq.Operation], bool] = _disjoint_qubits,
    ) -> CircuitDag:
        """Creates a CircuitDag from a sequence of operations.

        Args:
            *operations: The operations to add to the graph, in the order in
                which they are applied.  Nested op trees are flattened.
            can_reorder: A predicate that determines if two operations may be
                reordered.  See the constructor for details.

        Returns:
            A CircuitDag with one node for each operation in `operations`.
        """
        dag = CircuitDag(can_reorder=can_reorder)
        for op in ops.flatten_op_tree(operations):
            dag.append(cast(ops.Operation, op))
        return dag

    def append(self, op: cirq.Operation) -> None:
        """Adds an operation as if it were applied after all existing operations.

        An edge to the new node is added from each existing node whose operation
        cannot be reordered with `op`, and from all direct predecessors of those
        nodes (preserving transitive closure when the graph is already
        transitively closed).

        Args:
            op: The operation to add.
        """
        new_node = self.make_node(op)
        for node in list(self.nodes()):
            if not self.can_reorder(node.val, op):
                self.add_edge(node, new_node)
                for pred in self.pred[node]:
                    self.add_edge(pred, new_node)
        self.add_node(new_node)

    def __eq__(self, other):
        if not isinstance(other, type(self)):
            return NotImplemented
        g1 = self.copy()
        g2 = other.copy()
        for node, attr in g1.nodes(data=True):
            attr['val'] = node.val
        for node, attr in g2.nodes(data=True):
            attr['val'] = node.val

        def node_match(attr1: dict[Any, Any], attr2: dict[Any, Any]) -> bool:
            return attr1['val'] == attr2['val']

        return networkx.is_isomorphic(g1, g2, node_match=node_match)

    def __ne__(self, other):
        return not self == other

    __hash__ = None  # type: ignore[assignment]

    def ordered_nodes(self) -> Iterator[Unique[cirq.Operation]]:
        """Iterates over the nodes of the graph in a topological order.

        Each node is produced after all the nodes that must precede it.  When
        more than one such order exists, the choice between them is unspecified.

        Yields:
            The nodes of the graph.
        """
        if not self.nodes():
            return
        g = self.copy()

        def get_root_node(some_node: Unique[cirq.Operation]) -> Unique[cirq.Operation]:
            pred = g.pred
            while pred[some_node]:
                some_node = next(iter(pred[some_node]))
            return some_node

        def get_first_node() -> Unique[cirq.Operation]:
            return get_root_node(next(iter(g.nodes())))

        def get_next_node(succ: networkx.classes.coreviews.AtlasView) -> Unique[cirq.Operation]:
            if succ:
                return get_root_node(next(iter(succ)))

            return get_first_node()

        node = get_first_node()
        while True:
            yield node
            succ = g.succ[node]
            g.remove_node(node)

            if not g.nodes():
                return

            node = get_next_node(succ)

    def all_operations(self) -> Iterator[cirq.Operation]:
        """Returns an iterator over the operations in the graph.

        The operations are produced in the order given by `ordered_nodes`,
        which respects every ordering constraint recorded in the graph.
        """
        return (node.val for node in self.ordered_nodes())

    def all_qubits(self) -> frozenset[cirq.Qid]:
        """Returns the qubits acted upon by the operations in the graph."""
        return frozenset(q for node in self.nodes for q in node.val.qubits)

    def to_circuit(self) -> cirq.Circuit:
        """Converts the graph to a circuit.

        The operations are inserted in the order given by `all_operations`
        using `cirq.InsertStrategy.EARLIEST`, which places each operation in
        the earliest moment allowed by its qubits, measurement keys, and
        classical control keys.  An ordering that a custom `can_reorder`
        imposes between operations that share none of these is therefore not
        reflected in the moments of the result.  If the graph was created from
        a circuit, the result can have different moments than that circuit
        because the graph does not store the moment structure.

        Returns:
            A circuit containing the operations in the graph.
        """
        return cirq.Circuit(self.all_operations(), strategy=cirq.InsertStrategy.EARLIEST)

    def findall_nodes_until_blocked(
        self, is_blocker: Callable[[cirq.Operation], bool]
    ) -> Iterator[Unique[cirq.Operation]]:
        """Finds all nodes before blocking ones.

        A node is produced if its operation is not blocking and no blocking
        operation must be applied before it.  This relies on the graph being
        transitively closed; removing nodes preserves this property.

        Args:
            is_blocker: The predicate that indicates whether or not an operation is blocking.

        Yields:
            The nodes found, in the order given by `ordered_nodes`.
        """
        remaining_dag = self.copy()

        for node in self.ordered_nodes():
            if node not in remaining_dag:
                continue
            if is_blocker(node.val):
                successors = list(remaining_dag.succ[node])
                remaining_dag.remove_nodes_from(successors)
                remaining_dag.remove_node(node)
                continue
            yield node
