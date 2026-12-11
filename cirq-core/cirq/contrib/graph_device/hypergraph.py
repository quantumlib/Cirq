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

"""Labelled undirected hypergraph data structure for graph devices."""

from __future__ import annotations

import itertools
import random
from collections.abc import Hashable, Iterable, Mapping
from typing import Any

AdjacencyList = set[frozenset[Hashable]]


class UndirectedHypergraph:
    """A mutable, labelled, undirected hypergraph.

    Unlike a standard graph whose edges connect pairs of vertices, each
    hyperedge is an unordered `frozenset` of any number of hashable vertices
    (including single-vertex edges and multi-vertex edges) mapped to an
    arbitrary label.

    Hypergraphs can be shallow-copied with `copy.copy` and combined with `+` or
    `+=` to form the union of their vertices and edges (with labels from the
    right-hand operand overwriting duplicates).
    """

    def __init__(
        self,
        *,
        vertices: Iterable[Hashable] | None = None,
        labelled_edges: dict[Iterable[Hashable], Any] | None = None,
    ) -> None:
        """Initializes an undirected hypergraph.

        Args:
            vertices: Optional iterable of hashable vertices to include.
            labelled_edges: Optional mapping from vertex iterables (converted to
                `frozenset`) to their corresponding labels. Any vertices
                referenced by edges are added automatically.
        """

        self._adjacency_lists: dict[Hashable, AdjacencyList] = {}
        self._labelled_edges: dict[frozenset[Hashable], Any] = {}
        if vertices is not None:
            self.add_vertices(vertices)
        if labelled_edges is not None:
            self.add_edges(labelled_edges)

    @property
    def vertices(self) -> tuple[Hashable, ...]:
        """The vertices of the hypergraph, in insertion order."""
        return tuple(self._adjacency_lists.keys())

    @property
    def edges(self) -> tuple[frozenset[Hashable], ...]:
        """The hyperedges of the hypergraph, as `frozenset`s of vertices."""
        return tuple(self._labelled_edges.keys())

    @property
    def labelled_edges(self) -> dict[frozenset, Any]:
        """A shallow copy of the mapping from each hyperedge to its label."""
        return dict(self._labelled_edges)

    def add_vertex(self, vertex: Hashable) -> None:
        """Adds a vertex to the hypergraph if it is not already present.

        Args:
            vertex: A hashable vertex to add.
        """
        if vertex not in self._adjacency_lists:
            self._adjacency_lists[vertex] = set()

    def add_vertices(self, vertices: Iterable[Hashable]) -> None:
        """Adds multiple vertices to the hypergraph.

        Args:
            vertices: An iterable of hashable vertices to add.
        """
        for vertex in vertices:
            self.add_vertex(vertex)

    def remove_vertex(self, vertex: Hashable) -> None:
        """Removes a vertex and all hyperedges incident to it.

        Args:
            vertex: The vertex to remove.

        Raises:
            KeyError: If `vertex` is not in the hypergraph.
        """
        for edge in self._adjacency_lists[vertex]:
            del self._labelled_edges[edge]
            for neighbor in edge.difference((vertex,)):
                self._adjacency_lists[neighbor].difference_update((edge,))
        del self._adjacency_lists[vertex]

    def remove_vertices(self, vertices) -> None:
        """Removes multiple vertices and all hyperedges incident to them.

        Args:
            vertices: An iterable of vertices to remove.

        Raises:
            KeyError: If any vertex is not in the hypergraph (or is repeated).
        """
        for vertex in vertices:
            self.remove_vertex(vertex)

    def add_edge(self, vertices: Iterable[Hashable], label: Any = None) -> None:
        """Adds an undirected hyperedge with an optional label.

        Any vertices in `vertices` not yet in the hypergraph are added
        automatically. If an edge with the same vertex set already exists, its
        label is overwritten with `label`.

        Args:
            vertices: An iterable of hashable vertices forming the edge.
            label: Optional label to associate with the edge. Defaults to `None`.
        """
        vertices = frozenset(vertices)
        self.add_vertices(vertices)
        for vertex in vertices:
            self._adjacency_lists[vertex].update((vertices,))
        self._labelled_edges[vertices] = label

    def add_edges(self, edges: dict[Iterable[Hashable], Any]) -> None:
        """Adds multiple labelled hyperedges from a mapping.

        Missing vertices are added automatically and existing edge labels are
        overwritten.

        Args:
            edges: A mapping from vertex iterables to edge labels.
        """
        for vertices, label in edges.items():
            self.add_edge(vertices, label)

    def __eq__(self, other):
        return self.vertices == other.vertices and self.labelled_edges == other.labelled_edges

    def __iadd__(self, other):
        self.add_vertices(other.vertices)
        self.add_edges(other.labelled_edges)
        return self

    def __copy__(self):
        return UndirectedHypergraph(vertices=self.vertices, labelled_edges=self.labelled_edges)

    def __add__(self, other):
        """Returns a new hypergraph with the union of vertices and edges.

        Edges present in both hypergraphs take their label from `other`.
        """
        sum_hypergraph = self.__copy__()
        sum_hypergraph += other
        return sum_hypergraph

    @classmethod
    def random(
        cls, vertices: int | Iterable, edge_probs: Mapping[int, float]
    ) -> UndirectedHypergraph:
        """Generates a random hypergraph with independent edge probabilities.

        For each `(k, p)` entry in `edge_probs`, every candidate edge of size
        `k` is included independently with probability `p`. All included edges
        are labelled with `None`.

        Args:
            vertices: The vertex set. If an integer `i`, the vertex set is
                `{0, ..., i - 1}`. If an iterable, it must be reusable (not a
                single-use iterator) because it is traversed once per entry in
                `edge_probs` and again when constructing the hypergraph.
            edge_probs: Mapping from non-negative edge size to inclusion
                probability. Non-positive values mean edges of that size are
                never included and values at least 1 mean they are always
                included.

        Returns:
            A randomly generated `UndirectedHypergraph`.

        Raises:
            ValueError: If any key in `edge_probs` is negative.
        """

        if isinstance(vertices, int):
            vertices = range(vertices)

        edges = []
        for edge_size, edge_prob in edge_probs.items():
            for potential_edge in itertools.combinations(vertices, edge_size):
                if random.random() < edge_prob:
                    edges.append(potential_edge)
        labelled_edges: dict[Iterable[Hashable], Any] = dict.fromkeys(edges)
        return cls(vertices=vertices, labelled_edges=labelled_edges)
