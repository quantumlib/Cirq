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

from __future__ import annotations

import copy
import datetime
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import duet

from cirq_google.engine.abstract_program import AbstractProgram

if TYPE_CHECKING:
    import cirq
    import cirq_google.cloud.quantum as quantum
    from cirq_google.engine.abstract_local_engine import AbstractLocalEngine
    from cirq_google.engine.abstract_local_job import AbstractLocalJob


class AbstractLocalProgram(AbstractProgram):
    """A quantum program designed for local in-memory computation.

    This implements all the methods in `AbstractProgram` using
    in-memory objects.  Labels, descriptions, and time are all
    stored using dictionaries.

    This is a partially implemented instance.  Inheritors will still
    need to implement abstract methods.
    """

    def __init__(
        self,
        circuits: list[cirq.Circuit] | Mapping[str, cirq.Circuit],
        engine: AbstractLocalEngine,
        batch_keys: list[str] | None = None,
    ):
        if not circuits:
            raise ValueError('No circuits provided to program.')
        self._create_time = datetime.datetime.now()
        self._update_time = datetime.datetime.now()
        self._description = ''
        self._labels: dict[str, str] = {}
        self._engine = engine
        self._jobs: dict[str, AbstractLocalJob] = {}
        if isinstance(circuits, Mapping):
            if batch_keys is not None:
                raise ValueError("batch_keys is not used if a circuit mapping is provided.")
            if not all(circuits.keys()):
                raise ValueError("Empty key provided in program.")
            self._batch_keys: list[str] | None = list(circuits.keys())
            self._circuits: list[cirq.Circuit] = list(circuits.values())
        else:
            self._batch_keys = batch_keys
            self._circuits = list(circuits)
            if batch_keys:
                if len(batch_keys) != len(circuits):
                    raise ValueError(
                        f"Mismatched circuits ({len(circuits)}) and keys ({len(batch_keys)})."
                    )
                if len(set(batch_keys)) != len(batch_keys):
                    raise ValueError(f"Duplicate keys provided in program. {batch_keys}")
                if any(not key for key in batch_keys):
                    raise ValueError("Empty key provided in program.")

    def engine(self) -> AbstractLocalEngine:
        """Returns the parent Engine object.

        Returns:
            The program's parent Engine.
        """
        return self._engine

    def add_job(self, job_id: str, job: AbstractLocalJob) -> None:
        self._jobs[job_id] = job

    def get_job(self, job_id: str) -> AbstractLocalJob:
        """Returns an AbstractLocalJob for an existing Quantum Engine job.

        Args:
            job_id: Unique ID of the job within the parent program.

        Returns:
            An AbstractLocalJob for this program.

        Raises:
            KeyError: if job is not found.
        """
        if job_id in self._jobs:
            return self._jobs[job_id]
        raise KeyError(f'job {job_id} not found')

    def list_jobs(
        self,
        created_before: datetime.datetime | datetime.date | None = None,
        created_after: datetime.datetime | datetime.date | None = None,
        has_labels: dict[str, str] | None = None,
        execution_states: set[quantum.ExecutionStatus.State] | None = None,
    ) -> Sequence[AbstractLocalJob]:
        """Returns the list of jobs for this program.

        Args:
            created_after: retrieve jobs that were created after this date
                or time.
            created_before: retrieve jobs that were created before this date
                or time.
            has_labels: retrieve jobs that have labels on them specified by
                this dict. If the value is set to `*`, filters having the label
                regardless of the label value will be filtered. For example, to
                query programs that have the shape label and have the color
                label with value red can be queried using

                {'color': 'red', 'shape':'*'}

            execution_states: retrieve jobs that have an execution state  that
                is contained in `execution_states`. See
                `quantum.ExecutionStatus.State` enum for accepted values.
        """
        job_list = []
        for job in self._jobs.values():
            if created_before and job.create_time() > created_before:
                continue
            if created_after and job.create_time() < created_after:
                continue
            if execution_states:
                if job.execution_status() not in execution_states:
                    continue
            if has_labels:
                job_labels = job.labels()
                if not all(
                    label in job_labels and job_labels[label] == has_labels[label]
                    for label in has_labels
                ):
                    continue
            job_list.append(job)
        return job_list

    def create_time(self) -> datetime.datetime:
        """Returns when the program was created."""
        return self._create_time

    def update_time(self) -> datetime.datetime:
        """Returns when the program was last updated."""
        return self._update_time

    def description(self) -> str:
        """Returns the description of the program."""
        return self._description

    def set_description(self, description: str) -> AbstractProgram:
        """Sets the description of the program.

        Params:
            description: The new description for the program.

        Returns:
             This AbstractProgram.
        """
        self._description = description
        return self

    def labels(self) -> dict[str, str]:
        """Returns the labels of the program."""
        return copy.copy(self._labels)

    def set_labels(self, labels: dict[str, str]) -> AbstractProgram:
        """Sets (overwriting) the labels for a previously created quantum
        program.

        Params:
            labels: The entire set of new program labels.

        Returns:
             This AbstractProgram.
        """
        self._labels = copy.copy(labels)
        return self

    def add_labels(self, labels: dict[str, str]) -> AbstractProgram:
        """Adds new labels to a previously created quantum program.

        Params:
            labels: New labels to add to the existing program labels.

        Returns:
             This AbstractProgram.
        """
        for key in labels:
            self._labels[key] = labels[key]
        return self

    def remove_labels(self, keys: list[str]) -> AbstractProgram:
        """Removes labels with given keys from the labels of a previously
        created quantum program.

        Params:
            label_keys: Label keys to remove from the existing program labels.

        Returns:
             This AbstractProgram.
        """
        for key in keys:
            del self._labels[key]
        return self

    def get_circuit(self, circuit_num: int | str | None = None) -> cirq.Circuit:
        """Returns the cirq Circuit for the program. This is only
        supported if the program was created with the V2 protos.

        Args:
            circuit_num: if this is a multi-circuit program, the index or key of the circuit
                to return. For integer indices, this argument is zero-indexed with negative
                values indexing from the end of the list. For string keys, this looks up
                the circuit by its key in a mapped program.

        Returns:
            The program's cirq Circuit.

        Raises:
            ValueError: If called with an int for a non-batch program.
            KeyError: If called with a string that is not in a mapping.
            IndexError: If called with an int larger than the size of the batch.
        """
        if circuit_num is None:
            if self.is_batch():
                raise ValueError(
                    f"This program is a batch program containing {len(self._circuits)} circuits. "
                    "Please specify `circuit_num` to get a specific circuit, "
                    "or use `get_circuits()` to get all of them."
                )
            return self._circuits[0]
        if isinstance(circuit_num, str):
            if self._batch_keys is not None and circuit_num in self._batch_keys:
                return self._circuits[self._batch_keys.index(circuit_num)]
            raise KeyError(f"Circuit key '{circuit_num}' not found in program.")
        try:
            return self._circuits[circuit_num]
        except IndexError:
            raise IndexError(
                f"Index {circuit_num} out of range for batch program of size {len(self._circuits)}."
            )

    def get_circuits(self) -> list[cirq.Circuit]:
        """Returns all the cirq Circuits for the program."""
        return self._circuits.copy()

    def get_mapped_circuits(self) -> dict[str, cirq.Circuit]:
        """Returns all the cirq Circuits for a mapped program batch.

        Returns:
            A dictionary mapping circuit keys to cirq Circuits.

        Raises:
            ValueError: If called for a non-batch program or if keys were not specified.
        """
        if not self.is_batch():
            raise ValueError("get_mapped_circuits called for a non-batch program.")
        if self._batch_keys is None or any(not k for k in self._batch_keys):
            raise ValueError("get_mapped_circuits called for a batch program without circuit keys.")
        return dict(zip(self._batch_keys, self._circuits))

    def is_batch(self) -> bool:
        """Returns True if the program is a batch program."""
        return self._batch_keys is not None or len(self._circuits) > 1

    def batch_size(self) -> int:
        """Returns the number of programs in a batch program.

        Raises:
            ValueError: if the program created was not a batch program.
        """
        if not self.is_batch():
            raise ValueError("This program is not a batch program.")
        return len(self._circuits)

    async def batch_keys_async(self) -> Sequence[str]:
        """Returns the keys for circuits in a batch program.

        Raises:
            ValueError: if the program created was not a batch program.
        """
        if not self.is_batch():
            raise ValueError("This program is not a batch program.")
        if self._batch_keys is not None:
            return self._batch_keys.copy()
        return [''] * len(self._circuits)

    batch_keys = duet.sync(batch_keys_async)
