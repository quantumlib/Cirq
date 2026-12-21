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

import datetime
from collections.abc import Sequence
from typing import cast, TYPE_CHECKING

import duet

import cirq
from cirq_google.api import v2
from cirq_google.engine import abstract_program, engine_client, engine_job
from cirq_google.serialization import circuit_serializer

if TYPE_CHECKING:
    from google.protobuf import any_pb2

    import cirq_google.cloud.quantum as quantum
    import cirq_google.engine.engine as engine_base


class EngineProgram(abstract_program.AbstractProgram):
    """A program created via the Quantum Engine API.

    This program wraps a Circuit with additional metadata used to
    schedule against the devices managed by Quantum Engine.

    Attributes:
        project_id: A project_id of the parent Google Cloud Project.
        program_id: Unique ID of the program within the parent project.
    """

    def __init__(
        self,
        project_id: str,
        program_id: str,
        context: engine_base.EngineContext,
        _program: quantum.QuantumProgram | None = None,
    ) -> None:
        """A job submitted to the engine.

        Args:
            project_id: A project_id of the parent Google Cloud Project.
            program_id: Unique ID of the program within the parent project.
            context: Engine configuration and context to use.
            _program: The optional current program state.
        """
        self.project_id = project_id
        self.program_id = program_id
        self.context = context
        self._program = _program
        self._proto: v2.program_pb2.Program | None = None

    async def run_sweep_async(
        self,
        processor_id: str,
        *,
        run_name: str = "",
        snapshot_id: str = "",
        device_config_name: str = "",
        job_id: str | None = None,
        params: cirq.Sweepable = None,
        repetitions: int = 1,
        description: str | None = None,
        labels: dict[str, str] | None = None,
    ) -> engine_job.EngineJob:
        """Runs the program on the QuantumEngine.

        In contrast to run, this runs across multiple parameter sweeps, and
        does not block until a result is returned.

        Args:
            processor_id: Processor id for running the program.
            run_name: A unique identifier representing an automation run for the
                specified processor. An Automation Run contains a collection of
                device configurations for a processor.
            snapshot_id: A unique identifier for an immutable snapshot reference.
                A snapshot contains a collection of device configurations for the
                processor.
            device_config_name: An identifier used to select the processor configuration
                utilized to run the job. A configuration identifies the set of
                available qubits, couplers, and supported gates in the processor.
            job_id: Optional job id to use. If this is not provided, a random id
                of the format 'job-################YYMMDD' will be generated,
                where # is alphanumeric and YYMMDD is the current year, month,
                and day.
            params: Parameters to run with the program.
            repetitions: The number of circuit repetitions to run.
            description: An optional description to set on the job.
            labels: Optional set of labels to set on the job.

        Returns:
            An EngineJob. If this is iterated over it returns a list of
            TrialResults, one for each parameter sweep.

        Raises:
            ValueError: If a processor id hasn't been specified to run the job
            ValueError: If  only one of `run_name` and `device_config_name` are specified.
            ValueError: If either `run_name` and `device_config_name` are set but
                `processor_id` is empty.
        """
        import cirq_google.engine.engine as engine_base

        if not job_id:
            job_id = engine_base._make_random_id('job-')
        sweeps = cirq.to_sweeps(params)
        run_context = self.context._serialize_run_context(sweeps, repetitions)

        created_job_id, job = await self.context.client.create_job_async(
            project_id=self.project_id,
            program_id=self.program_id,
            job_id=job_id,
            processor_id=processor_id,
            run_context=run_context,
            description=description,
            labels=labels,
            run_name=run_name,
            snapshot_id=snapshot_id,
            device_config_name=device_config_name,
        )
        return engine_job.EngineJob(
            self.project_id,
            self.program_id,
            created_job_id,
            self.context,
            job,
            sweeps=sweeps if self.context.omit_result_params else None,
        )

    run_sweep = duet.sync(run_sweep_async)

    async def run_async(
        self,
        processor_id: str,
        *,
        run_name: str = "",
        snapshot_id: str = "",
        device_config_name: str = "",
        job_id: str | None = None,
        param_resolver: cirq.ParamResolver = cirq.ParamResolver({}),
        repetitions: int = 1,
        description: str | None = None,
        labels: dict[str, str] | None = None,
    ) -> engine_job.EngineJob:
        """Runs the supplied Circuit via Quantum Engine.

        Args:
            processor_id: Processor id for running the program.
            run_name: A unique identifier representing an automation run for the
                specified processor. An Automation Run contains a collection of
                device configurations for a processor.
            snapshot_id: A unique identifier for an immutable snapshot reference.
                A snapshot contains a collection of device configurations for the
                processor.
            device_config_name: An identifier used to select the processor configuration
                utilized to run the job. A configuration identifies the set of
                available qubits, couplers, and supported gates in the processor.
            job_id: Optional job id to use. If this is not provided, a random id
                of the format 'job-################YYMMDD' will be generated,
                where # is alphanumeric and YYMMDD is the current year, month,
                and day.
            param_resolver: Parameters to run with the program.
            repetitions: The number of repetitions to simulate.
            description: An optional description to set on the job.
            labels: Optional set of labels to set on the job.

        Returns:
            An EngineJob. If this is iterated over it yields one EngineResult.

        Raises:
            ValueError: If a processor id hasn't been specified to run the job
            ValueError: If  only one of `run_name` and `device_config_name` are specified.
            ValueError: If either `run_name` and `device_config_name` are set but
                `processor_id` is empty.
        """
        return await self.run_sweep_async(
            job_id=job_id,
            params=[param_resolver],
            repetitions=repetitions,
            processor_id=processor_id,
            description=description,
            labels=labels,
            run_name=run_name,
            snapshot_id=snapshot_id,
            device_config_name=device_config_name,
        )

    run = duet.sync(run_async)

    def engine(self) -> engine_base.Engine:
        """Returns the parent Engine object.

        Returns:
            The program's parent Engine.
        """
        import cirq_google.engine.engine as engine_base

        return engine_base.Engine(self.project_id, context=self.context)

    def get_job(self, job_id: str) -> engine_job.EngineJob:
        """Returns an EngineJob for an existing Quantum Engine job.

        Args:
            job_id: Unique ID of the job within the parent program.

        Returns:
            A EngineJob for the job.
        """
        return engine_job.EngineJob(self.project_id, self.program_id, job_id, self.context)

    async def list_jobs_async(
        self,
        created_before: datetime.datetime | datetime.date | None = None,
        created_after: datetime.datetime | datetime.date | None = None,
        has_labels: dict[str, str] | None = None,
        execution_states: set[quantum.ExecutionStatus.State] | None = None,
    ) -> Sequence[engine_job.EngineJob]:
        """Returns the list of jobs for this program.

        Args:
            project_id: A project_id of the parent Google Cloud Project.
            program_id: Unique ID of the program within the parent project.
            created_after: retrieve jobs that were created after this date
                or time.
            created_before: retrieve jobs that were created after this date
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
        client = self.context.client
        response = await client.list_jobs_async(
            self.project_id,
            self.program_id,
            created_before=created_before,
            created_after=created_after,
            has_labels=has_labels,
            execution_states=execution_states,
        )
        return [
            engine_job.EngineJob(
                project_id=engine_client._ids_from_job_name(j.name)[0],
                program_id=engine_client._ids_from_job_name(j.name)[1],
                job_id=engine_client._ids_from_job_name(j.name)[2],
                context=self.context,
                _job=j,
            )
            for j in response
        ]

    list_jobs = duet.sync(list_jobs_async)

    def _inner_program(self) -> quantum.QuantumProgram:
        if self._program is None:
            self._program = self.context.client.get_program(self.project_id, self.program_id, False)
        return self._program

    def create_time(self) -> datetime.datetime:
        """Returns when the program was created."""
        return self._inner_program().create_time

    def update_time(self) -> datetime.datetime:
        """Returns when the program was last updated."""
        self._program = self.context.client.get_program(self.project_id, self.program_id, False)
        return self._program.update_time

    def description(self) -> str:
        """Returns the description of the program."""
        return self._inner_program().description

    async def set_description_async(self, description: str) -> EngineProgram:
        """Sets the description of the program.

        Params:
            description: The new description for the program.

        Returns:
             This EngineProgram.
        """
        self._program = await self.context.client.set_program_description_async(
            self.project_id, self.program_id, description
        )
        return self

    set_description = duet.sync(set_description_async)

    def labels(self) -> dict[str, str]:
        """Returns the labels of the program."""
        return dict(self._inner_program().labels)

    async def set_labels_async(self, labels: dict[str, str]) -> EngineProgram:
        """Sets (overwriting) the labels for a previously created quantum
        program.

        Params:
            labels: The entire set of new program labels.

        Returns:
             This EngineProgram.
        """
        self._program = await self.context.client.set_program_labels_async(
            self.project_id, self.program_id, labels
        )
        return self

    set_labels = duet.sync(set_labels_async)

    async def add_labels_async(self, labels: dict[str, str]) -> EngineProgram:
        """Adds new labels to a previously created quantum program.

        Params:
            labels: New labels to add to the existing program labels.

        Returns:
             This EngineProgram.
        """
        self._program = await self.context.client.add_program_labels_async(
            self.project_id, self.program_id, labels
        )
        return self

    add_labels = duet.sync(add_labels_async)

    async def remove_labels_async(self, keys: list[str]) -> EngineProgram:
        """Removes labels with given keys from the labels of a previously
        created quantum program.

        Params:
            label_keys: Label keys to remove from the existing program labels.

        Returns:
             This EngineProgram.
        """
        self._program = await self.context.client.remove_program_labels_async(
            self.project_id, self.program_id, keys
        )
        return self

    remove_labels = duet.sync(remove_labels_async)

    async def _get_proto_async(self) -> v2.program_pb2.Program:
        if self._proto is None:
            if self._program is None or not self._program.code or not self._program.code.type_url:
                self._program = await self.context.client.get_program_async(
                    self.project_id, self.program_id, True
                )
            self._proto = _deserialize_to_proto(self._program.code)
        return self._proto

    async def is_batch_async(self) -> bool:
        """Returns True if the program is a batch program."""
        proto = await self._get_proto_async()
        return len(proto.keyed_circuits) > 0

    is_batch = duet.sync(is_batch_async)

    async def get_circuit_async(self, circuit_num: int | str | None = None) -> cirq.Circuit:
        """Returns the cirq Circuit for the Quantum Engine program. This is only
        supported if the program was created with the V2 protos.

        Args:
            circuit_num: if this is a multi-circuit program, the index or key of the circuit
                to return.  For integer indices, this argument is zero-indexed with negative
                values indexing from the end of the list. For string keys, this looks up
                the circuit by its key in a mapped program.

        Returns:
            The program's cirq Circuit.
        """
        proto = await self._get_proto_async()
        is_batch = await self.is_batch_async()

        if circuit_num is None:
            if is_batch:
                raise ValueError(
                    f"Program {self.program_id} is a batch program containing "
                    f"{len(proto.keyed_circuits)} circuits. "
                    "Please specify `circuit_num` to get a specific circuit, "
                    "or use `get_circuits()` to get all of them."
                )
            return circuit_serializer.CIRCUIT_SERIALIZER.deserialize(proto)

        if not is_batch:
            if isinstance(circuit_num, str):
                raise KeyError(
                    f"Program {self.program_id} is not a batch program, "
                    f"cannot index '{circuit_num}'"
                )
            if circuit_num != 0 and circuit_num != -1:
                raise IndexError(
                    f"Program {self.program_id} is not a batch program, cannot index {circuit_num}"
                )
            return circuit_serializer.CIRCUIT_SERIALIZER.deserialize(proto)

        deserialized = circuit_serializer.CIRCUIT_SERIALIZER.deserialize_multi_program(proto)
        if isinstance(circuit_num, str):
            if circuit_num:
                for key, _, circuit in deserialized:
                    if key == circuit_num:
                        return cast(cirq.Circuit, circuit)
            raise KeyError(
                f"Circuit key '{circuit_num}' not found in batch program {self.program_id}."
            )

        try:
            return cast(cirq.Circuit, deserialized[circuit_num][2])
        except IndexError:
            raise IndexError(
                f"Index {circuit_num} out of range for batch program {self.program_id} "
                f"of size {len(deserialized)}."
            )

    get_circuit = duet.sync(get_circuit_async)

    async def get_circuits_async(self) -> list[cirq.Circuit]:
        """Returns all the cirq Circuits for the Quantum Engine program."""
        proto = await self._get_proto_async()
        serializer = circuit_serializer.CIRCUIT_SERIALIZER
        if not await self.is_batch_async():
            return [serializer.deserialize(proto)]

        deserialized = serializer.deserialize_multi_program(proto)
        return [cast(cirq.Circuit, triple[2]) for triple in deserialized]

    get_circuits = duet.sync(get_circuits_async)

    async def get_mapped_circuits_async(self) -> dict[str, cirq.Circuit]:
        """Returns all the cirq Circuits for a mapped batch program.

        Returns:
            A dictionary mapping circuit keys to cirq Circuits.

        Raises:
            ValueError: if the program is not a batch program or does not have circuit keys.
        """
        if not await self.is_batch_async():
            raise ValueError(f"Program {self.program_id} is not a batch program.")
        proto = await self._get_proto_async()
        if not all(kc.key for kc in proto.keyed_circuits) or len(proto.keyed_circuits) == 0:
            raise ValueError(f"Program {self.program_id} does not have circuit keys.")
        serializer = circuit_serializer.CIRCUIT_SERIALIZER
        deserialized = serializer.deserialize_multi_program(proto)
        return {triple[0]: cast(cirq.Circuit, triple[2]) for triple in deserialized}

    get_mapped_circuits = duet.sync(get_mapped_circuits_async)

    async def batch_size_async(self) -> int:
        """Returns the number of programs in a batch program.

        Raises:
            ValueError: if the program created was not a batch program.
        """
        proto = await self._get_proto_async()
        if not await self.is_batch_async():
            raise ValueError(f"Program {self.program_id} is not a batch program.")
        return len(proto.keyed_circuits)

    batch_size = duet.sync(batch_size_async)

    async def batch_keys_async(self) -> Sequence[str]:
        """Returns the keys for circuits in a batch program.

        Raises:
            ValueError: if the program created was not a batch program.
        """
        proto = await self._get_proto_async()
        if not await self.is_batch_async():
            raise ValueError(f"Program {self.program_id} is not a batch program.")
        return [kc.key for kc in proto.keyed_circuits]

    batch_keys = duet.sync(batch_keys_async)

    async def delete_async(self, delete_jobs: bool = False) -> None:
        """Deletes a previously created quantum program.

        Params:
            delete_jobs: If True will delete all the program's jobs, other this
                will fail if the program contains any jobs.
        """
        await self.context.client.delete_program_async(
            self.project_id, self.program_id, delete_jobs=delete_jobs
        )

    delete = duet.sync(delete_async)

    async def delete_job_async(self, job_id: str) -> None:
        """Deletes the job and result, if any."""
        await self.context.client.delete_job_async(self.project_id, self.program_id, job_id)

    delete_job = duet.sync(delete_job_async)

    def __str__(self) -> str:
        return f'EngineProgram(project_id=\'{self.project_id}\', program_id=\'{self.program_id}\')'


def _deserialize_to_proto(code: any_pb2.Any) -> v2.program_pb2.Program:
    import cirq_google.engine.engine as engine_base

    code_type = code.type_url[len(engine_base.TYPE_PREFIX) :]
    if code_type == 'cirq.google.api.v1.Program' or code_type == 'cirq.api.google.v1.Program':
        raise ValueError('deserializing a v1 Program is not supported')
    elif code_type == 'cirq.google.api.v2.Program' or code_type == 'cirq.api.google.v2.Program':
        return v2.program_pb2.Program.FromString(code.value)

    raise ValueError(f'unsupported program type: {code_type}')


def _deserialize_program(code: any_pb2.Any, circuit_num: int | str | None = None) -> cirq.Circuit:
    program = _deserialize_to_proto(code)
    serializer = circuit_serializer.CIRCUIT_SERIALIZER
    if circuit_num is not None:
        deserialized = serializer.deserialize_multi_program(program)
        if isinstance(circuit_num, str):
            if not circuit_num:
                raise KeyError("Empty circuit key not found in batch program.")
            for key, _, circuit in deserialized:
                if key == circuit_num:
                    return cast(cirq.Circuit, circuit)
            raise KeyError(f"Circuit key '{circuit_num}' not found in batch program")
        try:
            return cast(cirq.Circuit, deserialized[circuit_num][2])
        except IndexError:
            raise IndexError(f"Index {circuit_num} out of range for batch program.")
    return serializer.deserialize(program)
