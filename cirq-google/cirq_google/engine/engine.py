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
"""Classes for running against Google's Quantum Cloud Service.

As an example, to run a circuit against the xmon simulator on the cloud,
    engine = cirq_google.Engine(project_id='my-project-id')
    program = engine.create_program(circuit)
    result0 = program.run(params=params0, repetitions=10)
    result1 = program.run(params=params1, repetitions=10)

In order to run on must have access to the Quantum Engine API. Access to this
API is (as of June 22, 2018) restricted to invitation only.
"""

from __future__ import annotations

import datetime
import enum
import random
import string
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from typing import TYPE_CHECKING, TypeVar

import duet
import google.auth

import cirq
from cirq import _compat
from cirq_google.api import v2
from cirq_google.engine import (
    abstract_engine,
    abstract_program,
    engine_client,
    engine_job,
    engine_processor,
    engine_program,
    processor_config,
    util,
)
from cirq_google.engine.processor_config import Run
from cirq_google.serialization import CIRCUIT_SERIALIZER, CircuitSerializer

if TYPE_CHECKING:
    import stim
    from google.protobuf import any_pb2

    import cirq_google
    from cirq_google.cloud import quantum

TYPE_PREFIX = 'type.googleapis.com/'

_R = TypeVar('_R')


class ProtoVersion(enum.Enum):
    """Protocol buffer version to use for requests to the quantum engine."""

    UNDEFINED = 0
    V1 = 1
    V2 = 2


def _make_random_id(prefix: str, length: int = 16):
    random_digits = [random.choice(string.ascii_uppercase + string.digits) for _ in range(length)]
    suffix = ''.join(random_digits)
    suffix += datetime.datetime.now().strftime('%y%m%d-%H%M%S')
    return f'{prefix}{suffix}'


@cirq.value_equality
class EngineContext:
    """Context for running against the Quantum Engine API. Most users should
    simply create an Engine object instead of working with one of these
    directly."""

    def __init__(
        self,
        proto_version: ProtoVersion | None = None,
        service_args: dict | None = None,
        verbose: bool | None = None,
        client: engine_client.EngineClient | None = None,
        timeout: int | None = None,
        serializer: CircuitSerializer = CIRCUIT_SERIALIZER,
        # TODO(#5996) Remove enable_streaming once the feature is stable.
        enable_streaming: bool = True,
        compress_run_context: bool = False,
        omit_result_params: bool = False,
    ) -> None:
        """Context and client for using Quantum Engine.

        Args:
            proto_version: The version of cirq protos to use. If None, then
                ProtoVersion.V2 will be used.
            service_args: A dictionary of arguments that can be used to
                configure options on the underlying client.
            verbose: Suppresses stderr messages when set to False. Default is
                true.
            client: The engine client to use, if not supplied one will be
                created.
            timeout: Timeout for polling for results, in seconds.  Default is
                to never timeout.
            serializer: Used to serialize circuits when running jobs.
            enable_streaming: Feature gate for making Quantum Engine requests using the stream RPC.
                If True, the Quantum Engine streaming RPC is used for creating jobs
                and getting results. Otherwise, unary RPCs are used.
            compress_run_context:  If true, the run context (i.e. sweep information)
                will be compressed using gzip in transit.  This will save on data transfer size
                but will add a small overhead client-side.
            omit_result_params: If true, asks the server to omit
                `ParameterizedResult.params.assignments` in the returned `Result`
                proto and reconstructs them client-side from the sweep.

        Raises:
            ValueError: If either `service_args` and `verbose` were supplied
                or `client` was supplied, or if proto version 1 is specified.
        """
        if (service_args or verbose) and client:
            raise ValueError('either specify service_args and verbose or client')

        self.proto_version = proto_version or ProtoVersion.V2
        if self.proto_version == ProtoVersion.V1:
            raise ValueError('ProtoVersion V1 no longer supported')
        self.serializer = serializer
        self.enable_streaming = enable_streaming
        self.compress_run_context = compress_run_context
        self.omit_result_params = omit_result_params

        if not client:
            client = engine_client.EngineClient(service_args=service_args, verbose=verbose)
        self.client = client
        self.timeout = timeout

    def copy(self) -> EngineContext:
        return EngineContext(
            proto_version=self.proto_version,
            client=self.client,
            timeout=self.timeout,
            serializer=self.serializer,
            enable_streaming=self.enable_streaming,
            compress_run_context=self.compress_run_context,
            omit_result_params=self.omit_result_params,
        )

    def _value_equality_values_(self):
        return self.proto_version, self.client

    def _serialize_program(self, program: cirq.AbstractCircuit) -> any_pb2.Any:
        if not isinstance(program, cirq.AbstractCircuit):
            raise TypeError(f'Unrecognized program type: {type(program)}')
        if self.proto_version != ProtoVersion.V2:
            raise ValueError(f'invalid program proto version: {self.proto_version}')
        return util.pack_any(self.serializer.serialize(program))

    def _serialize_multi_program(
        self, programs: Sequence[cirq.AbstractCircuit] | Mapping[str, cirq.AbstractCircuit]
    ) -> any_pb2.Any:
        if isinstance(programs, Mapping):
            if any(not isinstance(value, cirq.AbstractCircuit) for value in programs.values()):
                raise TypeError(f'Unrecognized program type: {type(programs)}')
        elif isinstance(programs, Sequence):
            if any(not isinstance(value, cirq.AbstractCircuit) for value in programs):
                raise TypeError(f'Unrecognized program type: {type(programs)}')
        else:
            raise TypeError(f'Unrecognized program type: {type(programs)}')

        if self.proto_version != ProtoVersion.V2:
            raise ValueError(f'invalid program proto version: {self.proto_version}')
        return util.pack_any(self.serializer.serialize_multi_program(programs))

    def _serialize_run_context(self, sweeps: cirq.Sweepable, repetitions: int) -> any_pb2.Any:
        if self.proto_version != ProtoVersion.V2:
            raise ValueError(f'invalid run context proto version: {self.proto_version}')
        return util.pack_any(
            v2.run_context_to_proto(
                sweeps,
                repetitions,
                compress_proto=self.compress_run_context,
                omit_result_params=self.omit_result_params,
            )
        )


class Engine(abstract_engine.AbstractEngine):
    """Runs programs via the Quantum Engine API.

    This class has methods for creating programs and jobs that execute on
    Quantum Engine:

    *   create_program
    *   run
    *   run_sweep

    Another set of methods return information about programs and jobs that
    have been previously created on the Quantum Engine, as well as metadata
    about available processors:

    *   get_program
    *   list_processors
    *   get_processor
    *   list_jobs
    *   get_job

    """

    def __init__(
        self,
        project_id: str,
        proto_version: ProtoVersion | None = None,
        service_args: dict | None = None,
        verbose: bool | None = None,
        timeout: int | None = None,
        context: EngineContext | None = None,
        compress_run_context: bool = False,
    ) -> None:
        """Supports creating and running programs against the Quantum Engine.

        Args:
            project_id: A project_id string of the Google Cloud Project to use.
                API interactions will be attributed to this project and any
                resources created will be owned by the project. See
                https://cloud.google.com/resource-manager/docs/creating-managing-projects#identifying_projects
            proto_version: The version of cirq protos to use. If None, then
                ProtoVersion.V2 will be used.
            service_args: A dictionary of arguments that can be used to
                configure options on the underlying client.
            verbose: Suppresses stderr messages when set to False. Default is
                true.
            timeout: Timeout for polling for results, in seconds.  Default is
                to never timeout.
            context: Engine configuration and context to use. For most users
                this should never be specified.
            compress_run_context:  If true, the run context (i.e. sweep information
                will be compressed using gzip in transit.  This will save on data transfer size
                but will add a small overhead client-side.

        Raises:
            ValueError: If context is provided and one of proto_version, service_args, or verbose.
        """
        if context and (proto_version or service_args or verbose):
            raise ValueError('Either provide context or proto_version, service_args and verbose.')

        self.project_id = project_id
        if not context:
            context = EngineContext(
                proto_version=proto_version,
                service_args=service_args,
                verbose=verbose,
                timeout=timeout,
                compress_run_context=compress_run_context,
            )
        self.context = context

    def __str__(self) -> str:
        return f'Engine(project_id={self.project_id!r})'

    @_compat.deprecated(
        deadline='v1.9',
        fix='Use Engine.run_sweep() to get a non-blocking EngineJob, or use '
        'Engine.get_sampler(processor_id).run() to block and get a Result.',
    )
    def run(
        self,
        program: cirq.AbstractCircuit,
        processor_id: str,
        program_id: str | None = None,
        job_id: str | None = None,
        param_resolver: cirq.ParamResolver = cirq.ParamResolver({}),
        repetitions: int = 1,
        program_description: str | None = None,
        program_labels: dict[str, str] | None = None,
        job_description: str | None = None,
        job_labels: dict[str, str] | None = None,
        *,
        run_name: str = "",
        snapshot_id: str = "",
        device_config_name: str = "",
    ) -> cirq.Result:
        """Runs the supplied Circuit via Quantum Engine.

        Args:
            program: The Circuit to execute. If a circuit is
                provided, a moment by moment schedule will be used.
            program_id: A user-provided identifier for the program. This must
                be unique within the Google Cloud project being used. If this
                parameter is not provided, a random id of the format
                'prog-################YYMMDD' will be generated, where # is
                alphanumeric and YYMMDD is the current year, month, and day.
            job_id: Job identifier to use. If this is not provided, a random id
                of the format 'job-################YYMMDD' will be generated,
                where # is alphanumeric and YYMMDD is the current year, month,
                and day.
            param_resolver: Parameters to run with the program.
            repetitions: The number of repetitions to simulate.
            program_description: An optional description to set on the program.
            program_labels: Optional set of labels to set on the program.
            job_description: An optional description to set on the job.
            job_labels: Optional set of labels to set on the job.
            processor_id: Processor id for running the program.
            run_name: A unique identifier representing an automation run for the
                specified processor. An Automation Run contains a collection of
                device configurations for a processor. If specified, `processor_id`
                is required to be set.
            snapshot_id: A unique identifier for an immutable snapshot reference.
                A snapshot contains a collection of device configurations for the
                processor.
            device_config_name: An identifier used to select the processor configuration
                utilized to run the job. A configuration identifies the set of
                available qubits, couplers, and supported gates in the processor.
                If specified, `processor_id` is required to be set.

        Returns:
            A single Result for this run.

        Raises:
            ValueError: If no gate set is provided.
            ValueError: If only one of `run_name` and `device_config_name` are specified.
            ValueError: If either `run_name` and `device_config_name` are set but
                `processor_id` is empty.
        """
        results = list(
            self.run_sweep(
                program=program,
                program_id=program_id,
                job_id=job_id,
                params=[param_resolver],
                repetitions=repetitions,
                processor_id=processor_id,
                program_description=program_description,
                program_labels=program_labels,
                job_description=job_description,
                job_labels=job_labels,
                run_name=run_name,
                snapshot_id=snapshot_id,
                device_config_name=device_config_name,
            )
        )
        return results[0]

    async def run_sweep_async(
        self,
        program: (
            cirq.AbstractCircuit
            | Sequence[cirq.AbstractCircuit]
            | Mapping[str, cirq.AbstractCircuit]
        ),
        processor_id: str,
        program_id: str | None = None,
        job_id: str | None = None,
        params: cirq.Sweepable = None,
        repetitions: int = 1,
        program_description: str | None = None,
        program_labels: dict[str, str] | None = None,
        job_description: str | None = None,
        job_labels: dict[str, str] | None = None,
        *,
        run_name: str = "",
        snapshot_id: str = "",
        device_config_name: str = "",
    ) -> engine_job.EngineJob:
        """Runs the supplied Circuit via Quantum Engine.

        In contrast to run, this runs across multiple parameter sweeps, and
        does not block until a result is returned.

        Args:
            program: The Circuit to execute. If a circuit is
                provided, a moment by moment schedule will be used.
                A list or mapping of programs can also be provided.
                These will be executed as KeyedCircuits.
            program_id: A user-provided identifier for the program. This must
                be unique within the Google Cloud project being used. If this
                parameter is not provided, a random id of the format
                'prog-################YYMMDD' will be generated, where # is
                alphanumeric and YYMMDD is the current year, month, and day.
            job_id: Job identifier to use. If this is not provided, a random id
                of the format 'job-################YYMMDD' will be generated,
                where # is alphanumeric and YYMMDD is the current year, month,
                and day.
            params: Parameters to run with the program.
            repetitions: The number of circuit repetitions to run.
            program_description: An optional description to set on the program.
            program_labels: Optional set of labels to set on the program.
            job_description: An optional description to set on the job.
            job_labels: Optional set of labels to set on the job.
            processor_id: Processor id for running the program.
            run_name: A unique identifier representing an automation run for the
                specified processor. An Automation Run contains a collection of
                device configurations for a processor. If specified, `processor_id`
                is required to be set.
            snapshot_id: A unique identifier for an immutable snapshot reference.
                A snapshot contains a collection of device configurations for the
                processor.
            device_config_name: An identifier used to select the processor configuration
                utilized to run the job. A configuration identifies the set of
                available qubits, couplers, and supported gates in the processor.
                If specified, `processor_id` is required to be set.

        Returns:
            An EngineJob. If this is iterated over it returns a list of
            TrialResults, one for each parameter sweep.

        Raises:
            ValueError: If no gate set is provided.
            ValueError: If  only one of `run_name` and `device_config_name` are specified.
            ValueError: If either `run_name` and `device_config_name` are set but
                `processor_id` is empty.
        """

        sweeps = cirq.to_sweeps(params)

        async def create_program_and_job() -> engine_job.EngineJob:
            try:
                engine_program = await self.create_program_async(
                    program, program_id, description=program_description, labels=program_labels
                )
            except engine_client.EngineException as ee:
                if ee.code == HTTPStatus.CONFLICT:
                    if not program_id:
                        # Randomly-assigned ID collided with existing
                        raise
                    # If the program was already created, move on to job creation.
                    engine_program = self.get_program(program_id)
                else:
                    raise

            return await engine_program.run_sweep_async(
                job_id=job_id,
                params=sweeps,
                repetitions=repetitions,
                processor_id=processor_id,
                description=job_description,
                labels=job_labels,
                run_name=run_name,
                snapshot_id=snapshot_id,
                device_config_name=device_config_name,
            )

        if self.context.enable_streaming:
            if not program_id:
                program_id = _make_random_id('prog-')
            if not job_id:
                job_id = _make_random_id('job-')
            run_context = self.context._serialize_run_context(sweeps, repetitions)

            if isinstance(program, cirq.AbstractCircuit):
                code = self.context._serialize_program(program)
            else:
                code = self.context._serialize_multi_program(program)

            job_result_future = self.context.client.run_job_over_stream(
                project_id=self.project_id,
                program_id=str(program_id),
                program_description=program_description,
                program_labels=program_labels,
                code=code,
                job_id=str(job_id),
                run_context=run_context,
                job_description=job_description,
                job_labels=job_labels,
                processor_id=processor_id,
                run_name=run_name,
                snapshot_id=snapshot_id,
                device_config_name=device_config_name,
            )
            return engine_job.EngineJob(
                self.project_id,
                str(program_id),
                str(job_id),
                self.context,
                job_result_future=job_result_future,
                recreate_job=create_program_and_job,
                sweeps=sweeps if self.context.omit_result_params else None,
            )

        return await create_program_and_job()

    run_sweep = duet.sync(run_sweep_async)

    async def create_program_async(
        self,
        program: (
            cirq.AbstractCircuit
            | Sequence[cirq.AbstractCircuit]
            | Mapping[str, cirq.AbstractCircuit]
        ),
        program_id: str | None = None,
        description: str | None = None,
        labels: dict[str, str] | None = None,
    ) -> engine_program.EngineProgram:
        """Wraps a circuit or batch of circuits for use with the Quantum Engine.

        Args:
            program: The circuit or circuits to execute. Can either be a single
                circuit, a sequence of circuits, or a mapping from string keys to circuits.
            program_id: A user-provided identifier for the program. This must be
                unique within the Google Cloud project being used. If this
                parameter is not provided, a random id of the format
                'prog-################YYMMDD' will be generated, where # is
                alphanumeric and YYMMDD is the current year, month, and day.
            description: An optional description to set on the program.
            labels: Optional set of labels to set on the program.

        Returns:
            A EngineProgram for the newly created program.

        Raises:
            ValueError: If no gate set is provided.
        """
        if not program_id:
            program_id = _make_random_id('prog-')

        if isinstance(program, cirq.AbstractCircuit):
            code = self.context._serialize_program(program)
        else:
            code = self.context._serialize_multi_program(program)

        new_program_id, new_program = await self.context.client.create_program_async(
            self.project_id, program_id, code=code, description=description, labels=labels
        )

        return engine_program.EngineProgram(
            self.project_id, new_program_id, self.context, new_program
        )

    create_program = duet.sync(create_program_async)

    def get_program(self, program_id: str) -> engine_program.EngineProgram:
        """Returns an EngineProgram for an existing Quantum Engine program.

        Args:
            program_id: Unique ID of the program within the parent project.

        Returns:
            The EngineProgram for the program.
        """
        return engine_program.EngineProgram(self.project_id, program_id, self.context)

    async def get_job_async(self, job_id: str) -> engine_job.EngineJob:
        """Returns an EngineJob for an existing Quantum Engine job.

        Args:
            job_id: Unique ID of the job within the parent project.

        Returns:
            The EngineJob if the job_id mapped to a real job.

        Raises:
            ValueError: If the job_id does not map to a real job.
        """
        all_jobs = await self.list_jobs_async()
        for job in all_jobs:
            if job.job_id == job_id:
                return job
        raise ValueError(f'No job with id {job_id} found in list of jobs')

    get_job = duet.sync(get_job_async)

    async def list_programs_async(
        self,
        created_before: datetime.datetime | datetime.date | None = None,
        created_after: datetime.datetime | datetime.date | None = None,
        has_labels: dict[str, str] | None = None,
    ) -> list[abstract_program.AbstractProgram]:
        """Returns a list of previously executed quantum programs.

        Args:
            created_after: retrieve programs that were created after this date
                or time.
            created_before: retrieve programs that were created after this date
                or time.
            has_labels: retrieve programs that have labels on them specified by
                this dict. If the value is set to `*`, filters having the label
                regardless of the label value will be filtered. For example, to
                query programs that have the shape label and have the color
                label with value red can be queried using
                `{'color: red', 'shape:*'}`
        """

        client = self.context.client
        response = await client.list_programs_async(
            self.project_id,
            created_before=created_before,
            created_after=created_after,
            has_labels=has_labels,
        )
        return [
            engine_program.EngineProgram(
                project_id=engine_client._ids_from_program_name(p.name)[0],
                program_id=engine_client._ids_from_program_name(p.name)[1],
                _program=p,
                context=self.context,
            )
            for p in response
        ]

    list_programs = duet.sync(list_programs_async)

    async def list_jobs_async(
        self,
        created_before: datetime.datetime | datetime.date | None = None,
        created_after: datetime.datetime | datetime.date | None = None,
        has_labels: dict[str, str] | None = None,
        execution_states: set[quantum.ExecutionStatus.State] | None = None,
    ):
        """Returns the list of jobs in the project.

        All historical jobs can be retrieved using this method and filtering
        options are available too, to narrow down the search based on:
          * creation time
          * job labels
          * execution states

        Args:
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
            None,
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

    async def list_processors_async(self) -> list[engine_processor.EngineProcessor]:
        """Returns a list of Processors that the user has visibility to in the
        current Engine project. The names of these processors are used to
        identify devices when scheduling jobs and gathering calibration metrics.

        Returns:
            A list of EngineProcessors to access status, device and calibration
            information.
        """
        response = await self.context.client.list_processors_async(self.project_id)
        return [
            engine_processor.EngineProcessor(
                self.project_id, engine_client._ids_from_processor_name(p.name)[1], self.context, p
            )
            for p in response
        ]

    list_processors = duet.sync(list_processors_async)

    def get_processor(self, processor_id: str) -> engine_processor.EngineProcessor:
        """Returns an EngineProcessor for a Quantum Engine processor.

        Args:
            processor_id: The processor unique identifier.

        Returns:
            A EngineProcessor for the processor.
        """
        return engine_processor.EngineProcessor(self.project_id, processor_id, self.context)

    def get_sampler(
        self,
        processor_id: str | list[str],
        device_config_name: str | None = None,
        device_config_revision: processor_config.DeviceConfigRevision | None = None,
        max_concurrent_jobs: int = 100,
        circuits_per_job: int = 100,
    ) -> cirq_google.ProcessorSampler:
        """Returns a sampler backed by the engine.

        Args:
            processor_id: String identifier of which processor should be used to sample.
            device_config_name: An identifier used to select the processor configuration
                utilized to run the job. A configuration identifies the set of
                available qubits, couplers, and supported gates in the processor.
            device_config_revision: Specifies either the snapshot_id or the run_name.
            max_concurrent_jobs: The maximum number of jobs to be sent
                concurrently to the Engine. This client-side throttle can be
                used to proactively reduce load to the backends and avoid quota
                violations when pipelining circuit executions.
            circuits_per_job: If set to greater than 1, this will batch multiple
                circuits within the same API call when calling run_batch() or
                run_batch_async() up to a maximum of `circuits_per_job`.
                Defaults to 100. Set to 1 to submit one circuit per job.
                Note that actual hardware execution order is not guaranteed
                if circuits_per_job > 1. (For instance, the hardware may run
                all circuits for the first sweep point, then the second point, etc.).

        Returns:
            A `cirq.Sampler` instance (specifically a `engine_sampler.ProcessorSampler`
            that will send circuits to the Quantum Computing Service
            when sampled.

        Raises:
            ValueError: if a list of processors is provided.  This is no longer supported.
        """
        if not isinstance(processor_id, str):
            raise ValueError(
                f'Passing a list of processors ({processor_id}) '
                'to get_sampler() no longer supported. Use Engine.run_sweep() instead if '
                'you need to specify a list.'
            )

        return self.get_processor(processor_id).get_sampler(
            device_config_name=device_config_name,
            device_config_revision=device_config_revision,
            max_concurrent_jobs=max_concurrent_jobs,
            circuits_per_job=circuits_per_job,
        )

    async def get_processor_config_async(
        self,
        processor_id: str,
        device_config_revision: processor_config.DeviceConfigRevision = Run(id='default'),
        config_name: str = 'default',
    ) -> processor_config.ProcessorConfig | None:
        """Returns a ProcessorConfig from this project and the given processor id.

        If `device_config_revision` or `config_name` is not specified, the internally configured
        default value is used.

        Args:
            processor_id: The processor unique identifier.
            device_config_revision: Specifies either the snapshot_id or the run_name.
            config_name: The identifier for the config.

        Returns:
            The ProcessorConfig from this project and processor, or None if not found.
        """
        quantum_config = await self.context.client.get_quantum_processor_config_async(
            project_id=self.project_id,
            processor_id=processor_id,
            device_config_revision=device_config_revision,
            config_name=config_name,
        )
        if quantum_config:
            return processor_config.ProcessorConfig(
                processor=self.get_processor(processor_id),
                quantum_processor_config=quantum_config,
                device_config_revision=device_config_revision,
            )
        return None

    get_processor_config = duet.sync(get_processor_config_async)

    async def list_processor_configs_async(
        self,
        processor_id: str,
        device_config_revision: processor_config.DeviceConfigRevision = Run(id='default'),
    ) -> list[processor_config.ProcessorConfig]:
        """Returns a list of ProcessorConfigs from an automation run or snapshot.

        Args:
            processor_id: The processor unique identifier.
            device_config_revision: Specifies either the snapshot_id or the run_name.

        Returns:
            List of ProcessorConfigs.
        """
        configs = await self.context.client.list_quantum_processor_configs_async(
            project_id=self.project_id,
            processor_id=processor_id,
            device_config_revision=device_config_revision,
        )

        return [
            processor_config.ProcessorConfig(
                quantum_processor_config=quantum_config,
                processor=self.get_processor(processor_id=processor_id),
                device_config_revision=device_config_revision,
            )
            for quantum_config in configs
        ]

    list_processor_configs = duet.sync(list_processor_configs_async)

    async def compile_circuit_async(
        self,
        stim_circuit: str | stim.Circuit,
        qec_recipe: list[str],
        processor_id: str,
        device_config_revision: processor_config.DeviceConfigRevision = Run(id='default'),
        config_name: str = 'default',
    ) -> cirq.Circuit:
        """Takes the given Stim circuit and compiles it to a cirq Circuit.

        Args:
            stim_circuit: The Stim circuit to compile.
            qec_recipe: A list of the recipes to apply to the given circuit.
            processor_id: The processor unique identifier.
            device_config_revision: Specifies either the snapshot_id or the run_name.
            config_name: The identifier for the config.

        Returns:
            A cirq.Circuit.
        """
        return await self.context.client.compile_circuit_async(
            project_id=self.project_id,
            stim_circuit=stim_circuit,
            qec_recipe=qec_recipe,
            processor_id=processor_id,
            device_config_revision=device_config_revision,
            config_name=config_name,
        )

    compile_circuit = duet.sync(compile_circuit_async)

    async def calibrate_for_circuit_async(
        self,
        qec_circuit: cirq.Circuit,
        processor_id: str,
        device_config_revision: processor_config.DeviceConfigRevision = processor_config.Run(
            id='default'
        ),
        config_name: str = 'default',
    ) -> cirq.ParamResolver:
        """Calibrates the given QEC circuit.

        Args:
            qec_circuit: The QEC circuit to calibrate.
            processor_id: The processor unique identifier.
            device_config_revision: Specifies either the snapshot_id or the run_name.
            config_name: The identifier for the config.

        Returns:
            A cirq.ParamResolver containing the calibrated parameters.
        """
        quantum_job = await self.context.client.calibrate_for_circuit_async(
            project_id=self.project_id,
            qec_circuit=qec_circuit,
            processor_id=processor_id,
            device_config_revision=device_config_revision,
            config_name=config_name,
        )
        _, program_id, job_id = engine_client._ids_from_job_name(quantum_job.name)
        job = engine_job.EngineJob(
            project_id=self.project_id,
            program_id=program_id,
            job_id=job_id,
            context=self.context,
            _job=quantum_job,
        )
        results = await job.results_async()
        try:
            return results[0].params
        except IndexError:
            raise ValueError(f"No calibration results returned for job {job_id}.")

    calibrate_for_circuit = duet.sync(calibrate_for_circuit_async)


def get_engine(project_id: str | None = None) -> Engine:
    """Get an Engine instance assuming some sensible defaults.

    This uses the environment variable GOOGLE_CLOUD_PROJECT for the Engine
    project_id, unless set explicitly. By using an environment variable,
    you can avoid hard-coding the project_id in shared code.

    If the environment variables are set, but incorrect, an authentication
    failure will occur when attempting to run jobs on the engine.

    Args:
        project_id: If set overrides the project id obtained from the
            google.auth.default().

    Returns:
        The Engine instance.

    Raises:
        OSError: If the environment variable GOOGLE_CLOUD_PROJECT is not set. This is actually
            an `EnvironmentError`, which by definition is an `OsError`.
    """
    service_args = {}
    if not project_id:
        credentials, project_id = google.auth.default()
        service_args['credentials'] = credentials
    if not project_id:
        raise EnvironmentError(
            'Unable to determine project id. Please set environment variable GOOGLE_CLOUD_PROJECT '
            'or configure default project with `gcloud set project <project_id>`.'
        )

    return Engine(project_id=project_id, service_args=service_args)


def get_engine_device(processor_id: str, project_id: str | None = None) -> cirq.Device:
    """Returns a `Device` object for a given processor.

    This is a short-cut for creating an engine object, getting the
    processor object, and retrieving the device.
    """
    return get_engine(project_id).get_processor(processor_id).get_device()


def get_engine_sampler(
    processor_id: str, project_id: str | None = None
) -> cirq_google.ProcessorSampler:
    """Get an EngineSampler assuming some sensible defaults.

    This uses the environment variable GOOGLE_CLOUD_PROJECT for the Engine
    project_id, unless set explicitly.

    Args:
        processor_id: Engine processor ID (from Cloud console or
            ``Engine.list_processors``).
        project_id: Optional explicit Google Cloud project id. Otherwise,
            this defaults to the environment variable GOOGLE_CLOUD_PROJECT.
            By using an environment variable, you can avoid hard-coding
            personal project IDs in shared code.

    Raises:
         EnvironmentError: If no project_id is specified and the environment
            variable GOOGLE_CLOUD_PROJECT is not set.
    """
    return get_engine(project_id).get_processor(processor_id).get_sampler()
