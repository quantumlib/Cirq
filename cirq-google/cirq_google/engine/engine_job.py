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

"""A helper for jobs that have been created on the Quantum Engine."""

from __future__ import annotations

import datetime
import gzip
import warnings
from collections.abc import Awaitable, Callable, Sequence
from http import HTTPStatus
from typing import TYPE_CHECKING

import duet

import cirq
from cirq_google.api import v1, v2
from cirq_google.cloud import quantum
from cirq_google.engine import abstract_job, engine_client, processor_config
from cirq_google.engine.engine_result import EngineResult
from cirq_google.engine.stream_manager import StreamError

if TYPE_CHECKING:
    from google.protobuf import any_pb2

    import cirq_google.engine.engine as engine_base
    from cirq_google.engine import engine_processor, engine_program


TERMINAL_STATES = [
    quantum.ExecutionStatus.State.SUCCESS,
    quantum.ExecutionStatus.State.FAILURE,
    quantum.ExecutionStatus.State.CANCELLED,
]


def _flatten(result: Sequence[Sequence[EngineResult]]) -> list[EngineResult]:
    return [res for result_list in result for res in result_list]


class EngineJob(abstract_job.AbstractJob):
    """A job created via the Quantum Engine API.

    This job may be in a variety of states. It may be scheduling, it may be
    executing on a machine, or it may have entered a terminal state
    (either succeeding or failing).

    `EngineJob`s can be iterated over, returning `Result`s. These
    `Result`s can also be accessed by index. Note that this will block
    until the results are returned from the Engine service.

    Attributes:
      project_id: A project_id of the parent Google Cloud Project.
      program_id: Unique ID of the program within the parent project.
      job_id: Unique ID of the job within the parent program.
    """

    def __init__(
        self,
        project_id: str,
        program_id: str,
        job_id: str,
        context: engine_base.EngineContext,
        _job: quantum.QuantumJob | None = None,
        job_result_future: (
            duet.AwaitableFuture[quantum.QuantumResult | quantum.QuantumJob] | None
        ) = None,
        recreate_job: Callable[[], Awaitable[EngineJob]] | None = None,
        sweeps: Sequence[cirq.Sweep] | None = None,
    ) -> None:
        """A job submitted to the engine.

        Args:
            project_id: A project_id of the parent Google Cloud Project.
            program_id: Unique ID of the program within the parent project.
            job_id: Unique ID of the job within the parent program.
            context: Engine configuration and context to use.
            _job: The optional current job state.
            job_result_future: A future to be completed when the job result is available.
                If set, EngineJob will await this future when a caller asks for the job result. If
                the future is completed with a `QuantumJob`, it is assumed that the job has failed.
            recreate_job: Optional async callable used to recreate the job via unary RPCs if a
                streamed job fails with a retryable `StreamError`.
            sweeps: Optional sequence of local `cirq.Sweep` objects submitted with the job, used to
                reconstruct trial parameters when `Result.params_omitted` is set without fetching
                the `RunContext` from the server.
        """
        self.project_id = project_id
        self.program_id = program_id
        self.job_id = job_id
        self.context = context
        self._job = _job
        self._results: Sequence[EngineResult] | None = None
        self._batched_results: Sequence[Sequence[EngineResult]] | None = None
        self._job_result_future = job_result_future
        self._recreate_job = recreate_job
        self._sweeps: list[cirq.Sweep] | None = list(sweeps) if sweeps is not None else None

    def id(self) -> str:
        """Returns the job id."""
        return self.job_id

    def engine(self) -> engine_base.Engine:
        """Returns the parent Engine object."""
        import cirq_google.engine.engine as engine_base

        return engine_base.Engine(self.project_id, context=self.context)

    def program(self) -> engine_program.EngineProgram:
        """Returns the parent EngineProgram object."""
        import cirq_google.engine.engine_program as engine_program

        return engine_program.EngineProgram(self.project_id, self.program_id, self.context)

    async def _get_job_async(self, return_run_context: bool = False) -> quantum.QuantumJob:
        return await self.context.client.get_job_async(
            self.project_id, self.program_id, self.job_id, return_run_context
        )

    _get_job = duet.sync(_get_job_async)

    def _inner_job(self) -> quantum.QuantumJob:
        if self._job is None:
            self._job = self._get_job()
        return self._job

    async def _refresh_job_async(self) -> quantum.QuantumJob:
        if self._job is None or self._job.execution_status.state not in TERMINAL_STATES:
            self._job = await self._get_job_async()
        return self._job

    _refresh_job = duet.sync(_refresh_job_async)

    def create_time(self) -> datetime.datetime:
        """Returns when the job was created."""
        return self._inner_job().create_time

    def update_time(self) -> datetime.datetime:
        """Returns when the job was last updated."""
        job = self._refresh_job()
        return job.update_time

    def description(self) -> str:
        """Returns the description of the job."""
        return self._inner_job().description

    def set_description(self, description: str) -> EngineJob:
        """Sets the description of the job.

        Params:
            description: The new description for the job.

        Returns:
             This EngineJob.
        """
        self._job = self.context.client.set_job_description(
            self.project_id, self.program_id, self.job_id, description
        )
        return self

    def labels(self) -> dict[str, str]:
        """Returns the labels of the job."""
        return dict(self._inner_job().labels)

    def set_labels(self, labels: dict[str, str]) -> EngineJob:
        """Sets (overwriting) the labels for a previously created quantum job.

        Params:
            labels: The entire set of new job labels.

        Returns:
             This EngineJob.
        """
        self._job = self.context.client.set_job_labels(
            self.project_id, self.program_id, self.job_id, labels
        )
        return self

    def add_labels(self, labels: dict[str, str]) -> EngineJob:
        """Adds new labels to a previously created quantum job.

        Params:
            labels: New labels to add to the existing job labels.

        Returns:
             This EngineJob.
        """
        self._job = self.context.client.add_job_labels(
            self.project_id, self.program_id, self.job_id, labels
        )
        return self

    def remove_labels(self, keys: list[str]) -> EngineJob:
        """Removes labels with given keys from the labels of a previously
        created quantum job.

        Params:
            label_keys: Label keys to remove from the existing job labels.

        Returns:
            This EngineJob.
        """
        self._job = self.context.client.remove_job_labels(
            self.project_id, self.program_id, self.job_id, keys
        )
        return self

    def processor_ids(self) -> list[str]:
        """Returns the processor ids provided when the job was created."""
        return [
            engine_client._ids_from_processor_name(p)[1]
            for p in self._inner_job().scheduling_config.processor_selector.processor_names
        ]

    def execution_status(self) -> quantum.ExecutionStatus.State:
        """Return the execution status of the job."""
        return self._refresh_job().execution_status.state

    def status(self) -> str:
        """Return the execution status of the job."""
        return self._refresh_job().execution_status.state.name

    def failure(self) -> tuple[str, str] | None:
        """Return failure code and message of the job if present."""
        if self._inner_job().execution_status.failure:
            failure = self._inner_job().execution_status.failure
            return (failure.error_code.name, failure.error_message)
        return None

    def get_repetitions_and_sweeps(
        self, circuit_num: int | None = None
    ) -> tuple[int, list[cirq.Sweep]]:
        """Returns the repetitions and sweeps for the Quantum Engine job.

        Args:
            circuit_num: if this is a batch job, the index of the circuit
                to return the sweeps for.  This argument is zero-indexed.
                Negative values index from the end of the list.

        Returns:
            A tuple of the repetition count and list of sweeps.
        """
        if self._job is None or self._job.run_context is None:
            self._job = self._get_job(return_run_context=True)
        reps, sweeps = _deserialize_run_context(self._job.run_context)

        is_batch = self.program().is_batch()
        batch_size = self.program().batch_size() if is_batch else 1

        is_mapped = is_batch and len(sweeps) == batch_size and len(sweeps) > 1
        if is_mapped:
            if circuit_num is None:
                raise ValueError(
                    f"This is a batch job with {len(sweeps)} mapped sweeps. "
                    "Please specify `circuit_num` to get sweeps for a specific circuit."
                )
            # Mapped sweeps in a batch job
            try:
                return (reps[circuit_num], [sweeps[circuit_num]])
            except IndexError:
                raise IndexError(
                    f"Index {circuit_num} out of range for sweeps of size {len(sweeps)}."
                )

        # Not a batch job
        if not is_batch and circuit_num and circuit_num != -1:
            raise IndexError(f"Job is not a batch job, cannot index {circuit_num}")
        if not reps:
            raise ValueError("No repetitions found in run context.")
        return (reps[0], sweeps)

    def get_processor(self) -> engine_processor.EngineProcessor | None:
        """Returns the EngineProcessor for the processor the job is/was run on,
        if available, else None."""
        status = self._inner_job().execution_status
        if not status.processor_name:
            return None
        import cirq_google.engine.engine_processor as engine_processor

        ids = engine_client._ids_from_processor_name(status.processor_name)
        return engine_processor.EngineProcessor(ids[0], ids[1], self.context)

    def get_config(self) -> processor_config.ProcessorConfig | None:
        """Returns the configuration used for the job.

        Returns None if the job is not in a terminal state (SUCCESS, FAILURE, CANCELLED).

        Raises:
            ValueError: If device_config_key is not set in the job execution status
                or if the processor name cannot be determined.
        """
        job = self._inner_job()
        status = job.execution_status
        if status.state not in TERMINAL_STATES:
            warnings.warn(
                f"Job {self.job_id} is in non-terminal state {status.state.name}, "
                "returning None for config."
            )
            return None

        device_config_key = status.device_config_key

        if not device_config_key:
            raise ValueError(
                "device_config_key is not set in job execution status "
                f"(state: {status.state.name})."
            )

        if not device_config_key.config_alias or not (
            device_config_key.snapshot_id or device_config_key.run
        ):
            raise ValueError(
                f"device_config_key {device_config_key} in job execution status "
                f"(state: {status.state.name}) must have both `config_alias` "
                "and either `snapshot_id` or `run` set."
            )

        if status.processor_name:
            processor_id = engine_client._ids_from_processor_name(status.processor_name)[1]
        else:
            raise ValueError("Processor name is not set in job status.")

        if device_config_key.snapshot_id:
            device_config_revision: processor_config.DeviceConfigRevision = (
                processor_config.Snapshot(device_config_key.snapshot_id)
            )
        else:
            device_config_revision = processor_config.Run(device_config_key.run)

        return self.engine().get_processor_config(
            processor_id=processor_id,
            device_config_revision=device_config_revision,
            config_name=device_config_key.config_alias,
        )

    async def get_circuit_async(self, circuit_num: int | str | None = None) -> cirq.Circuit:
        """Returns the cirq Circuit for the Quantum Engine job.

        Args:
            circuit_num: if this is a multi-circuit job, the index or key of the circuit
                to return.  For integer indices, this argument is zero-indexed with negative
                values indexing from the end of the list. For string keys, this looks up
                the circuit by its key in a mapped program.

        Returns:
            The job's cirq Circuit.
        """
        return await self.program().get_circuit_async(circuit_num)

    get_circuit = duet.sync(get_circuit_async)

    def cancel(self) -> None:
        """Cancel the job."""
        self.context.client.cancel_job(self.project_id, self.program_id, self.job_id)

    def delete(self) -> None:
        """Deletes the job and result, if any."""
        self.context.client.delete_job(self.project_id, self.program_id, self.job_id)

    async def results_async(self) -> Sequence[EngineResult]:
        """Returns the job results, blocking until the job is complete."""
        import cirq_google.engine.engine as engine_base

        if self._results is None:
            result_response = await self._await_result_async()
            result = result_response.result
            result_type = result.type_url[len(engine_base.TYPE_PREFIX) :]
            if (
                result_type == 'cirq.google.api.v1.Result'
                or result_type == 'cirq.api.google.v1.Result'
            ):
                v1_parsed_result = v1.program_pb2.Result.FromString(result.value)
                self._results = self._get_job_results_v1(v1_parsed_result)  # pragma: no cover
            elif (
                result_type == 'cirq.google.api.v2.Result'
                or result_type == 'cirq.api.google.v2.Result'
            ):
                v2_parsed_result = v2.result_pb2.Result.FromString(result.value)
                sweeps = await self._resolve_sweeps_for_result_async(v2_parsed_result)
                self._batched_results = self._get_batched_job_results_v2(
                    v2_parsed_result, sweeps=sweeps
                )
                self._results = _flatten(self._batched_results)
            elif (
                result_type == 'cirq.google.api.v2.QuantumCircuitCalibration'
                or result_type == 'cirq.api.google.v2.QuantumCircuitCalibration'
            ):
                v2_calibration = v2.result_pb2.QuantumCircuitCalibration.FromString(result.value)
                self._results = [
                    EngineResult(
                        job_id=self.id(),
                        params=cirq.ParamResolver(
                            dict(v2_calibration.calibrated_parameters.assignments)
                        ),
                    )
                ]
            else:
                raise ValueError(f'invalid result proto version: {result_type}')
        return self._results

    async def batched_results_async(self) -> Sequence[Sequence[EngineResult]]:
        """Returns the job results split by program/circuit in the batch.

        Instead of flattening results into a single list, this will return a Sequence[EngineResult]
        for each circuit in the batch.
        """
        if not self.program().is_batch():
            raise ValueError('batched_results called for a non-batch program.')
        await self.results_async()
        if self._batched_results is None:
            raise ValueError('batched_results was not populated for this batch job.')
        return self._batched_results

    async def _await_result_async(self) -> quantum.QuantumResult:
        if self._job_result_future is not None:
            try:
                response = await self._job_result_future
                if isinstance(response, quantum.QuantumResult):
                    return response
                elif isinstance(response, quantum.QuantumJob):
                    self._job = response
                    _raise_on_failure(response)
                else:
                    raise ValueError(
                        'Internal error: The job response type is not recognized.'
                    )  # pragma: no cover
            except StreamError:
                # If the stream has disconnected, attempt to retrieve the result without it.
                pass

        try:
            self._job = await self._await_completion_by_polling()
        except engine_client.EngineException as e:
            if e.code == HTTPStatus.NOT_FOUND and self._recreate_job:
                # If the program/job was not created successfully, attempt to recreate once.
                recreate_job = self._recreate_job
                self._recreate_job = None

                new_job = await recreate_job()

                self.project_id = new_job.project_id
                self.program_id = new_job.program_id
                self.job_id = new_job.job_id
                self.context = new_job.context
                self._job = new_job._job
                self._results = new_job._results
                self._batched_results = new_job._batched_results
                self._job_result_future = new_job._job_result_future

                self._job = await self._await_completion_by_polling()
            else:
                raise

        _raise_on_failure(self._job)
        response = await self.context.client.get_job_results_async(
            self.project_id, self.program_id, self.job_id
        )
        return response

    async def _await_completion_by_polling(self) -> quantum.QuantumJob:
        async with duet.timeout_scope(self.context.timeout):  # type: ignore[arg-type]
            while True:
                job = await self._refresh_job_async()
                if job.execution_status.state in TERMINAL_STATES:
                    break
                await duet.sleep(1)
            return job

    def _get_job_results_v1(self, result: v1.program_pb2.Result) -> Sequence[EngineResult]:
        job_id = self.id()

        trial_results = []
        for sweep_result in result.sweep_results:
            sweep_repetitions = sweep_result.repetitions
            key_sizes = [(m.key, len(m.qubits)) for m in sweep_result.measurement_keys]
            for result in sweep_result.parameterized_results:
                data = result.measurement_results
                measurements = v1.unpack_results(data, sweep_repetitions, key_sizes)

                trial_results.append(
                    EngineResult(
                        params=cirq.ParamResolver(result.params.assignments),
                        measurements=measurements,
                        job_id=job_id,
                    )
                )
        return trial_results

    async def _resolve_sweeps_for_result_async(
        self, result: v2.result_pb2.Result
    ) -> Sequence[cirq.Sweep] | None:
        if not result.params_omitted:
            return None
        if self._sweeps is not None:
            return self._sweeps
        if not (self._job is not None and self._job.run_context and self._job.run_context.type_url):
            self._job = await self._get_job_async(return_run_context=True)
        if self._job.run_context and self._job.run_context.type_url:
            _, sweeps = _deserialize_run_context(self._job.run_context)
            self._sweeps = sweeps
            return self._sweeps
        return None

    def _get_job_results_v2(self, result: v2.result_pb2.Result) -> Sequence[EngineResult]:
        sweep_results = v2.results_from_proto(result)
        job_id = self.id()

        # Flatten to single list to match to sampler api.
        return [
            EngineResult.from_result(result, job_id=job_id)
            for sweep_result in sweep_results
            for result in sweep_result
        ]

    def _get_batched_job_results_v2(
        self, result: v2.result_pb2.Result, sweeps: Sequence[cirq.Sweep] | None = None
    ) -> Sequence[Sequence[EngineResult]]:
        sweep_results = v2.results_from_proto(result, sweeps=sweeps)
        job_id = self.id()
        return [
            [EngineResult.from_result(r, job_id=job_id) for r in sweep_result]
            for sweep_result in sweep_results
        ]

    def __str__(self) -> str:
        return (
            f'EngineJob(project_id=\'{self.project_id}\', '
            f'program_id=\'{self.program_id}\', job_id=\'{self.job_id}\')'
        )


def _deserialize_run_context(run_context: any_pb2.Any) -> tuple[list[int], list[cirq.Sweep]]:
    import cirq_google.engine.engine as engine_base

    run_context_type = run_context.type_url[len(engine_base.TYPE_PREFIX) :]
    if (
        run_context_type == 'cirq.google.api.v1.RunContext'
        or run_context_type == 'cirq.api.google.v1.RunContext'
    ):
        raise ValueError('deserializing a v1 RunContext is not supported')
    if (
        run_context_type == 'cirq.google.api.v2.RunContext'
        or run_context_type == 'cirq.api.google.v2.RunContext'
    ):
        v2_run_context = v2.run_context_pb2.RunContext.FromString(run_context.value)
        if v2_run_context.compressed_run_context:
            v2_run_context = v2.run_context_pb2.RunContext.FromString(
                gzip.decompress(v2_run_context.compressed_run_context)
            )
        return [s.repetitions for s in v2_run_context.parameter_sweeps], [
            v2.sweep_from_proto(s.sweep) for s in v2_run_context.parameter_sweeps
        ]
    raise ValueError(f'unsupported run_context type: {run_context_type}')


def _raise_on_failure(job: quantum.QuantumJob) -> None:
    execution_status = job.execution_status
    state = execution_status.state
    name = job.name
    if state != quantum.ExecutionStatus.State.SUCCESS:
        if state == quantum.ExecutionStatus.State.FAILURE:
            processor = execution_status.processor_name or 'UNKNOWN'
            error_code = execution_status.failure.error_code
            error_message = execution_status.failure.error_message
            raise RuntimeError(
                f"Job {name} on processor {processor} failed. {error_code.name}: {error_message}"
            )
        elif state in TERMINAL_STATES:
            raise RuntimeError(f'Job {name} failed in state {state.name}.')
        else:
            raise RuntimeError(
                f'Timed out waiting for results. Job {name} is in state {state.name}'
            )
