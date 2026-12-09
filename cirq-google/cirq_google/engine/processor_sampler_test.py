# Copyright 2022 The Cirq Developers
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

from unittest import mock

import duet
import numpy as np
import pytest

import cirq
import cirq_google as cg
from cirq_google.engine.abstract_processor import AbstractProcessor
from cirq_google.engine.engine_job import EngineJob


@pytest.mark.parametrize('circuit', [cirq.Circuit(), cirq.FrozenCircuit()])
@pytest.mark.parametrize(
    'run_name, device_config_name, snapshot_id',
    [('run_name', 'device_config_alias', ''), ('', '', '')],
)
def test_run_circuit(circuit, run_name, device_config_name, snapshot_id):
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(
        processor=processor, run_name=run_name, device_config_name=device_config_name
    )
    params = [cirq.ParamResolver({'a': 1})]
    sampler.run_sweep(circuit, params, 5)
    processor.run_sweep_async.assert_called_with(
        params=params,
        program=circuit,
        repetitions=5,
        run_name=run_name,
        snapshot_id=snapshot_id,
        device_config_name=device_config_name,
    )


@pytest.mark.parametrize(
    'run_name, device_config_name, snapshot_id',
    [('run_name', 'device_config_alias', ''), ('', '', ''), ('', 'config_name', 'snapshot_id')],
)
def test_run_batch(run_name, device_config_name, snapshot_id):
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(
        processor=processor,
        run_name=run_name,
        snapshot_id=snapshot_id,
        device_config_name=device_config_name,
    )
    a = cirq.LineQubit(0)
    circuit1 = cirq.Circuit(cirq.X(a))
    circuit2 = cirq.Circuit(cirq.Y(a))
    params1 = [cirq.ParamResolver({'t': 1})]
    params2 = [cirq.ParamResolver({'t': 2})]

    sampler.run_batch([circuit1, circuit2], [params1, params2], 5)

    expected_calls = [
        mock.call(
            program=[circuit1],
            params=params1,
            repetitions=5,
            run_name=run_name,
            snapshot_id=snapshot_id,
            device_config_name=device_config_name,
        ),
        mock.call().results_async(),
        mock.call(
            program=[circuit2],
            params=params2,
            repetitions=5,
            run_name=run_name,
            snapshot_id=snapshot_id,
            device_config_name=device_config_name,
        ),
        mock.call().results_async(),
    ]
    processor.run_sweep_async.assert_has_calls(expected_calls)


@pytest.mark.parametrize('use_mapping', [True, False])
def test_run_batch_circuits_per_job_one(use_mapping: bool):
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(processor=processor, circuits_per_job=1)
    a = cirq.LineQubit(0)
    circuit1 = cirq.Circuit(cirq.X(a))
    circuit2 = cirq.Circuit(cirq.Y(a))
    params1 = [cirq.ParamResolver({'t': 1})]
    params2 = [cirq.ParamResolver({'t': 2})]
    batch = {'a': circuit1, 'b': circuit2} if use_mapping else [circuit1, circuit2]

    sampler.run_batch(batch, [params1, params2], 5)

    expected_calls = [
        mock.call(
            program=circuit1,
            params=params1,
            repetitions=5,
            run_name='',
            snapshot_id='',
            device_config_name='',
        ),
        mock.call().results_async(),
        mock.call(
            program=circuit2,
            params=params2,
            repetitions=5,
            run_name='',
            snapshot_id='',
            device_config_name='',
        ),
        mock.call().results_async(),
    ]
    processor.run_sweep_async.assert_has_calls(expected_calls)


@pytest.mark.parametrize(
    'run_name, device_config_name, snapshot_id',
    [('run_name', 'device_config_alias', ''), ('', '', '')],
)
def test_run_batch_identical_repetitions(run_name, device_config_name, snapshot_id):
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(
        processor=processor, run_name=run_name, device_config_name=device_config_name
    )
    a = cirq.LineQubit(0)
    circuit1 = cirq.Circuit(cirq.X(a))
    circuit2 = cirq.Circuit(cirq.Y(a))
    params1 = [cirq.ParamResolver({'t': 1})]
    params2 = [cirq.ParamResolver({'t': 2})]

    sampler.run_batch([circuit1, circuit2], [params1, params2], [5, 5])

    expected_calls = [
        mock.call(
            program=[circuit1],
            params=params1,
            repetitions=5,
            run_name=run_name,
            snapshot_id=snapshot_id,
            device_config_name=device_config_name,
        ),
        mock.call().results_async(),
        mock.call(
            program=[circuit2],
            params=params2,
            repetitions=5,
            run_name=run_name,
            snapshot_id=snapshot_id,
            device_config_name=device_config_name,
        ),
        mock.call().results_async(),
    ]
    processor.run_sweep_async.assert_has_calls(expected_calls)


def test_run_batch_bad_number_of_repetitions():
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(processor=processor)
    a = cirq.LineQubit(0)
    circuit1 = cirq.Circuit(cirq.X(a))
    circuit2 = cirq.Circuit(cirq.Y(a))
    params1 = [cirq.ParamResolver({'t': 1})]
    params2 = [cirq.ParamResolver({'t': 2})]
    circuits = [circuit1, circuit2]
    params_list = [params1, params2]
    with pytest.raises(ValueError, match='2 and 3'):
        sampler.run_batch(circuits, params_list, [5, 5, 5])


def test_run_batch_differing_repetitions():
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    run_name = "RUN_NAME"
    device_config_name = "DEVICE_CONFIG_NAME"
    sampler = cg.ProcessorSampler(
        processor=processor, run_name=run_name, device_config_name=device_config_name
    )
    job = mock.Mock()
    job.results.return_value = []
    processor.run_sweep.return_value = job
    a = cirq.LineQubit(0)
    circuit1 = cirq.Circuit(cirq.X(a))
    circuit2 = cirq.Circuit(cirq.Y(a))
    params1 = [cirq.ParamResolver({'t': 1})]
    params2 = [cirq.ParamResolver({'t': 2})]
    circuits = [circuit1, circuit2]
    params_list = [params1, params2]
    repetitions = [1, 2]
    sampler.run_batch(circuits, params_list, repetitions)
    processor.run_sweep_async.assert_called_with(
        params=params2,
        program=[circuit2],
        repetitions=2,
        run_name=run_name,
        snapshot_id='',
        device_config_name=device_config_name,
    )


def test_run_batch_with_circuits_per_job():
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(processor=processor, circuits_per_job=2)
    a = cirq.LineQubit(0)
    circuit1 = cirq.Circuit(cirq.X(a))
    circuit2 = cirq.Circuit(cirq.Y(a))
    circuit3 = cirq.Circuit(cirq.Z(a))

    sampler.run_batch([circuit1, circuit2, circuit3], repetitions=5)

    assert processor.run_sweep_async.call_count == 2
    processor.run_sweep_async.assert_any_call(
        program=[circuit1, circuit2],
        params=None,
        repetitions=5,
        run_name='',
        snapshot_id='',
        device_config_name='',
    )
    processor.run_sweep_async.assert_any_call(
        program=[circuit3],
        params=None,
        repetitions=5,
        run_name='',
        snapshot_id='',
        device_config_name='',
    )


def test_run_batch_ordering():
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(processor=processor, circuits_per_job=2)

    a = cirq.LineQubit(0)
    circuit1 = cirq.Circuit(cirq.X(a), cirq.X(a), cirq.measure(a, key='m'))
    circuit2 = cirq.Circuit(cirq.Y(a), cirq.measure(a, key='m'))

    # 2 sweep points
    sweep = cirq.Points('v', [0, 1])

    # Mock job and results
    mock_job = mock.AsyncMock(EngineJob)

    # Engine returns results grouped by program:
    # P1_S1, P1_S2, P2_S1, P2_S2
    r1_s1 = cg.EngineResult(
        params=cirq.ParamResolver({'v': 0}), measurements={'m': np.array([[0]])}, job_id='job'
    )
    r1_s2 = cg.EngineResult(
        params=cirq.ParamResolver({'v': 1}), measurements={'m': np.array([[0]])}, job_id='job'
    )
    r2_s1 = cg.EngineResult(
        params=cirq.ParamResolver({'v': 0}), measurements={'m': np.array([[1]])}, job_id='job'
    )
    r2_s2 = cg.EngineResult(
        params=cirq.ParamResolver({'v': 1}), measurements={'m': np.array([[1]])}, job_id='job'
    )

    results_grouped = [r1_s1, r1_s2, r2_s1, r2_s2]
    mock_job.results_async.return_value = results_grouped
    processor.run_sweep_async.return_value = mock_job

    # Run batch
    results = sampler.run_batch([circuit1, circuit2], [sweep, sweep], repetitions=1)

    # results[0] should be for circuit1: [r1_s1, r1_s2]
    # results[1] should be for circuit2: [r2_s1, r2_s2]
    assert results[0] == [r1_s1, r1_s2]
    assert results[1] == [r2_s1, r2_s2]


@pytest.mark.parametrize('use_mapping', [True, False])
def test_run_batch_with_circuits_per_job_and_params(use_mapping: bool):
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(processor=processor, circuits_per_job=2)
    a = cirq.LineQubit(0)
    circuit1 = cirq.Circuit(cirq.X(a))
    circuit2 = cirq.Circuit(cirq.Y(a))
    params1 = [cirq.ParamResolver({'t': 1})]

    batch = {'a': circuit1, 'b': circuit2} if use_mapping else [circuit1, circuit2]

    sampler.run_batch(batch, [params1, params1], repetitions=5)

    processor.run_sweep_async.assert_called_once_with(
        program=batch,
        params=params1,
        repetitions=5,
        run_name='',
        snapshot_id='',
        device_config_name='',
    )


def test_run_batch_with_circuits_per_job_different_params():
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(processor=processor, circuits_per_job=2)
    a = cirq.LineQubit(0)
    circuit1 = cirq.Circuit(cirq.X(a))
    circuit2 = cirq.Circuit(cirq.Y(a))
    params1 = [cirq.ParamResolver({'t': 1})]
    params2 = [cirq.ParamResolver({'t': 2})]

    sampler.run_batch([circuit1, circuit2], [params1, params2], repetitions=5)

    assert processor.run_sweep_async.call_count == 2
    processor.run_sweep_async.assert_any_call(
        program=[circuit1],
        params=params1,
        repetitions=5,
        run_name='',
        snapshot_id='',
        device_config_name='',
    )
    processor.run_sweep_async.assert_any_call(
        program=[circuit2],
        params=params2,
        repetitions=5,
        run_name='',
        snapshot_id='',
        device_config_name='',
    )


def test_run_batch_with_circuits_per_job_different_repetitions():
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(processor=processor, circuits_per_job=2)
    a = cirq.LineQubit(0)
    circuit1 = cirq.Circuit(cirq.X(a))
    circuit2 = cirq.Circuit(cirq.Y(a))

    sampler.run_batch([circuit1, circuit2], repetitions=[5, 10])

    assert processor.run_sweep_async.call_count == 2
    processor.run_sweep_async.assert_any_call(
        program=[circuit1],
        params=None,
        repetitions=5,
        run_name='',
        snapshot_id='',
        device_config_name='',
    )
    processor.run_sweep_async.assert_any_call(
        program=[circuit2],
        params=None,
        repetitions=10,
        run_name='',
        snapshot_id='',
        device_config_name='',
    )


@duet.sync
async def test_sampler_with_full_job_queue_blocks():
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(processor=processor, max_concurrent_jobs=2, circuits_per_job=1)

    async def wait_forever(**kwargs):
        await duet.AwaitableFuture[None]()

    processor.run_sweep_async.side_effect = wait_forever

    a = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.X(a))

    with pytest.raises(TimeoutError):
        async with duet.timeout_scope(0.01):
            await sampler.run_batch_async([circuit] * 3)

    assert processor.run_sweep_async.call_count == 2


@duet.sync
async def test_sampler_with_job_queue_availability_runs_all():
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(processor=processor, max_concurrent_jobs=3, circuits_per_job=1)

    async def wait_forever(**kwargs):
        await duet.AwaitableFuture[None]()

    processor.run_sweep_async.side_effect = wait_forever

    a = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.X(a))

    with pytest.raises(TimeoutError):
        async with duet.timeout_scope(0.01):
            await sampler.run_batch_async([circuit] * 3)

    assert processor.run_sweep_async.call_count == 3


@duet.sync
async def test_sampler_with_full_job_queue_unblocks_when_available():
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(processor=processor, max_concurrent_jobs=2, circuits_per_job=1)

    job = mock.AsyncMock(EngineJob)
    processor.run_sweep_async.return_value = job

    a = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.X(a))

    await sampler.run_batch_async([circuit] * 3)

    assert processor.run_sweep_async.call_count == 3


def test_processor_sampler_processor_property():
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler_default = cg.ProcessorSampler(processor=processor)
    assert sampler_default.processor is processor
    assert sampler_default.circuits_per_job == 100

    sampler = cg.ProcessorSampler(processor=processor, circuits_per_job=3)
    assert sampler.processor is processor
    assert sampler.circuits_per_job == 3


def test_with_local_processor():
    sampler = cg.ProcessorSampler(
        processor=cg.engine.SimulatedLocalProcessor(processor_id='my-fancy-processor')
    )
    r = sampler.run(cirq.Circuit(cirq.measure(cirq.LineQubit(0), key='z')))
    assert isinstance(r, cg.EngineResult)
    assert r.job_id == 'projects/fake_project/processors/my-fancy-processor/job/2'
    assert r.measurements['z'] == [[0]]


@pytest.mark.parametrize(
    'run_name, device_config_name', [('run_name', ''), ('', 'device_config_name')]
)
def test_processor_sampler_with_invalid_configuration_throws(run_name, device_config_name):
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    with pytest.raises(
        ValueError, match='Cannot specify only one of `run_name` and `device_config_name`'
    ):
        cg.ProcessorSampler(
            processor=processor, run_name=run_name, device_config_name=device_config_name
        )


@duet.sync
async def test_run_batch_error_divisible():
    processor = mock.create_autospec(AbstractProcessor, instance=True)
    sampler = cg.ProcessorSampler(processor=processor, circuits_per_job=2)

    a = cirq.LineQubit(0)
    circuit1 = cirq.Circuit(cirq.X(a))
    circuit2 = cirq.Circuit(cirq.Y(a))

    job = mock.create_autospec(EngineJob, instance=True)
    # Return 3 results for 2 programs. 3 % 2 != 0.
    job.results_async.return_value = [mock.Mock()] * 3

    processor.run_sweep_async.return_value = job

    with pytest.raises(
        ValueError, match="Engine returned 3 results, which is not divisible by 2 programs."
    ):
        await sampler.run_batch_async([circuit1, circuit2], [{}, {}], 5)
