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

"""Tests for engine."""

from __future__ import annotations

import datetime
import time
from http import HTTPStatus
from unittest import mock

import duet
import numpy as np
import pytest
from google.protobuf import any_pb2
from google.protobuf.text_format import Merge

import cirq
import cirq_google
import cirq_google as cg
from cirq_google.api import v1, v2
from cirq_google.cloud import quantum
from cirq_google.engine import EngineException, util
from cirq_google.engine.engine import EngineContext
from cirq_google.engine.processor_config import Run, Snapshot

_CIRCUIT = cirq.Circuit(
    cirq.X(cirq.GridQubit(5, 2)) ** 0.5, cirq.measure(cirq.GridQubit(5, 2), key='result')
)


_CIRCUIT2 = cirq.FrozenCircuit(
    cirq.Y(cirq.GridQubit(5, 2)) ** 0.5, cirq.measure(cirq.GridQubit(5, 2), key='result')
)


_A_RESULT = util.pack_any(
    Merge(
        """
sweep_results: [{
        repetitions: 1,
        measurement_keys: [{
            key: 'q',
            qubits: [{
                row: 1,
                col: 1
            }]
        }],
        parameterized_results: [{
            params: {
                assignments: {
                    key: 'a'
                    value: 1
                }
            },
            measurement_results: '\000\001'
        }]
    }]
""",
        v1.program_pb2.Result(),
    )
)

_RESULTS = util.pack_any(
    Merge(
        """
sweep_results: [{
        repetitions: 1,
        measurement_keys: [{
            key: 'q',
            qubits: [{
                row: 1,
                col: 1
            }]
        }],
        parameterized_results: [{
            params: {
                assignments: {
                    key: 'a'
                    value: 1
                }
            },
            measurement_results: '\000\001'
        },{
            params: {
                assignments: {
                    key: 'a'
                    value: 2
                }
            },
            measurement_results: '\000\001'
        }]
    }]
""",
        v1.program_pb2.Result(),
    )
)

_RESULTS_V2 = util.pack_any(
    Merge(
        """
sweep_results: [{
        repetitions: 1,
        parameterized_results: [{
            params: {
                assignments: {
                    key: 'a'
                    value: 1
                }
            },
            measurement_results: {
                key: 'q'
                qubit_measurement_results: [{
                  qubit: {
                    id: '1_1'
                  }
                  results: '\000\001'
                }]
            }
        },{
            params: {
                assignments: {
                    key: 'a'
                    value: 2
                }
            },
            measurement_results: {
                key: 'q'
                qubit_measurement_results: [{
                  qubit: {
                    id: '1_1'
                  }
                  results: '\000\001'
                }]
            }
        }]
    }]
""",
        v2.result_pb2.Result(),
    )
)


def test_make_random_id():
    with mock.patch('random.choice', return_value='A'):
        random_id = cg.engine.engine._make_random_id('prefix-', length=4)
        assert random_id[:11] == 'prefix-AAAA'
    random_id = cg.engine.engine._make_random_id('prefix-')
    time.sleep(1)
    random_id2 = cg.engine.engine._make_random_id('prefix-')
    # Verify %H%M%S is populated
    assert random_id[-7:] != '-000000' or random_id2[-7:] != '-000000'
    # Verify program id generate distinct even if random is seeded
    assert random_id != random_id2


@pytest.fixture(scope='module', autouse=True)
def mock_grpc_client_async():
    with mock.patch(
        'cirq_google.engine.engine_client.quantum.QuantumEngineServiceAsyncClient', autospec=True
    ) as _fixture:
        yield _fixture


@mock.patch('cirq_google.engine.engine_client.EngineClient')
def test_create_context(client: mock.MagicMock) -> None:
    with pytest.raises(ValueError, match='specify service_args and verbose or client'):
        EngineContext(cg.engine.engine.ProtoVersion.V1, {'args': 'test'}, True, mock.Mock())
    with pytest.raises(ValueError, match='no longer supported'):
        _ = EngineContext(cg.engine.engine.ProtoVersion.V1, {'args': 'test'}, True)

    custom_serializer = mock.Mock()
    context = EngineContext(
        cg.engine.engine.ProtoVersion.V2,
        {'args': 'test'},
        True,
        timeout=42,
        serializer=custom_serializer,
        enable_streaming=False,
        compress_run_context=True,
        omit_result_params=True,
    )
    assert context.proto_version == cg.engine.engine.ProtoVersion.V2
    client.assert_called_with(service_args={'args': 'test'}, verbose=True)

    copied = context.copy()
    assert copied.proto_version == context.proto_version
    assert copied.client == context.client
    assert copied.timeout == 42
    assert copied.serializer is custom_serializer
    assert copied.enable_streaming is False
    assert copied.compress_run_context is True
    assert copied.omit_result_params is True
    assert copied == context


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_create_engine(client):
    with pytest.raises(
        ValueError, match='provide context or proto_version, service_args and verbose'
    ):
        cg.Engine(
            'proj',
            proto_version=cg.engine.engine.ProtoVersion.V2,
            service_args={'args': 'test'},
            verbose=True,
            context=mock.Mock(),
        )

    assert (
        cg.Engine(
            'proj',
            proto_version=cg.engine.engine.ProtoVersion.V2,
            service_args={'args': 'test'},
            verbose=True,
        ).context.proto_version
        == cg.engine.engine.ProtoVersion.V2
    )
    client.assert_called_with({'args': 'test'}, True)


def test_engine_str():
    engine = cg.Engine(
        'proj', proto_version=cg.engine.engine.ProtoVersion.V2, service_args={}, verbose=True
    )
    assert str(engine) == "Engine(project_id='proj')"


_DT = datetime.datetime.now(tz=datetime.timezone.utc)


def setup_run_circuit_with_result_(client, result):
    client().create_program_async.return_value = (
        'prog',
        quantum.QuantumProgram(name='projects/proj/programs/prog'),
    )
    client().create_job_async.return_value = (
        'job-id',
        quantum.QuantumJob(
            name='projects/proj/programs/prog/jobs/job-id', execution_status={'state': 'READY'}
        ),
    )
    client().get_job_async.return_value = quantum.QuantumJob(
        execution_status={'state': 'SUCCESS'}, update_time=_DT
    )
    client().get_job_results_async.return_value = quantum.QuantumResult(result=result)
    stream_future = duet.AwaitableFuture()
    stream_future.try_set_result(quantum.QuantumResult(result=result))
    client().run_job_over_stream.return_value = stream_future


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
@pytest.mark.parametrize('compress_run_context', [True, False])
def test_run_circuit_with_unary_rpcs(client, compress_run_context):
    setup_run_circuit_with_result_(client, _A_RESULT)

    engine = cg.Engine(
        project_id='proj',
        context=EngineContext(
            service_args={'client_info': 1},
            enable_streaming=False,
            compress_run_context=compress_run_context,
        ),
    )
    job = engine.run_sweep(
        program=_CIRCUIT, program_id='prog', job_id='job-id', processor_id='mysim'
    )
    result = job.results()[0]
    if compress_run_context:
        expected_sweep = util.pack_any(
            v2.run_context_to_proto(cirq.UnitSweep, 1, compress_proto=True)
        )
    else:
        expected_sweep = util.pack_any(
            v2.run_context_pb2.RunContext(
                parameter_sweeps=[v2.run_context_pb2.ParameterSweep(repetitions=1)]
            )
        )

    assert result.repetitions == 1
    assert result.params.param_dict == {'a': 1}
    assert result.measurements == {'q': np.array([[0]], dtype='uint8')}
    client.assert_called_with(service_args={'client_info': 1}, verbose=None)
    client().create_program_async.assert_called_once()
    client().create_job_async.assert_called_once_with(
        project_id='proj',
        program_id='prog',
        job_id='job-id',
        processor_id='mysim',
        run_context=expected_sweep,
        description=None,
        labels=None,
        run_name='',
        snapshot_id='',
        device_config_name='',
    )
    client().get_job_async.assert_called_once_with('proj', 'prog', 'job-id', False)
    client().get_job_results_async.assert_called_once_with('proj', 'prog', 'job-id')


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_deprecated(client: cirq_google.engine.engine_client.EngineClient) -> None:
    setup_run_circuit_with_result_(client, _A_RESULT)
    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=False))
    with cirq.testing.assert_deprecated('Engine.run was used', deadline='v1.9'):
        _ = engine.run(program=_CIRCUIT, program_id='prog', job_id='job-id', processor_id='mysim')


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_engine_get_sampler_with_snapshot_id_passes_to_unary_rpc(client):
    setup_run_circuit_with_result_(client, _A_RESULT)
    engine = cg.Engine(
        project_id='proj',
        context=EngineContext(service_args={'client_info': 1}, enable_streaming=False),
    )
    snapshot_id = Snapshot(id="123")
    sampler = engine.get_sampler(
        'mysim', device_config_name="config", device_config_revision=snapshot_id
    )
    _ = sampler.run_sweep(_CIRCUIT, params=[cirq.ParamResolver({'a': 1})])

    kwargs = client().create_job_async.call_args_list[0].kwargs

    # We care about asserting that the snapshot_id is correctly passed.
    assert kwargs["snapshot_id"] == "123"
    assert kwargs["run_name"] == ""
    assert kwargs["device_config_name"] == "config"


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_circuit_with_stream_rpcs_passes(client):
    setup_run_circuit_with_result_(client, _A_RESULT)

    engine = cg.Engine(
        project_id='proj',
        context=EngineContext(service_args={'client_info': 1}, enable_streaming=True),
    )
    job = engine.run_sweep(
        program=_CIRCUIT, program_id='prog', job_id='job-id', processor_id='mysim'
    )
    result = job.results()[0]

    assert result.repetitions == 1
    assert result.params.param_dict == {'a': 1}
    assert result.measurements == {'q': np.array([[0]], dtype='uint8')}
    client.assert_called_with(service_args={'client_info': 1}, verbose=None)
    client().run_job_over_stream.assert_called_once_with(
        project_id='proj',
        program_id='prog',
        code=mock.ANY,
        job_id='job-id',
        run_context=util.pack_any(
            v2.run_context_pb2.RunContext(
                parameter_sweeps=[v2.run_context_pb2.ParameterSweep(repetitions=1)]
            )
        ),
        program_description=None,
        program_labels=None,
        job_description=None,
        job_labels=None,
        processor_id='mysim',
        run_name='',
        snapshot_id='',
        device_config_name='',
    )


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_circuit_snapshot_id_with_stream_rpcs(client):
    setup_run_circuit_with_result_(client, _A_RESULT)

    engine = cg.Engine(
        project_id='proj',
        context=EngineContext(service_args={'client_info': 1}, enable_streaming=True),
    )
    job = engine.run_sweep(
        program=_CIRCUIT,
        program_id='prog',
        job_id='job-id',
        processor_id='mysim',
        snapshot_id="123",
        device_config_name="config",
    )
    result = job.results()[0]

    assert result.repetitions == 1
    assert result.params.param_dict == {'a': 1}
    assert result.measurements == {'q': np.array([[0]], dtype='uint8')}
    client.assert_called_with(service_args={'client_info': 1}, verbose=None)
    client().run_job_over_stream.assert_called_once_with(
        project_id='proj',
        program_id='prog',
        code=mock.ANY,
        job_id='job-id',
        run_context=util.pack_any(
            v2.run_context_pb2.RunContext(
                parameter_sweeps=[v2.run_context_pb2.ParameterSweep(repetitions=1)]
            )
        ),
        program_description=None,
        program_labels=None,
        job_description=None,
        job_labels=None,
        processor_id='mysim',
        run_name='',
        snapshot_id="123",
        device_config_name='config',
    )


def test_no_gate_set():
    engine = cg.Engine(project_id='project-id')
    assert engine.context.serializer == cg.CIRCUIT_SERIALIZER


def test_unsupported_program_type():
    engine = cg.Engine(project_id='project-id')
    with pytest.raises(TypeError, match='program'):
        engine.run_sweep(
            program="this isn't even the right type of thing!", processor_id='processor0'
        )


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_circuit_failed_with_unary_rpcs(client):
    client().create_program_async.return_value = (
        'prog',
        quantum.QuantumProgram(name='projects/proj/programs/prog'),
    )
    client().create_job_async.return_value = (
        'job-id',
        quantum.QuantumJob(
            name='projects/proj/programs/prog/jobs/job-id', execution_status={'state': 'READY'}
        ),
    )
    client().get_job_async.return_value = quantum.QuantumJob(
        name='projects/proj/programs/prog/jobs/job-id',
        execution_status={
            'state': 'FAILURE',
            'processor_name': 'myqc',
            'failure': {'error_code': 'SYSTEM_ERROR', 'error_message': 'Not good'},
        },
    )

    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=False))
    with pytest.raises(
        RuntimeError,
        match='Job projects/proj/programs/prog/jobs/job-id on processor'
        ' myqc failed. SYSTEM_ERROR: Not good',
    ):
        engine.run_sweep(program=_CIRCUIT, processor_id='processor0').results()


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_circuit_failed_with_stream_rpcs(client):
    failed_job = quantum.QuantumJob(
        name='projects/proj/programs/prog/jobs/job-id',
        execution_status={
            'state': 'FAILURE',
            'processor_name': 'myqc',
            'failure': {'error_code': 'SYSTEM_ERROR', 'error_message': 'Not good'},
        },
    )
    stream_future = duet.AwaitableFuture()
    stream_future.try_set_result(failed_job)
    client().run_job_over_stream.return_value = stream_future

    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=True))
    with pytest.raises(
        RuntimeError,
        match='Job projects/proj/programs/prog/jobs/job-id on processor'
        ' myqc failed. SYSTEM_ERROR: Not good',
    ):
        engine.run_sweep(program=_CIRCUIT, processor_id='processor0').results()


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_circuit_failed_missing_processor_name_with_unary_rpcs(client):
    client().create_program_async.return_value = (
        'prog',
        quantum.QuantumProgram(name='projects/proj/programs/prog'),
    )
    client().create_job_async.return_value = (
        'job-id',
        quantum.QuantumJob(
            name='projects/proj/programs/prog/jobs/job-id', execution_status={'state': 'READY'}
        ),
    )
    client().get_job_async.return_value = quantum.QuantumJob(
        name='projects/proj/programs/prog/jobs/job-id',
        execution_status={
            'state': 'FAILURE',
            'failure': {'error_code': 'SYSTEM_ERROR', 'error_message': 'Not good'},
        },
    )

    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=False))
    with pytest.raises(
        RuntimeError,
        match='Job projects/proj/programs/prog/jobs/job-id on processor'
        ' UNKNOWN failed. SYSTEM_ERROR: Not good',
    ):
        engine.run_sweep(program=_CIRCUIT, processor_id='processor0').results()


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_circuit_failed_missing_processor_name_with_stream_rpcs(client):
    failed_job = quantum.QuantumJob(
        name='projects/proj/programs/prog/jobs/job-id',
        execution_status={
            'state': 'FAILURE',
            'failure': {'error_code': 'SYSTEM_ERROR', 'error_message': 'Not good'},
        },
    )
    stream_future = duet.AwaitableFuture()
    stream_future.try_set_result(failed_job)
    client().run_job_over_stream.return_value = stream_future

    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=True))
    with pytest.raises(
        RuntimeError,
        match='Job projects/proj/programs/prog/jobs/job-id on processor'
        ' UNKNOWN failed. SYSTEM_ERROR: Not good',
    ):
        engine.run_sweep(program=_CIRCUIT, processor_id='processor0').results()


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_circuit_cancelled_with_unary_rpcs(client):
    client().create_program_async.return_value = (
        'prog',
        quantum.QuantumProgram(name='projects/proj/programs/prog'),
    )
    client().create_job_async.return_value = (
        'job-id',
        quantum.QuantumJob(
            name='projects/proj/programs/prog/jobs/job-id', execution_status={'state': 'READY'}
        ),
    )
    client().get_job_async.return_value = quantum.QuantumJob(
        name='projects/proj/programs/prog/jobs/job-id', execution_status={'state': 'CANCELLED'}
    )

    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=False))
    with pytest.raises(
        RuntimeError, match='Job projects/proj/programs/prog/jobs/job-id failed in state CANCELLED.'
    ):
        engine.run_sweep(program=_CIRCUIT, processor_id='processor0').results()


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_circuit_cancelled_with_stream_rpcs(client):
    canceled_job = quantum.QuantumJob(
        name='projects/proj/programs/prog/jobs/job-id', execution_status={'state': 'CANCELLED'}
    )
    stream_future = duet.AwaitableFuture()
    stream_future.try_set_result(canceled_job)
    client().run_job_over_stream.return_value = stream_future

    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=True))
    with pytest.raises(
        RuntimeError, match='Job projects/proj/programs/prog/jobs/job-id failed in state CANCELLED.'
    ):
        engine.run_sweep(program=_CIRCUIT, processor_id='processor0').results()


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_sweep_params_with_unary_rpcs(client):
    setup_run_circuit_with_result_(client, _RESULTS)

    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=False))
    job = engine.run_sweep(
        program=_CIRCUIT,
        processor_id='processor0',
        params=[cirq.ParamResolver({'a': 1}), cirq.ParamResolver({'a': 2})],
    )
    results = job.results()
    assert len(results) == 2
    for i, v in enumerate([1, 2]):
        assert results[i].repetitions == 1
        assert results[i].params.param_dict == {'a': v}
        assert results[i].measurements == {'q': np.array([[0]], dtype='uint8')}

    client().create_program_async.assert_called_once()
    client().create_job_async.assert_called_once()

    run_context = v2.run_context_pb2.RunContext()
    client().create_job_async.call_args[1]['run_context'].Unpack(run_context)
    sweeps = run_context.parameter_sweeps
    assert len(sweeps) == 2
    for i, v in enumerate([1, 2]):
        assert sweeps[i].repetitions == 1
        assert sweeps[i].sweep.sweep_function.sweeps[0].single_sweep.const_value.int_value == v
    client().get_job_async.assert_called_once()
    client().get_job_results_async.assert_called_once()


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_sweep_program_already_exists(client):
    program_id = 'prog'
    client().create_program_async.side_effect = EngineException(
        "program already exists", HTTPStatus.CONFLICT
    )

    client().create_job_async.return_value = (
        'job-id',
        quantum.QuantumJob(
            name=f"projects/proj/programs/{program_id}/jobs/job-id",
            execution_status={'state': 'READY'},
        ),
    )
    client().get_job_async.return_value = quantum.QuantumJob(
        execution_status={'state': 'SUCCESS'}, update_time=_DT
    )
    client().get_job_results_async.return_value = quantum.QuantumResult(result=_RESULTS)

    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=False))
    job = engine.run_sweep(
        program=_CIRCUIT,
        program_id=program_id,
        processor_id='processor0',
        params=[cirq.ParamResolver({'a': 1}), cirq.ParamResolver({'a': 2})],
    )
    results = job.results()

    assert len(results) == 2
    for i, v in enumerate([1, 2]):
        assert results[i].repetitions == 1
        assert results[i].params.param_dict == {'a': v}
        assert results[i].measurements == {'q': np.array([[0]], dtype='uint8')}

    client().create_program_async.assert_called_once()
    client().create_job_async.assert_called_once()
    client().get_job_async.assert_called_once()
    client().get_job_results_async.assert_called_once()


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_sweep_program_with_implicit_id_already_exists(client):
    client().create_program_async.side_effect = EngineException(
        "program already exists", HTTPStatus.CONFLICT
    )
    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=False))

    with pytest.raises(EngineException) as exc_info:
        engine.run_sweep(
            program=_CIRCUIT,
            processor_id='processor0',
            params=[cirq.ParamResolver({'a': 1}), cirq.ParamResolver({'a': 2})],
        )
    assert exc_info.value.code == HTTPStatus.CONFLICT


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_sweep_unable_to_create_program_raises_error(client):
    program_id = 'prog'
    client().create_program_async.side_effect = EngineException(
        "internal error", HTTPStatus.INTERNAL_SERVER_ERROR
    )
    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=False))

    with pytest.raises(EngineException) as exc_info:
        engine.run_sweep(
            program=_CIRCUIT,
            program_id=program_id,
            processor_id='processor0',
            params=[cirq.ParamResolver({'a': 1}), cirq.ParamResolver({'a': 2})],
        )
    assert exc_info.value.code == HTTPStatus.INTERNAL_SERVER_ERROR


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_sweep_params_with_stream_rpcs(client):
    setup_run_circuit_with_result_(client, _RESULTS)

    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=True))
    job = engine.run_sweep(
        program=_CIRCUIT,
        processor_id='processor0',
        params=[cirq.ParamResolver({'a': 1}), cirq.ParamResolver({'a': 2})],
    )
    results = job.results()
    assert len(results) == 2
    for i, v in enumerate([1, 2]):
        assert results[i].repetitions == 1
        assert results[i].params.param_dict == {'a': v}
        assert results[i].measurements == {'q': np.array([[0]], dtype='uint8')}

    client().run_job_over_stream.assert_called_once()

    run_context = v2.run_context_pb2.RunContext()
    client().run_job_over_stream.call_args[1]['run_context'].Unpack(run_context)
    sweeps = run_context.parameter_sweeps
    assert len(sweeps) == 2
    for i, v in enumerate([1, 2]):
        assert sweeps[i].repetitions == 1
        assert sweeps[i].sweep.sweep_function.sweeps[0].single_sweep.const_value.int_value == v


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_multiple_times(client):
    setup_run_circuit_with_result_(client, _RESULTS)

    engine = cg.Engine(project_id='proj', proto_version=cg.engine.engine.ProtoVersion.V2)
    program = engine.create_program(program=_CIRCUIT)
    program.run(
        processor_id='processor0',
        param_resolver=cirq.ParamResolver({'a': 1}),
        run_name="run",
        device_config_name="config_alias",
    ).results()
    run_context = v2.run_context_pb2.RunContext()
    client().create_job_async.call_args[1]['run_context'].Unpack(run_context)
    sweeps1 = run_context.parameter_sweeps
    job2 = program.run_sweep(
        processor_id='processor0',
        repetitions=2,
        params=cirq.Points('a', [3, 4]),
        run_name="run",
        device_config_name="config_alias",
    )
    client().create_job_async.call_args[1]['run_context'].Unpack(run_context)
    sweeps2 = run_context.parameter_sweeps
    results = job2.results()
    assert engine.context.proto_version == cg.engine.engine.ProtoVersion.V2
    assert len(results) == 2
    for i, v in enumerate([1, 2]):
        assert results[i].repetitions == 1
        assert results[i].params.param_dict == {'a': v}
        assert results[i].measurements == {'q': np.array([[0]], dtype='uint8')}
    assert len(sweeps1) == 1
    assert sweeps1[0].repetitions == 1
    assert sweeps1[0].sweep.sweep_function.sweeps[0].single_sweep.const_value.int_value == 1
    assert len(sweeps2) == 1
    assert sweeps2[0].repetitions == 2
    assert sweeps2[0].sweep.single_sweep.points.points == [3, 4]
    assert client().get_job_async.call_count == 2
    assert client().get_job_results_async.call_count == 2


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_sweep_v2_with_unary_rpcs(client):
    setup_run_circuit_with_result_(client, _RESULTS_V2)

    engine = cg.Engine(
        project_id='proj',
        context=EngineContext(
            proto_version=cg.engine.engine.ProtoVersion.V2, enable_streaming=False
        ),
    )
    job = engine.run_sweep(
        program=_CIRCUIT,
        processor_id='processor0',
        job_id='job-id',
        params=cirq.Points('a', [1, 2]),
    )
    results = job.results()
    assert len(results) == 2
    for i, v in enumerate([1, 2]):
        assert results[i].repetitions == 1
        assert results[i].params.param_dict == {'a': v}
        assert results[i].measurements == {'q': np.array([[0]], dtype='uint8')}
    client().create_program_async.assert_called_once()
    client().create_job_async.assert_called_once()
    run_context = v2.run_context_pb2.RunContext()
    client().create_job_async.call_args[1]['run_context'].Unpack(run_context)
    sweeps = run_context.parameter_sweeps
    assert len(sweeps) == 1
    assert sweeps[0].repetitions == 1
    assert sweeps[0].sweep.single_sweep.points.points == [1, 2]
    client().get_job_async.assert_called_once()
    client().get_job_results_async.assert_called_once()


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_sweep_v2_with_stream_rpcs(client):
    setup_run_circuit_with_result_(client, _RESULTS_V2)

    engine = cg.Engine(
        project_id='proj',
        context=EngineContext(
            proto_version=cg.engine.engine.ProtoVersion.V2, enable_streaming=True
        ),
    )
    job = engine.run_sweep(
        program=_CIRCUIT,
        processor_id='processor0',
        job_id='job-id',
        params=cirq.Points('a', [1, 2]),
    )
    results = job.results()
    assert len(results) == 2
    for i, v in enumerate([1, 2]):
        assert results[i].repetitions == 1
        assert results[i].params.param_dict == {'a': v}
        assert results[i].measurements == {'q': np.array([[0]], dtype='uint8')}
    client().run_job_over_stream.assert_called_once()
    run_context = v2.run_context_pb2.RunContext()
    client().run_job_over_stream.call_args[1]['run_context'].Unpack(run_context)
    sweeps = run_context.parameter_sweeps
    assert len(sweeps) == 1
    assert sweeps[0].repetitions == 1
    assert sweeps[0].sweep.single_sweep.points.points == [1, 2]


def test_bad_sweep_proto():
    engine = cg.Engine(project_id='project-id', proto_version=cg.ProtoVersion.UNDEFINED)
    program = cg.EngineProgram('proj', 'prog', engine.context)
    with pytest.raises(ValueError, match='invalid run context proto version'):
        program.run_sweep(
            processor_id='processor0', run_name="run", device_config_name="config_alias"
        )


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_bad_result_proto(client):
    result = any_pb2.Any()
    result.CopyFrom(_RESULTS_V2)
    result.type_url = 'type.googleapis.com/unknown'
    setup_run_circuit_with_result_(client, result)

    engine = cg.Engine(project_id='project-id', proto_version=cg.engine.engine.ProtoVersion.V2)
    job = engine.run_sweep(
        program=_CIRCUIT,
        processor_id='processor0',
        job_id='job-id',
        params=cirq.Points('a', [1, 2]),
    )
    with pytest.raises(ValueError, match='invalid result proto version'):
        job.results()


def test_bad_program_proto():
    engine = cg.Engine(
        project_id='project-id', proto_version=cg.engine.engine.ProtoVersion.UNDEFINED
    )
    with pytest.raises(ValueError, match='invalid (program|run context) proto version'):
        engine.run_sweep(program=_CIRCUIT, processor_id='processor0')
    with pytest.raises(ValueError, match='invalid program proto version'):
        engine.create_program(_CIRCUIT)


def test_get_program():
    assert cg.Engine(project_id='proj').get_program('prog').program_id == 'prog'


@mock.patch('cirq_google.engine.engine_client.EngineClient.list_programs_async')
def test_list_programs(list_programs_async):
    prog1 = quantum.QuantumProgram(name='projects/proj/programs/prog-YBGR48THF3JHERZW200804')
    prog2 = quantum.QuantumProgram(name='projects/otherproj/programs/prog-V3ZRTV6TTAFNTYJV200804')
    list_programs_async.return_value = [prog1, prog2]

    result = cg.Engine(project_id='proj').list_programs()
    list_programs_async.assert_called_once_with(
        'proj', created_after=None, created_before=None, has_labels=None
    )
    assert [(p.program_id, p.project_id, p._program) for p in result] == [
        ('prog-YBGR48THF3JHERZW200804', 'proj', prog1),
        ('prog-V3ZRTV6TTAFNTYJV200804', 'otherproj', prog2),
    ]


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_create_program(client):
    client().create_program_async.return_value = ('prog', quantum.QuantumProgram())
    result = cg.Engine(project_id='proj').create_program(_CIRCUIT, 'prog')
    client().create_program_async.assert_called_once()
    assert result.program_id == 'prog'


@mock.patch('cirq_google.engine.engine_client.EngineClient.list_jobs_async')
def test_list_jobs(list_jobs_async):
    job1 = quantum.QuantumJob(name='projects/proj/programs/prog1/jobs/job1')
    job2 = quantum.QuantumJob(name='projects/proj/programs/prog2/jobs/job2')
    list_jobs_async.return_value = [job1, job2]

    ctx = EngineContext()
    result = cg.Engine(project_id='proj', context=ctx).list_jobs()
    list_jobs_async.assert_called_once_with(
        'proj',
        None,
        created_after=None,
        created_before=None,
        has_labels=None,
        execution_states=None,
    )
    assert [(j.project_id, j.program_id, j.job_id, j.context, j._job) for j in result] == [
        ('proj', 'prog1', 'job1', ctx, job1),
        ('proj', 'prog2', 'job2', ctx, job2),
    ]


@mock.patch('cirq_google.engine.engine_client.EngineClient.list_jobs_async')
def test_get_job_when_job_exists(list_jobs_async):
    job1 = quantum.QuantumJob(name='projects/proj/programs/prog1/jobs/job1')
    job2 = quantum.QuantumJob(name='projects/proj/programs/prog2/jobs/job2')
    list_jobs_async.return_value = [job1, job2]

    ctx = EngineContext()
    result = cg.Engine(project_id='proj', context=ctx).get_job('job2')
    assert job2 == result._job


@mock.patch('cirq_google.engine.engine_client.EngineClient.list_jobs_async')
def test_get_job_when_job_doesnt_exist(list_jobs_async):
    job1 = quantum.QuantumJob(name='projects/proj/programs/prog1/jobs/job1')
    job2 = quantum.QuantumJob(name='projects/proj/programs/prog2/jobs/job2')
    list_jobs_async.return_value = [job1, job2]

    ctx = EngineContext()
    with pytest.raises(ValueError, match='No job'):
        _ = cg.Engine(project_id='proj', context=ctx).get_job('job3')


@mock.patch('cirq_google.engine.engine_client.EngineClient.list_processors_async')
def test_list_processors(list_processors_async):
    processor1 = quantum.QuantumProcessor(name='projects/proj/processors/xmonsim')
    processor2 = quantum.QuantumProcessor(name='projects/proj/processors/gmonsim')
    list_processors_async.return_value = [processor1, processor2]

    result = cg.Engine(project_id='proj').list_processors()
    list_processors_async.assert_called_once_with('proj')
    assert [p.processor_id for p in result] == ['xmonsim', 'gmonsim']


def test_get_processor():
    assert cg.Engine(project_id='proj').get_processor('xmonsim').processor_id == 'xmonsim'


def test_get_sampler_initializes_max_concurrent_jobs():
    max_concurrent_jobs = 5
    engine = cg.Engine(project_id='proj')
    sampler = engine.get_sampler(processor_id='tmp', max_concurrent_jobs=max_concurrent_jobs)

    assert sampler.max_concurrent_jobs == max_concurrent_jobs


def test_get_sampler_initializes_circuits_per_job():
    engine = cg.Engine(project_id='proj')
    sampler_default = engine.get_sampler(processor_id='tmp')
    assert sampler_default._circuits_per_job == 100
    assert sampler_default.circuits_per_job == 100

    circuits_per_job = 5
    sampler = engine.get_sampler(processor_id='tmp', circuits_per_job=circuits_per_job)
    assert sampler._circuits_per_job == circuits_per_job
    assert sampler.circuits_per_job == circuits_per_job


def test_get_sampler_from_run_name():
    processor_id = 'test_processor_id'
    run = Run(id="test_run_name")
    device_config_name = 'test_config_alias'
    project_id = 'test_proj'
    engine = cg.Engine(project_id=project_id)
    processor = engine.get_processor(processor_id=processor_id)

    processor_sampler = processor.get_sampler(
        device_config_revision=run, device_config_name=device_config_name
    )
    engine_sampler = engine.get_sampler(
        processor_id=processor_id, device_config_revision=run, device_config_name=device_config_name
    )

    assert processor_sampler.run_name == engine_sampler.run_name
    assert processor_sampler.device_config_name == engine_sampler.device_config_name


def test_get_sampler_from_snapshot():
    processor_id = 'test_processor_id'
    snapshot_id = Snapshot(id='test_snapshot_id')
    device_config_name = 'test_config_alias'
    project_id = 'test_proj'
    engine = cg.Engine(project_id=project_id)
    processor = engine.get_processor(processor_id=processor_id)

    processor_sampler = processor.get_sampler(
        device_config_revision=snapshot_id, device_config_name=device_config_name
    )
    engine_sampler = engine.get_sampler(
        processor_id=processor_id,
        device_config_name=device_config_name,
        device_config_revision=snapshot_id,
    )

    assert processor_sampler.snapshot_id == engine_sampler.snapshot_id
    assert processor_sampler.device_config_name == engine_sampler.device_config_name


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_sampler_with_unary_rpcs(client):
    setup_run_circuit_with_result_(client, _RESULTS)

    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=False))
    sampler = engine.get_sampler(processor_id='tmp')
    results = sampler.run_sweep(
        program=_CIRCUIT, params=[cirq.ParamResolver({'a': 1}), cirq.ParamResolver({'a': 2})]
    )
    assert len(results) == 2
    for i, v in enumerate([1, 2]):
        assert results[i].repetitions == 1
        assert results[i].params.param_dict == {'a': v}
        assert results[i].measurements == {'q': np.array([[0]], dtype='uint8')}
    assert client().create_program_async.call_args[0][0] == 'proj'

    with pytest.raises(ValueError, match='list of processors'):
        _ = engine.get_sampler(['test1', 'test2'])


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_sampler_with_stream_rpcs(client):
    setup_run_circuit_with_result_(client, _RESULTS)

    engine = cg.Engine(project_id='proj', context=EngineContext(enable_streaming=True))
    sampler = engine.get_sampler(processor_id='tmp')
    results = sampler.run_sweep(
        program=_CIRCUIT, params=[cirq.ParamResolver({'a': 1}), cirq.ParamResolver({'a': 2})]
    )
    assert len(results) == 2
    for i, v in enumerate([1, 2]):
        assert results[i].repetitions == 1
        assert results[i].params.param_dict == {'a': v}
        assert results[i].measurements == {'q': np.array([[0]], dtype='uint8')}
    assert client().run_job_over_stream.call_args[1]['project_id'] == 'proj'

    with pytest.raises(ValueError, match='list of processors'):
        _ = engine.get_sampler(['test1', 'test2'])


@mock.patch('cirq_google.cloud.quantum.QuantumEngineServiceClient')
def test_get_engine(build):
    # Default project id present.
    with mock.patch('google.auth.default', lambda *args, **kwargs: (None, 'project!')):
        eng = cirq_google.get_engine()
        assert eng.project_id == 'project!'

    # Nothing present.
    with mock.patch('google.auth.default', lambda *args, **kwargs: (None, None)):
        with pytest.raises(EnvironmentError, match='GOOGLE_CLOUD_PROJECT'):
            _ = cirq_google.get_engine()
        _ = cirq_google.get_engine('project!')


@mock.patch('cirq_google.engine.engine_client.EngineClient.get_processor')
def test_get_engine_device(get_processor):
    device_spec = util.pack_any(
        Merge(
            """
valid_qubits: "0_0"
valid_qubits: "1_1"
valid_qubits: "2_2"
valid_targets {
  name: "2_qubit_targets"
  target_ordering: SYMMETRIC
  targets {
    ids: "0_0"
    ids: "1_1"
  }
}
valid_gates {
  gate_duration_picos: 1000
  cz {
  }
}
valid_gates {
  phased_xz {
  }
}
""",
            v2.device_pb2.DeviceSpecification(),
        )
    )

    get_processor.return_value = quantum.QuantumProcessor(device_spec=device_spec)
    device = cirq_google.get_engine_device('rainbow', 'project')
    assert device.metadata.qubit_set == frozenset(
        [cirq.GridQubit(0, 0), cirq.GridQubit(1, 1), cirq.GridQubit(2, 2)]
    )
    device.validate_operation(cirq.X(cirq.GridQubit(2, 2)))
    device.validate_operation(cirq.CZ(cirq.GridQubit(0, 0), cirq.GridQubit(1, 1)))
    with pytest.raises(ValueError):
        device.validate_operation(cirq.X(cirq.GridQubit(1, 2)))
    with pytest.raises(ValueError):
        device.validate_operation(
            cirq.testing.DoesNotSupportSerializationGate()(cirq.GridQubit(0, 0))
        )
    with pytest.raises(ValueError):
        device.validate_operation(cirq.CZ(cirq.GridQubit(1, 1), cirq.GridQubit(2, 2)))


@mock.patch('cirq_google.engine.engine_client.EngineClient.get_quantum_processor_config_async')
def test_get_processor_config_from_snapshot(get_quantum_config_async):
    project_id = "test_project_id"
    processor_id = "test_processor_id"
    snapshot = Snapshot(id="test_snapshot_id")
    config_name = "test_config_name"
    resource_name = (
        f'projects/{project_id}/'
        f'processors/{processor_id}/'
        f'configSnapshots/{snapshot.id}/'
        f'configs/{config_name}'
    )
    quantum_config = quantum.QuantumProcessorConfig(name=resource_name)

    get_quantum_config_async.return_value = quantum_config

    result = cg.Engine(project_id=project_id).get_processor_config(
        processor_id=processor_id, device_config_revision=snapshot, config_name=config_name
    )

    get_quantum_config_async.assert_called_with(
        project_id=project_id,
        processor_id=processor_id,
        device_config_revision=snapshot,
        config_name=config_name,
    )
    assert result.processor_id == processor_id
    assert result.snapshot_id == snapshot.id
    assert result.config_name == config_name
    assert result.run_name == ''


@mock.patch('cirq_google.engine.engine_client.EngineClient.get_quantum_processor_config_async')
def test_get_processor_config_from_run(get_quantum_config_async):
    project_id = "test_project_id"
    processor_id = "test_processor_id"
    snapshot_id = "test_snapshot_id"
    config_name = "test_config_name"
    run = Run(id="test_run_name")
    resource_name = (
        f'projects/{project_id}/'
        f'processors/{processor_id}/'
        f'configSnapshots/{snapshot_id}/'
        f'configs/{config_name}'
    )
    quantum_config = quantum.QuantumProcessorConfig(name=resource_name)

    get_quantum_config_async.return_value = quantum_config

    result = cg.Engine(project_id=project_id).get_processor_config(
        processor_id=processor_id, device_config_revision=run, config_name=config_name
    )

    get_quantum_config_async.assert_called_with(
        project_id=project_id,
        processor_id=processor_id,
        device_config_revision=run,
        config_name=config_name,
    )
    assert result.processor_id == processor_id
    assert result.snapshot_id == snapshot_id
    assert result.run_name == run.id
    assert result.config_name == config_name


@mock.patch('cirq_google.engine.engine_client.EngineClient.get_quantum_processor_config_async')
def test_get_processor_config_from_snapshot_none(get_quantum_config_async):
    project_id = "test_project_id"
    processor_id = "test_processor_id"
    config_name = "test_config_name"

    get_quantum_config_async.return_value = None

    result = cg.Engine(project_id=project_id).get_processor_config(
        processor_id=processor_id, config_name=config_name
    )

    assert result is None


@mock.patch('cirq_google.engine.engine_client.EngineClient.list_quantum_processor_configs_async')
def test_list_processor_configs_from_run(list_processor_configs_async):
    project_id = "test_project_id"
    processor_id = "test_processor_id"
    run = Run(id="test_run_name")
    snapshot_id = 'test_snapshot_id'
    response_parent_resource = (
        f'projects/{project_id}/processors/{processor_id}/configSnapshots/{snapshot_id}'
    )
    expected_configs = [
        quantum.QuantumProcessorConfig(name=f'{response_parent_resource}/configs/test_config_1'),
        quantum.QuantumProcessorConfig(name=f'{response_parent_resource}/configs/test_config_2'),
    ]

    list_processor_configs_async.return_value = expected_configs

    results = cg.Engine(project_id=project_id).list_processor_configs(
        processor_id=processor_id, device_config_revision=run
    )

    list_processor_configs_async.assert_called_once_with(
        project_id=project_id, processor_id=processor_id, device_config_revision=run
    )
    assert [
        (config.config_name, config.processor_id, config.run_name, config.snapshot_id)
        for config in results
    ] == [
        ('test_config_1', processor_id, run.id, snapshot_id),
        ('test_config_2', processor_id, run.id, snapshot_id),
    ]


@mock.patch('cirq_google.engine.engine_client.EngineClient.list_quantum_processor_configs_async')
def test_list_processor_configs_from_run_default(list_processor_configs_async):
    project_id = "test_project_id"
    processor_id = "test_processor_id"
    snapshot_id = "test_snapshot_id"
    response_parent_resource = (
        f'projects/{project_id}/processors/{processor_id}/configSnapshots/{snapshot_id}'
    )
    expected_configs = [
        quantum.QuantumProcessorConfig(name=f'{response_parent_resource}/configs/test_config_1'),
        quantum.QuantumProcessorConfig(name=f'{response_parent_resource}/configs/test_config_2'),
    ]

    list_processor_configs_async.return_value = expected_configs

    results = cg.Engine(project_id=project_id).list_processor_configs(processor_id=processor_id)

    list_processor_configs_async.assert_called_once_with(
        project_id=project_id, processor_id=processor_id, device_config_revision=Run(id='default')
    )
    assert [
        (config.config_name, config.processor_id, config.run_name, config.snapshot_id)
        for config in results
    ] == [
        ('test_config_1', processor_id, 'default', snapshot_id),
        ('test_config_2', processor_id, 'default', snapshot_id),
    ]


@mock.patch('cirq_google.engine.engine_client.EngineClient.list_quantum_processor_configs_async')
def test_list_processor_configs_from_snapshot(list_processor_configs_async):
    project_id = "test_project_id"
    processor_id = "test_processor_id"
    snapshot = Snapshot(id="test_snapshot_id")
    response_parent_resource = (
        f'projects/{project_id}/processors/{processor_id}/configSnapshots/{snapshot.id}'
    )
    expected_configs = [
        quantum.QuantumProcessorConfig(name=f'{response_parent_resource}/configs/test_config_1'),
        quantum.QuantumProcessorConfig(name=f'{response_parent_resource}/configs/test_config_2'),
    ]

    list_processor_configs_async.return_value = expected_configs

    results = cg.Engine(project_id=project_id).list_processor_configs(
        processor_id=processor_id, device_config_revision=snapshot
    )

    list_processor_configs_async.assert_called_once_with(
        project_id=project_id, processor_id=processor_id, device_config_revision=snapshot
    )
    assert [
        (config.config_name, config.processor_id, config.run_name, config.snapshot_id)
        for config in results
    ] == [
        ('test_config_1', processor_id, '', snapshot.id),
        ('test_config_2', processor_id, '', snapshot.id),
    ]


def test_engine_context_serialize_multi_program_errors():
    context = EngineContext()

    # Mapping with non-circuits
    with pytest.raises(TypeError, match='Unrecognized program type'):
        context._serialize_multi_program({'a': 'not a circuit'})

    # Sequence with non-circuits
    with pytest.raises(TypeError, match='Unrecognized program type'):
        context._serialize_multi_program(['not a circuit'])

    # Invalid type
    with pytest.raises(TypeError, match='Unrecognized program type'):
        context._serialize_multi_program(123)

    # invalid proto version
    # Note: ProtoVersion.V1 is blocked in __init__, but UNDEFINED is not.
    context.proto_version = cg.engine.engine.ProtoVersion.UNDEFINED
    with pytest.raises(ValueError, match='invalid program proto version'):
        context._serialize_multi_program([_CIRCUIT])


def test_engine_context_serialize_multi_program_success():
    context = EngineContext()
    # success
    # This should not raise
    context._serialize_multi_program([_CIRCUIT])
    context._serialize_multi_program({'a': _CIRCUIT})


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_engine_create_program_multi(client_mock):
    client_mock().create_program_async.return_value = ('prog', quantum.QuantumProgram())
    engine = cg.Engine(project_id='proj')

    # program is not AbstractCircuit (it's a list)
    engine.create_program([_CIRCUIT], 'prog')
    client_mock().create_program_async.assert_called_once()


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_engine_compile_circuit(client_mock):
    expected_circuit = cirq.Circuit(cirq.X(cirq.GridQubit(1, 1)))
    client_mock().compile_circuit_async.return_value = expected_circuit

    engine = cg.Engine(project_id='proj')
    stim_circuit = "H 0\nCNOT 0 1\nM 0 1"
    qec_recipe = ["recipe1"]
    processor_id = "test_processor_id"
    snapshot = Snapshot(id="snap_1")
    config_name = "test_config"

    result = engine.compile_circuit(
        stim_circuit=stim_circuit,
        qec_recipe=qec_recipe,
        processor_id=processor_id,
        device_config_revision=snapshot,
        config_name=config_name,
    )
    assert result == expected_circuit
    client_mock().compile_circuit_async.assert_called_once_with(
        project_id='proj',
        stim_circuit=stim_circuit,
        qec_recipe=qec_recipe,
        processor_id=processor_id,
        device_config_revision=snapshot,
        config_name=config_name,
    )


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_engine_compile_circuit_with_stim_circuit(client_mock):
    stim = pytest.importorskip("stim")
    expected_circuit = cirq.Circuit(cirq.X(cirq.GridQubit(1, 1)))
    client_mock().compile_circuit_async.return_value = expected_circuit

    engine = cg.Engine(project_id='proj')
    stim_circuit = stim.Circuit("H 0\nCNOT 0 1\nM 0 1")
    qec_recipe = ["recipe1"]
    processor_id = "test_processor_id"

    result = engine.compile_circuit(
        stim_circuit=stim_circuit, qec_recipe=qec_recipe, processor_id=processor_id
    )
    assert result == expected_circuit
    client_mock().compile_circuit_async.assert_called_once_with(
        project_id='proj',
        stim_circuit=stim_circuit,
        qec_recipe=qec_recipe,
        processor_id=processor_id,
        config_name='default',
        device_config_revision=Run(id='default'),
    )


def _setup_calibrate_mocks(client_mock):
    client_mock().calibrate_for_circuit_async.return_value = quantum.QuantumJob(
        name="projects/proj/programs/test_prog/jobs/test_job"
    )
    client_mock().get_job_async.return_value = quantum.QuantumJob(
        name="projects/proj/programs/test_prog/jobs/test_job",
        execution_status={'state': 'SUCCESS'},
        update_time=_DT,
    )
    client_mock().get_job_results_async.return_value = quantum.QuantumResult(
        result=util.pack_any(
            v2.result_pb2.QuantumCircuitCalibration(
                calibrated_parameters=v2.result_pb2.ParameterDict(assignments={'theta': 0.5})
            )
        )
    )


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_engine_calibrate_for_circuit(client_mock):
    expected_resolver = cirq.ParamResolver({'theta': 0.5})
    _setup_calibrate_mocks(client_mock)

    engine = cg.Engine(project_id='proj')
    qec_circuit = cirq.Circuit(cirq.X(cirq.GridQubit(0, 0)))
    processor_id = "test_processor_id"
    snapshot = Snapshot(id="snap_1")
    config_name = "test_config"

    result = engine.calibrate_for_circuit(
        qec_circuit=qec_circuit,
        processor_id=processor_id,
        device_config_revision=snapshot,
        config_name=config_name,
    )
    assert result == expected_resolver
    client_mock().calibrate_for_circuit_async.assert_called_once_with(
        project_id='proj',
        qec_circuit=qec_circuit,
        processor_id=processor_id,
        device_config_revision=snapshot,
        config_name=config_name,
    )
    client_mock().get_job_async.assert_called_once_with('proj', 'test_prog', 'test_job', False)
    client_mock().get_job_results_async.assert_called_once_with('proj', 'test_prog', 'test_job')


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_engine_calibrate_for_circuit_defaults(client_mock):
    expected_resolver = cirq.ParamResolver({'theta': 0.5})
    _setup_calibrate_mocks(client_mock)

    engine = cg.Engine(project_id='proj')
    qec_circuit = cirq.Circuit(cirq.X(cirq.GridQubit(0, 0)))
    processor_id = "test_processor_id"

    result = engine.calibrate_for_circuit(qec_circuit=qec_circuit, processor_id=processor_id)
    assert result == expected_resolver
    client_mock().calibrate_for_circuit_async.assert_called_once_with(
        project_id='proj',
        qec_circuit=qec_circuit,
        processor_id=processor_id,
        device_config_revision=Run(id='default'),
        config_name="default",
    )
    client_mock().get_job_async.assert_called_once_with('proj', 'test_prog', 'test_job', False)
    client_mock().get_job_results_async.assert_called_once_with('proj', 'test_prog', 'test_job')


@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_engine_calibrate_for_circuit_no_results_raises(client_mock):
    _setup_calibrate_mocks(client_mock)
    client_mock().get_job_results_async.return_value = quantum.QuantumResult(
        result=util.pack_any(v2.result_pb2.Result())
    )

    engine = cg.Engine(project_id='proj')
    qec_circuit = cirq.Circuit(cirq.X(cirq.GridQubit(0, 0)))
    processor_id = "test_processor_id"

    with pytest.raises(ValueError, match="No calibration results returned for job test_job."):
        engine.calibrate_for_circuit(qec_circuit=qec_circuit, processor_id=processor_id)


@pytest.mark.parametrize('enable_streaming', [True, False])
@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_sweep_generator_params_with_omit_result_params(
    client: mock.MagicMock, enable_streaming: bool
) -> None:
    proto = v2.result_pb2.Result(params_omitted=True)
    for _ in range(2):
        sr = proto.sweep_results.add()
        sr.repetitions = 1
        pr = sr.parameterized_results.add()
        mr = pr.measurement_results.add()
        mr.key = 'q'
        qmr = mr.qubit_measurement_results.add()
        qmr.qubit.id = '5_2'
        qmr.results = b'\x00'
    setup_run_circuit_with_result_(client, util.pack_any(proto))

    engine = cg.Engine(
        project_id='proj',
        context=EngineContext(
            proto_version=cg.engine.engine.ProtoVersion.V2,
            enable_streaming=enable_streaming,
            omit_result_params=True,
        ),
    )
    params_gen = (cirq.ParamResolver({'a': v}) for v in (1, 2))
    job = engine.run_sweep(
        program=_CIRCUIT, processor_id='processor0', job_id='job-id', params=params_gen
    )
    results = job.results()
    assert [r.params for r in results] == [
        cirq.ParamResolver({'a': 1}),
        cirq.ParamResolver({'a': 2}),
    ]


@pytest.mark.parametrize('enable_streaming', [True, False])
@mock.patch('cirq_google.engine.engine_client.EngineClient', autospec=True)
def test_run_sweep_does_not_stash_sweeps_when_omit_result_params_false(
    client: mock.MagicMock, enable_streaming: bool
) -> None:
    setup_run_circuit_with_result_(client, _RESULTS_V2)
    engine = cg.Engine(
        project_id='proj',
        context=EngineContext(
            proto_version=cg.engine.engine.ProtoVersion.V2,
            enable_streaming=enable_streaming,
            omit_result_params=False,
        ),
    )
    job = engine.run_sweep(
        program=_CIRCUIT,
        processor_id='processor0',
        job_id='job-id',
        params=cirq.Points('a', [1.0, 2.0]),
    )
    assert job._sweeps is None
