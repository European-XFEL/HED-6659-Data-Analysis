from collections import ChainMap
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

CONTEXT = (
    Path(__file__).resolve().parents[1] / "contexts" / "metro" / "context_6659_11658.py"
)


@pytest.fixture
def stages(monkeypatch):
    import zmq
    from metropc.stage import PoolContext, ReduceContext, StageZmqContext

    with ExitStack() as exits:

        def start(source, *, subscriptions, features=(), parameters=None, patch=None):
            address = f"inproc://test-metro-{uuid4()}"
            reduce_address, output_address = address + "-reduce", address + "-output"

            def create_stage(cls, identity):
                const_data = {}
                internal = {"internal#identity": identity}
                runner = SimpleNamespace(
                    const_data=const_data,
                    pipeline_data=ChainMap(const_data, internal),
                    sockets=zmq.Poller(),
                    feedback={},
                )
                cls.prepare_stage(runner, reduce_address, output_address)
                exits.callback(cls.finalize_stage, runner)
                ctx = cls(
                    source,
                    path=str(CONTEXT),
                    event_alias="train",
                    features=features,
                    parameters=parameters,
                    sr=runner,
                )
                # Metro reloads local modules when it constructs each stage.
                if patch is not None:
                    monkeypatch.setattr(*patch)
                internal["internal#context"] = ctx
                return ctx

            reduce = create_stage(ReduceContext, "reduce")
            workers = [create_stage(PoolContext, f"pool{i}") for i in range(2)]
            receiver = exits.enter_context(StageZmqContext.instance().socket(zmq.SUB))
            names = (*subscriptions, "event")
            for name in names:
                receiver.setsockopt_string(zmq.SUBSCRIBE, name)
            receiver.connect(output_address)
            for _ in names:
                assert reduce.sr.sockets.poll(2000)
                reduce.serve_output()

            def send(worker, tid, sequence, paths=None, *, expected_state="done"):
                event = {
                    "internal#train_id": tid,
                    "internal#ctx_version": 0,
                    "internal#sequence_id": sequence,
                    **(paths or {}),
                }
                workers[worker].on_event(event)
                assert reduce.sr.sockets.poll(2000)
                reduce.serve_reduce()

                messages = {}
                while receiver.poll(2000):
                    opcode, data = receiver.recv_protocol()
                    if opcode == b"event":
                        assert data["state"] == expected_state
                        assert data["train_id"] == tid
                        return messages
                    messages[opcode.decode()] = data["data"]
                pytest.fail(f"Metro failed to emit an event after train {tid}")

            send.set_parameters = reduce.on_params
            return send

        yield start
