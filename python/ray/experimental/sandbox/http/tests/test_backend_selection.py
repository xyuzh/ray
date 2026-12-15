"""How the REST app and the gRPC facade pick a sandbox's backend, and what
they answer when the backend can't do something.

The hosts here build their ``SandboxRuntime`` as deployed hosts do, on the
in-memory ``FakeBackend`` that ``FAKE_BACKEND`` names, so no runsc is needed.
"""

import asyncio
import sys
import time
from typing import Any, Tuple

import pytest
from fastapi.testclient import TestClient
from grpc import StatusCode

from ray.experimental.sandbox.backend.registry import RAY_SANDBOX_BACKEND_ENV
from ray.experimental.sandbox.http._proto import (
    sandbox_control_pb2 as api_pb2,
    sandbox_exec_pb2 as sr_pb2,
)
from ray.experimental.sandbox.http.app import create_app
from ray.experimental.sandbox.http.grpc_facade import RaySandboxFacade
from ray.experimental.sandbox.http.schemas import SandboxAPISettings
from ray.experimental.sandbox.http.tests.conftest import (
    FAKE_BACKEND,
    FakeResolver,
    RealRuntimeResolver,
)

BASE = "/api/v1/sandboxes"


@pytest.fixture(autouse=True)
def _no_backend_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RAY_SANDBOX_BACKEND_ENV, raising=False)


def _create(client: TestClient, **request: Any) -> Any:
    return client.post(BASE, json={"image": "busybox", **request})


def _running(client: TestClient, sandbox_id: str) -> dict:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        info = client.get(f"{BASE}/{sandbox_id}", params={"wait_seconds": 1}).json()
        if info["status"] not in ("pending", "pulling", "starting"):
            assert info["status"] == "running", info
            return info
    raise AssertionError("sandbox never reached running")


def _backend_of(resolver: FakeResolver, sandbox_id: str) -> Any:
    return resolver.handles[sandbox_id].host._runtime.backend


def test_rest_sandbox_runs_on_the_backend_it_names() -> None:
    resolver = RealRuntimeResolver()
    settings = SandboxAPISettings(allowed_backends=["gvisor", FAKE_BACKEND])
    with TestClient(create_app(settings, handle_resolver=resolver)) as client:
        created = _create(client, backend=FAKE_BACKEND)
        assert created.status_code == 202, created.text
        assert created.json()["backend"] == FAKE_BACKEND
        sandbox_id = created.json()["sandbox_id"]
        assert _running(client, sandbox_id)["backend"] == FAKE_BACKEND
        backend = _backend_of(resolver, sandbox_id)
        assert type(backend).__name__ == "FakeBackend"
        assert [config.image for config in backend.configs] == ["busybox"]


def test_nothing_set_builds_the_runtime_from_the_workers_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no backend anywhere, a host builds ``SandboxRuntime()``, which
    reads the worker's RAY_SANDBOX_BACKEND."""
    monkeypatch.setenv(RAY_SANDBOX_BACKEND_ENV, FAKE_BACKEND)
    resolver = RealRuntimeResolver()
    with TestClient(create_app(handle_resolver=resolver)) as client:
        created = _create(client)
        assert created.json()["backend"] is None
        sandbox_id = created.json()["sandbox_id"]
        assert resolver.handles[sandbox_id].host._spec["backend"] is None
        assert _running(client, sandbox_id)["backend"] == FAKE_BACKEND
        assert type(_backend_of(resolver, sandbox_id)).__name__ == "FakeBackend"

    async def facade_sandbox() -> Any:
        facade = RaySandboxFacade(handle_resolver=resolver)
        return await _facade_sandbox(facade, resolver)

    host = asyncio.run(facade_sandbox())
    assert host._spec["backend"] is None
    assert type(host._runtime.backend).__name__ == "FakeBackend"


@pytest.mark.parametrize(
    "settings, request_backend, status, backend",
    [
        # Nothing set: a request may name no backend.
        ({}, None, 202, None),
        ({}, "gvisor", 403, None),
        ({}, FAKE_BACKEND, 403, None),
        ({}, "qemu", 422, None),
        # The default is allowed without being listed.
        ({"default_backend": "substrate"}, None, 202, "substrate"),
        ({"default_backend": "substrate"}, "SubStrate", 202, "substrate"),
        ({"default_backend": "substrate"}, "gvisor", 403, None),
        (
            {
                "default_backend": "substrate",
                "allowed_backends": ["substrate", "gvisor"],
            },
            " GVisor ",
            202,
            "gvisor",
        ),
        # An import path is allowed only as listed.
        ({"allowed_backends": [FAKE_BACKEND]}, FAKE_BACKEND, 202, FAKE_BACKEND),
        (
            {"allowed_backends": [FAKE_BACKEND]},
            "ray.experimental.sandbox.http.tests.conftest:FakeSandboxRuntime",
            403,
            None,
        ),
        ({"allowed_backends": [FAKE_BACKEND]}, "no_such_module_xyz:Backend", 403, None),
    ],
)
def test_rest_backend_allow_list(settings, request_backend, status, backend) -> None:
    resolver = FakeResolver()
    app = create_app(SandboxAPISettings(**settings), handle_resolver=resolver)
    with TestClient(app) as client:
        response = _create(client, backend=request_backend)
    assert response.status_code == status, response.text
    if status == 403:
        assert response.json()["error"]["code"] == "forbidden"
    if status != 202:
        assert resolver.handles == {}
        assert "no_such_module_xyz" not in sys.modules
        return
    sandbox_id = response.json()["sandbox_id"]
    assert resolver.handles[sandbox_id].host._spec["backend"] == backend


def test_backend_settings_are_checked_when_the_app_is_built() -> None:
    with pytest.raises(ValueError, match="isn't in allowed_backends"):
        SandboxAPISettings(default_backend="substrate", allowed_backends=["gvisor"])
    for bad in (
        {"default_backend": "qemu"},
        {"allowed_backends": ["gvisor", "qemu"]},
        {"allowed_backends": ["pkg.module:"]},
    ):
        with pytest.raises(ValueError, match="qemu|pkg.module"):
            SandboxAPISettings(**bad)
    settings = SandboxAPISettings(default_backend=" Substrate ")
    assert settings.default_backend == "substrate"
    assert settings.allowed_backends == ["substrate"]
    assert SandboxAPISettings().allowed_backends == []


class _Aborted(Exception):
    def __init__(self, code: StatusCode, details: str) -> None:
        super().__init__(code, details)
        self.code = code


class _Context:
    """The parts of a ``grpc.aio`` servicer context the facade uses."""

    def invocation_metadata(self) -> Tuple[Any, ...]:
        return ()

    async def abort(self, code: StatusCode, details: str) -> None:
        raise _Aborted(code, details)


async def _facade_sandbox(facade: RaySandboxFacade, resolver: FakeResolver) -> Any:
    """Create a sandbox through the facade; return its running host."""
    image = await facade.ImageGetOrCreate(
        api_pb2.ImageGetOrCreateRequest(
            image=api_pb2.Image(dockerfile_commands=["FROM busybox"])
        ),
        _Context(),
    )
    created = await facade.SandboxCreate(
        api_pb2.SandboxCreateRequest(
            app_id="ap-test", definition=api_pb2.Sandbox(image_id=image.image_id)
        ),
        _Context(),
    )
    host = resolver.handles[created.sandbox_id].host
    for _ in range(200):
        if host._status == "running":
            return host
        assert host._status in ("pending", "pulling", "starting"), host._error
        await asyncio.sleep(0.01)
    raise AssertionError("sandbox never reached running")


def test_facade_sandboxes_run_on_the_default_backend() -> None:
    resolver = RealRuntimeResolver()
    settings = SandboxAPISettings(default_backend=FAKE_BACKEND)
    host = asyncio.run(
        _facade_sandbox(RaySandboxFacade(settings, handle_resolver=resolver), resolver)
    )
    assert host._spec["backend"] == FAKE_BACKEND
    assert type(host._runtime.backend).__name__ == "FakeBackend"
    assert host._info()["backend"] == FAKE_BACKEND


def test_what_the_backend_cant_do_is_unimplemented() -> None:
    """NotImplementedError from a backend is 501 on REST and UNIMPLEMENTED on
    the facade, for every call that reaches the backend."""
    resolver = RealRuntimeResolver()
    settings = SandboxAPISettings(default_backend=FAKE_BACKEND)
    with TestClient(create_app(settings, handle_resolver=resolver)) as client:
        sandbox_id = _create(client).json()["sandbox_id"]
        _running(client, sandbox_id)
        url = f"{BASE}/{sandbox_id}/files"
        assert client.put(url, params={"path": "/a"}, content=b"x").status_code == 204
        response = client.put(url, params={"path": "/a", "append": True}, content=b"y")
        assert response.status_code == 501, response.text
        assert response.json()["error"] == {
            "code": "unsupported",
            "message": "FakeBackend can't append to a file",
        }

    async def set_network_access() -> StatusCode:
        facade = RaySandboxFacade(settings, handle_resolver=resolver)
        host = await _facade_sandbox(facade, resolver)
        request = sr_pb2.TaskSetNetworkAccessRequest(
            task_id=host._sandbox_id,
            network_access=api_pb2.NetworkAccess(
                network_access_type=api_pb2.NetworkAccess.ALLOWLIST,
                allowed_cidrs=["10.0.0.0/8"],
            ),
        )
        with pytest.raises(_Aborted) as aborted:
            # FakeBackend keeps BaseSandboxBackend's set_egress_allowlist.
            await facade.TaskSetNetworkAccess(request, _Context())
        return aborted.value.code

    assert asyncio.run(set_network_access()) == StatusCode.UNIMPLEMENTED


if __name__ == "__main__":
    sys.exit(pytest.main(["-sv", __file__]))
