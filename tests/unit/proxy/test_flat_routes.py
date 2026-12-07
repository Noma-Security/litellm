from collections.abc import Mapping, Sequence
from typing import Final

import pytest
from fastapi import APIRouter, Depends, FastAPI, Request, WebSocket
from fastapi.routing import APIRoute, APIWebSocketRoute
from fastapi.testclient import TestClient
from starlette.responses import PlainTextResponse, Response
from starlette.routing import BaseRoute, Route

from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy import proxy_server
from litellm.proxy._lazy_features import attach_lazy_features, register_all_features
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.callback_lifecycle import setup_proxy_callbacks
from litellm.proxy.flat_routes import flatten_app_routes, flatten_routes
from litellm.proxy.route_priority import hot_routes_first


class _MarkedRoute(APIRoute):
    pass


def _gate() -> None:
    return None


async def _ok(request: Request) -> Mapping[str, str]:
    return {"route": str(getattr(request.scope["route"], "path"))}  # pyright: ignore[reportAny]  # scope["route"] is untyped


def _by_path(app: FastAPI, path: str) -> Sequence[BaseRoute]:
    return [route for route in app.router.routes if getattr(route, "path", None) == path]


def test_an_included_route_is_flat_and_keeps_prefix_tags_dependencies_and_route_class():
    router: Final = APIRouter(route_class=_MarkedRoute, tags=["own"])
    router.add_api_route("/things", _ok, methods=["GET"], tags=["route"])
    app: Final = FastAPI()
    app.include_router(router, prefix="/api", tags=["included"], dependencies=[Depends(_gate)])
    flatten_app_routes(app)

    (route,) = _by_path(app, "/api/things")

    assert type(route) is _MarkedRoute
    assert route.tags == ["included", "own", "route"]
    assert [dependency.dependency for dependency in route.dependencies] == [_gate]
    assert route.dependency_overrides_provider is app


def test_a_request_to_an_included_route_sees_the_flat_route_in_scope():
    router: Final = APIRouter()
    router.add_api_route("/things", _ok, methods=["GET"])
    app: Final = FastAPI()
    app.include_router(router, prefix="/api")
    flatten_app_routes(app)

    response: Final = TestClient(app).get("/api/things")

    assert response.json() == {"route": "/api/things"}


def test_nested_routers_flatten_to_one_prefixed_route_each():
    inner: Final = APIRouter()
    inner.add_api_route("/leaf", _ok, methods=["GET"])
    outer: Final = APIRouter()
    outer.include_router(inner, prefix="/inner")
    app: Final = FastAPI()
    app.include_router(outer, prefix="/outer")
    flatten_app_routes(app)

    assert len(_by_path(app, "/outer/inner/leaf")) == 1
    assert all(hasattr(route, "path") for route in app.router.routes)


def test_websocket_and_plain_starlette_routes_in_an_included_router_are_prefixed():
    async def live(websocket: WebSocket) -> None:
        await websocket.close()

    async def plain_page(request: Request) -> Response:
        return PlainTextResponse("ok")

    router: Final = APIRouter()
    router.add_api_websocket_route("/live", live)
    router.add_route("/plain", plain_page, methods=["GET"])
    app: Final = FastAPI()
    app.include_router(router, prefix="/api")
    flatten_app_routes(app)

    (websocket,) = _by_path(app, "/api/live")
    (plain,) = _by_path(app, "/api/plain")

    assert isinstance(websocket, APIWebSocketRoute)
    assert type(plain) is Route


def test_flatten_routes_returns_routes_that_are_already_flat_by_identity():
    plain: Final = Route("/a", _ok)

    assert flatten_routes([plain])[0] is plain


def test_a_hot_route_in_an_included_router_moves_to_the_front():
    other: Final = APIRouter()
    other.add_api_route("/other", _ok, methods=["GET"])
    hot: Final = APIRouter()
    hot.add_api_route("/chat/completions", _ok, methods=["POST"])
    app: Final = FastAPI()
    app.include_router(other)
    app.include_router(hot, prefix="/v1")
    flatten_app_routes(app)

    assert getattr(hot_routes_first(app.router.routes)[0], "path", None) == "/v1/chat/completions"


def test_the_proxy_app_route_table_has_no_included_router_nodes():
    assert [route for route in proxy_server.app.router.routes if not hasattr(route, "path")] == []


def test_registering_every_lazy_feature_leaves_the_route_table_flat():
    app: Final = FastAPI()

    register_all_features(app)

    assert len(app.router.routes) > 100
    assert [route for route in app.router.routes if not hasattr(route, "path")] == []


def test_attaching_lazy_features_keeps_the_route_table_flat():
    router: Final = APIRouter()
    router.add_api_route("/things", _ok, methods=["GET"])
    app: Final = FastAPI()
    app.include_router(router, prefix="/api")

    attach_lazy_features(app)

    assert len(_by_path(app, "/api/things")) == 1
    assert [route for route in app.router.routes if not hasattr(route, "path")] == []


def test_a_lazy_feature_register_fn_leaves_the_table_flat():
    from types import SimpleNamespace

    from litellm.proxy._lazy_features import LazyFeature

    router: Final = APIRouter()
    router.add_api_route("/things", _ok, methods=["GET"])
    app: Final = FastAPI()
    feature: Final = LazyFeature(name="things", module_path="things", path_prefixes=("/things",))
    feature.register_fn(app, SimpleNamespace(router=router))

    assert _by_path(app, "/things")
    assert all(hasattr(route, "path") for route in app.router.routes)


class _NestedRouterCallback(CustomLogger):
    async def async_setup_proxy(self) -> APIRouter:
        inner: Final = APIRouter(prefix="/inner")
        inner.add_api_route("/status", _ok, methods=["GET"])
        outer: Final = APIRouter(prefix="/plugin")
        outer.include_router(inner)
        return outer


@pytest.mark.asyncio
async def test_a_callback_router_with_a_nested_router_is_accepted_and_lands_flat_behind_key_auth():
    app: Final = FastAPI()
    await setup_proxy_callbacks(app, [_NestedRouterCallback()])

    routes: Final = _by_path(app, "/plugin/inner/status")
    assert [route for route in app.router.routes if not hasattr(route, "path")] == []
    assert len(routes) == 1 and isinstance(routes[0], APIRoute), routes
    assert user_api_key_auth in [dep.dependency for dep in routes[0].dependencies], routes[0].dependencies
