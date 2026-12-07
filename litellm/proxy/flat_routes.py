"""FastAPI 0.137+ keeps included routers as tree nodes; the proxy's route-table logic needs the flat table 0.136 built."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Final

import fastapi.routing
from fastapi import FastAPI
from fastapi.routing import APIRoute
from starlette.routing import BaseRoute

if TYPE_CHECKING:
    from fastapi.routing import RouteContext

_ITER_ROUTE_CONTEXTS: Final[Callable[[Iterable[BaseRoute]], Iterator["RouteContext"]] | None] = getattr(
    fastapi.routing, "iter_route_contexts", None
)

_MERGED_ON_INCLUDE: Final = (
    "tags",
    "dependencies",
    "responses",
    "deprecated",
    "include_in_schema",
    "response_class",
    "dependency_overrides_provider",
    "callbacks",
    "generate_unique_id_function",
    "strict_content_type",
)
_OWN_TO_THE_ROUTE: Final = (
    "response_model",
    "status_code",
    "summary",
    "description",
    "response_description",
    "methods",
    "operation_id",
    "response_model_include",
    "response_model_exclude",
    "response_model_by_alias",
    "response_model_exclude_unset",
    "response_model_exclude_defaults",
    "response_model_exclude_none",
    "openapi_extra",
    "name",
)


def _materialize(context: "RouteContext") -> BaseRoute:
    original: Final = context.original_route
    if not isinstance(original, APIRoute):
        effective: Final = getattr(context, "_effective_route")  # pyright: ignore[reportAny]  # RouteContext keeps the prefixed starlette route private
        if not isinstance(effective, BaseRoute):
            raise TypeError(f"cannot flatten included route {original!r}")
        return effective
    options: Final[Mapping[str, object]] = {name: getattr(context, name) for name in _MERGED_ON_INCLUDE} | {
        name: getattr(original, name) for name in _OWN_TO_THE_ROUTE
    }
    return type(original)(context.path, original.endpoint, **options)  # pyright: ignore[reportArgumentType]  # the options are APIRoute's own keywords


def flatten_routes(routes: Iterable[BaseRoute]) -> list[BaseRoute]:  # mutable-ok: assigned to Router.routes, a list
    if _ITER_ROUTE_CONTEXTS is None:
        return list(routes)
    flat: Final[list[BaseRoute]] = []  # mutable-ok: local accumulator
    for route in routes:
        contexts = tuple(_ITER_ROUTE_CONTEXTS([route]))
        if len(contexts) == 1 and contexts[0].original_route is route:
            flat.append(route)
        else:
            flat.extend(_materialize(context) for context in contexts)
    return flat


def flatten_app_routes(app: FastAPI) -> None:
    app.router.routes[:] = flatten_routes(app.router.routes)  # rebind-ok: the app owns its route table
