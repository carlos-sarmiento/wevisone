from __future__ import annotations

import pytest
from fastapi.routing import APIRoute

from wevisone_service.app import OPENAPI_PATH
from wevisone_service.protocol import TASKS


def test_get_serves_the_document_without_credentials(client) -> None:
    response = client.get(OPENAPI_PATH, follow_redirects=False)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.headers["cache-control"] == "public, max-age=300"
    document = response.json()
    assert document["openapi"].startswith("3.")
    registered = {
        (route.path, method.lower())
        for route in client.app.routes
        if isinstance(route, APIRoute) and route.include_in_schema
        for method in route.methods
    }
    documented = {(path, method) for path, item in document["paths"].items() for method in item}
    assert registered == documented
    assert OPENAPI_PATH not in document["paths"]
    task = document["paths"]["/v1/responses"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    assert task["properties"]["metadata"]["properties"]["task"]["enum"] == list(TASKS)


def test_head_is_public(client) -> None:
    response = client.head(OPENAPI_PATH)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.content == b""


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_other_methods_are_rejected(client, method: str) -> None:
    assert client.request(method, OPENAPI_PATH).status_code == 405


@pytest.mark.parametrize(
    "path",
    [
        "/docs",
        "/redoc",
        "/openapi.json",
        "/v1/openapi.json",
        "/.well-known/openapi.json/",
        "/.well-known/openapi",
        "/.well-known/openapi.jsonx",
    ],
)
def test_old_docs_and_nearby_paths_do_not_serve_the_document(client, path: str) -> None:
    response = client.get(path, follow_redirects=False)
    assert response.status_code != 200
    assert '"openapi"' not in response.text
