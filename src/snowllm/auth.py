# SPDX-License-Identifier: Apache-2.0
from .access import (ADMIN_KEY_ENV, API_KEY_ENV, WEBUI_BASIC_USERNAME, auth_enabled,
                     authorized, generated_key, is_loopback, read_key, startup_key)


def bearer_headers(key):
    return {"Authorization": f"Bearer {key}"} if key else {}


def unauthorized(*, admin=False):
    from starlette.responses import JSONResponse
    challenge = 'Basic realm="SnowLLM WebUI"' if admin else "Bearer"
    return JSONResponse({"error": {"message": "Missing or invalid API key", "type": "authentication_error"}},
                        status_code=401, headers={"WWW-Authenticate": challenge, "Cache-Control": "no-store"})


def inference_auth_failure(request, key, *, ready):
    if key is None:
        return None
    path = request.url.path
    if authorized(request.headers, key, messages=path in ("/v1/messages", "/v1/messages/count_tokens")):
        return None
    if path == "/health" and request.method == "GET" and "authorization" not in request.headers:
        from starlette.responses import JSONResponse
        return JSONResponse({"status": "ok" if ready else "unavailable"}, status_code=200 if ready else 503)
    return unauthorized()
