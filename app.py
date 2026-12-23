"""BanditLabs: an interactive multi-armed bandit lab built with Flask."""

from __future__ import annotations

import os
from threading import Lock

from flask import Flask, jsonify, render_template, request

from banditlabs.simulation import (
    ArenaStore,
    ConfigError,
    run_benchmark,
    run_drift_experiment,
)
from banditlabs.wordmark import pixel_wordmark

app = Flask(__name__)
app.json.ensure_ascii = False
app.json.sort_keys = False
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

NAV_ITEMS = [
    {
        "id": "index",
        "num": "00",
        "label": "Manual",
        "hint": "The exploration problem",
        "endpoint": "index",
    },
    {
        "id": "arena",
        "num": "01",
        "label": "Live arena",
        "hint": "One bandit, one pull at a time",
        "endpoint": "arena",
    },
    {
        "id": "benchmark",
        "num": "02",
        "label": "Benchmark",
        "hint": "Four strategies, many runs",
        "endpoint": "benchmark",
    },
    {
        "id": "drift",
        "num": "03",
        "label": "Drift lab",
        "hint": "When the arms move",
        "endpoint": "drift_lab",
    },
    {
        "id": "methods",
        "num": "04",
        "label": "Reference",
        "hint": "Rules, testbed, sources",
        "endpoint": "methods",
    },
]

arena_store = ArenaStore()
arena_lock = Lock()


@app.context_processor
def inject_globals() -> dict:
    return {"nav_items": NAV_ITEMS, "pixel_wordmark": pixel_wordmark}


@app.after_request
def add_response_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(ConfigError)
def handle_config_error(error: ConfigError):
    if request.path.startswith("/api/"):
        return jsonify({"error": str(error)}), 400
    return str(error), 400


@app.errorhandler(413)
def handle_too_large(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "The request is too large."}), 413
    return "The request is too large.", 413


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


@app.get("/")
def index():
    return render_template("index.html", active_page="index")


@app.get("/arena")
def arena():
    return render_template("arena.html", active_page="arena")


@app.get("/benchmark")
def benchmark():
    return render_template("benchmark.html", active_page="benchmark")


@app.get("/drift")
def drift_lab():
    return render_template("drift.html", active_page="drift")


@app.get("/methods")
def methods():
    return render_template("methods.html", active_page="methods")


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------


@app.post("/api/arena/new")
def api_arena_new():
    payload = request.get_json(silent=True)
    with arena_lock:
        session = arena_store.create(payload)
    return jsonify(session.snapshot())


@app.post("/api/arena/step")
def api_arena_step():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ConfigError("The request body must be a JSON object.")
    try:
        with arena_lock:
            session = arena_store.get(payload.get("session_id"))
            snapshot = session.step(payload.get("count", 1))
    except KeyError as error:
        return jsonify({"error": str(error.args[0])}), 404
    return jsonify(snapshot)


@app.post("/api/benchmark/run")
def api_benchmark_run():
    payload = request.get_json(silent=True)
    result = run_benchmark(payload)
    return jsonify(result)


@app.post("/api/drift/run")
def api_drift_run():
    payload = request.get_json(silent=True)
    result = run_drift_experiment(payload)
    return jsonify(result)


if __name__ == "__main__":
    # Use BANDITLABS_PORT to override; a generic PORT variable can collide with other local tools.
    port = int(os.environ.get("BANDITLABS_PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
