#!/usr/bin/env python3
"""
demo/web.py — Flask front end for the evidential graph reasoner.

Usage:
    # From the repo root:
    pip install -r demo/requirements.txt   # once
    python -m demo.web                     # visit http://127.0.0.1:5050

The server is a pure wrapper: it collects (evidence, claim) via an HTML form,
calls demo.pipeline.check_claim(), and renders the result. No pipeline logic
lives here.
"""
from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, render_template, request

from demo.pipeline import check_claim, verdict_label

HERE = Path(__file__).resolve().parent
app = Flask(
    __name__,
    template_folder=str(HERE / "templates"),
    static_folder=str(HERE / "static"),
)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    claim = ""
    evidence = ""
    tau = 0.60
    if request.method == "POST":
        claim    = (request.form.get("claim", "") or "").strip()
        evidence = (request.form.get("evidence", "") or "").strip()
        no_cache = bool(request.form.get("no_cache"))
        try:
            tau = float(request.form.get("tau", "0.60"))
        except ValueError:
            tau = 0.60
        if not claim or not evidence:
            error = "Both claim and evidence text are required."
        else:
            try:
                result = check_claim(evidence=evidence, claim=claim, tau=tau,
                                     use_cache=not no_cache, verbose=False)
                result["verdict_label"] = verdict_label(result["verdict"])
            except Exception as e:
                error = f"Pipeline error: {type(e).__name__}: {e}"
    return render_template(
        "index.html",
        claim=claim, evidence=evidence, tau=tau,
        result=result, error=error,
    )


if __name__ == "__main__":
    host = os.environ.get("DEMO_HOST", "127.0.0.1")
    port = int(os.environ.get("DEMO_PORT", "5050"))
    debug = os.environ.get("DEMO_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)
