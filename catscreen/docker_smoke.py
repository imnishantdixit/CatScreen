"""Smoke-test the built image the way the demo laptop will run it, with NO network at all.

    python -m catscreen.docker_smoke [--image catscreen:demo]

Starts the container with `--network none`, waits for the healthcheck, renders every page inside
the container (Streamlit AppTest), checks the log never printed an "External URL" (public-IP
lookup), and writes reports/docker_smoke.json. Always removes the container it started.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import uuid

from catscreen.common.io import get_logger, workdir

log = get_logger("docker_smoke")

INSIDE = r"""
import json, time
from streamlit.testing.v1 import AppTest
out = {}
for p in ["Home.py", "pages/1_Catalyst_Screener.py", "pages/2_Screening_Map.py", "pages/3_Inhibitor_QSAR.py"]:
    t0 = time.perf_counter()
    at = AppTest.from_file(p, default_timeout=180).run()
    out[p] = {"exceptions": [e.value for e in at.exception], "seconds": round(time.perf_counter() - t0, 2),
              "metrics": [m.value for m in at.metric][:2]}
print("SMOKE_JSON" + json.dumps(out))
"""


def sh(*args: str, check: bool = True, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(list(args), capture_output=True, text=True, check=check, timeout=timeout)


def run(image: str = "catscreen:demo", timeout_s: int = 240) -> dict:
    name = f"catscreen-smoke-{uuid.uuid4().hex[:8]}"
    res: dict = {"image": image, "ok": False}
    try:
        res["image_id"] = sh("docker", "image", "inspect", "--format", "{{.Id}}", image).stdout.strip()
        size = sh("docker", "image", "inspect", "--format", "{{.Size}}", image).stdout
        res["image_size_GB"] = round(int(size) / 1e9, 2)
        t0 = time.perf_counter()
        sh("docker", "run", "-d", "--name", name, "--network", "none", image)
        status = ""
        while time.perf_counter() - t0 < timeout_s:
            status = sh("docker", "inspect", "--format", "{{.State.Health.Status}}", name).stdout.strip()
            if status in ("healthy", "unhealthy"):
                break
            time.sleep(2)
        res["health"] = status
        res["healthy_after_s"] = round(time.perf_counter() - t0, 1)
        if status != "healthy":
            res["log_tail"] = sh("docker", "logs", "--tail", "40", name, check=False).stderr[-3000:]
            return res
        inside = sh("docker", "exec", name, "python", "-c", INSIDE, timeout=900)
        pages = json.loads(inside.stdout.split("SMOKE_JSON", 1)[1])
        res["pages"] = {p: ("ok" if not v["exceptions"] else v["exceptions"][0][:200]) for p, v in pages.items()}
        res["page_seconds"] = {p: v["seconds"] for p, v in pages.items()}
        res["qsar_metrics"] = pages["pages/3_Inhibitor_QSAR.py"]["metrics"]
        logs = sh("docker", "logs", name, check=False)
        res["external_ip_lookup"] = "External URL" in logs.stdout + logs.stderr
        res["ok"] = all(v == "ok" for v in res["pages"].values()) and not res["external_ip_lookup"]
        return res
    finally:
        sh("docker", "rm", "-f", name, check=False)
        out = workdir() / "reports" / "docker_smoke.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
        log.info("docker smoke: %s", json.dumps({k: v for k, v in res.items() if k != "log_tail"}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default="catscreen:demo")
    a = ap.parse_args()
    raise SystemExit(0 if run(a.image)["ok"] else 1)


if __name__ == "__main__":
    main()
