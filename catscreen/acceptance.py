"""Acceptance report (the guide's acceptance table) and golden predictions, computed from artifacts.

    python -m catscreen.acceptance            # models/acceptance.json (shown on the app's Home page)
    python -m catscreen.acceptance --golden   # also (re)write models/golden_predictions.json

Status per row: "met", "not met" (the gap is shown in the app), "pending" (needs a person or a
blocked input), "preview" (Module A is synthetic in this workdir). Nothing is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from datetime import UTC, datetime

import numpy as np

from catscreen import app_core as core
from catscreen.common.io import ROOT, file_sha256, get_logger, git_sha, load_config, path, workdir

log = get_logger("acceptance")
PAGES = ["Home.py", "pages/1_Catalyst_Screener.py", "pages/2_Screening_Map.py", "pages/3_Inhibitor_QSAR.py"]


# --------------------------------------------------------------------------- golden predictions
def golden_inputs() -> dict:
    surfaces = load_config()["module_a"]["structures"]["demo"][:5]
    return {"module_a": [(c, "C" if i % 2 == 0 else "O") for i, c in enumerate(surfaces)],
            "module_b": core.b_examples()["smiles"].tolist()[:5]}


def model_hashes() -> dict:
    return {n: file_sha256(path("models", n)) for n in ("a_xgb.joblib", "b_model.joblib")
            if path("models", n).exists()}


def golden_predictions() -> dict:
    inp, s = golden_inputs(), core.status()
    out = {"model_sha256": model_hashes(), "module_a": [], "module_b": []}
    if s["module_a"]:
        a = core.load_a()
        for comp, ads in inp["module_a"]:
            r = core.predict_surface(comp, ads, a)
            out["module_a"].append({"composition": comp, "adsorbate": ads, "pred_min_eV": r["pred_min_eV"],
                                    "best_site": r["best_site"]})
    if s["module_b"]:
        for smi in inp["module_b"]:
            r = core.b_predict(smi)
            out["module_b"].append({"smiles": smi, "ie_percent": r["ie_percent"], "model": r["model"]})
    return out


def write_golden() -> dict:
    g = golden_predictions() | {"git_sha": git_sha(),
                                "created_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    path("models", "golden_predictions.json").write_text(json.dumps(g, indent=2))
    log.info("golden predictions: %d Module A, %d Module B", len(g["module_a"]), len(g["module_b"]))
    return g


def compare_golden(tol: float = 1e-6) -> list[str]:
    """Differences between the saved golden predictions and the current models ([] = identical)."""
    g = json.loads(path("models", "golden_predictions.json").read_text())
    now = golden_predictions()
    diffs = []
    for k, key in (("module_a", "pred_min_eV"), ("module_b", "ie_percent")):
        if len(g[k]) != len(now[k]):
            diffs.append(f"{k}: {len(g[k])} golden rows, {len(now[k])} now")
            continue
        diffs += [f"{k}: {x} -> {y[key]}" for x, y in zip(g[k], now[k], strict=True)
                  if not np.isclose(x[key], y[key], atol=tol)]
    return diffs


# --------------------------------------------------------------------------- live checks
def offline_and_speed() -> dict:
    """Run every page headless with IPv4/IPv6 connections blocked; time pages and predictions."""
    from streamlit.testing.v1 import AppTest
    attempts, orig = [], socket.socket.connect

    def guard(self, addr):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            attempts.append(str(addr))
            raise OSError("network disabled for the acceptance check")
        return orig(self, addr)

    def visit() -> tuple[dict, list]:
        times, errors = {}, []
        for p in PAGES:
            t0 = time.perf_counter()
            at = AppTest.from_file(str(ROOT / "app" / p), default_timeout=180).run()
            times[p] = round(time.perf_counter() - t0, 2)
            errors += [f"{p}: {e.value}" for e in at.exception]
        return times, errors

    socket.socket.connect = guard
    try:
        first, errors = visit()
        second, more = visit()  # as a user sees it once models are loaded
    finally:
        socket.socket.connect = orig
    fast = None
    if core.status()["module_a"]:
        a = core.load_a()
        ads = "O" if "O" in a["bundle"]["conformal_halfwidth_eV"] else "C"
        core.predict_surface("Ni3Cu", ads, a)
        t0 = time.perf_counter()
        for comp in ("Pt", "Cu3Pt", "NiCu"):
            core.predict_surface(comp, ads, a)
        fast = round((time.perf_counter() - t0) / 3, 3)
    return {"network_attempts": attempts, "page_errors": errors + more, "page_load_s_first": first,
            "page_load_s": second, "fast_prediction_s": fast}


# --------------------------------------------------------------------------- the table
def row(check, target, status, evidence, where="") -> dict:
    return {"check": check, "target": target, "status": status, "evidence": evidence, "shown_in_app": where}


def module_a_rows(a: dict | None, synthetic: bool) -> list[dict]:
    atomic_list = load_config()["module_a"]["atomic"]
    if not a:
        return [row("Module A, atomic adsorbates", "MAE ≤ 0.25 eV", "pending", "model not trained (needs Mamun data)"),
                row("Module A, CHₓ and OH", "MAE ≤ 0.35 eV or hidden", "pending", "model not trained")]
    tag = "preview" if synthetic else None
    g = {k: v for k, v in a["gate"].items() if isinstance(v, dict)}  # skip summary flags
    atomic = {k: v for k, v in g.items() if k in atomic_list}
    absent = sorted(set(atomic_list) - set(atomic))
    ev = ", ".join(f"{k} {v['mae']:.3f}{'' if v['mae_ok'] else ' (target missed, hidden)'}" for k, v in atomic.items()) + (f"; no model for {', '.join(absent)}"
                                                                         if absent else "")
    ok = all(v["mae_ok"] for v in atomic.values()) and not absent
    hydro = {k: v for k, v in g.items() if k not in atomic_list}
    shown_bad = [k for k, v in hydro.items() if not v["mae_ok"] and v.get("show_in_app")]
    ev_h = ", ".join(f"{k} {v['mae']:.3f}{'' if v['mae_ok'] else ' (hidden by default)'}" for k, v in hydro.items())
    return [row("Module A, atomic adsorbates", "MAE ≤ 0.25 eV (unseen compositions)",
                tag or ("met" if ok else "not met"), f"MAE (eV): {ev}", "Catalyst Screener › Validation"),
            row("Module A, CHₓ and OH", "MAE ≤ 0.35 eV, or hide adsorbates that miss",
                tag or ("met" if not shown_bad else "not met"), f"MAE (eV): {ev_h}", "Catalyst Screener › Validation")]


def acceptance(live: bool = True) -> dict:
    s = core.status()
    u = core.read_json("models", "uma_calibration.json")
    b = core.read_json("models", "b_model_card.json")
    rows = module_a_rows(core.read_json("models", "a_model_card.json"), s["synthetic"])
    uma_target = "Spearman ρ ≥ 0.8 on 10 test surfaces, same sign"
    if not u:
        rows.append(row("UMA vs dataset after calibration", uma_target, "pending",
                        "UMA weights gated; no calibration run yet"))
    else:
        v = u["validation"]
        ev = ", ".join(f"{k} ρ={r.get('spearman', float('nan')):.2f}, sign {r.get('sign_agreement', float('nan')):.0%}"
                       for k, r in v["per_adsorbate"].items())
        rows.append(row("UMA vs dataset after calibration", uma_target,
                        "met" if v["gate"]["all_pass"] else "not met", ev, "Home › UMA physics check"))
    if not b:
        rows.append(row("Module B external test", "R² ≥ 0.6, RMSE reported", "pending", "model not trained"))
    else:
        t, sel = b["models"]["full"]["external_test"], b["models"]["full"]["selected"]
        rows.append(row("Module B external test", "R² ≥ 0.6, RMSE reported",
                        "met" if b["gate"]["r2_pass"] else "not met",
                        f"R² {t['r2']:.3f}, RMSE {t['rmse']:.1f} IE %, MAE {t['mae']:.1f}; CV R² "
                        f"{sel['r2_mean']:.2f} ± {sel['r2_sd']:.2f}; Y-randomisation "
                        f"{'passed' if b['gate']['y_randomisation_pass'] else 'failed'}",
                        "Inhibitor QSAR › Validation"))
    if live:
        chk = offline_and_speed()
        worst, fp = max(chk["page_load_s"].values()), chk["fast_prediction_s"]
        rows.append(row("App speed", "fast prediction < 1 s; page load < 3 s",
                        "met" if worst < 3 and (fp is None or fp < 1) else "not met",
                        f"this machine: prediction {fp if fp is not None else 'n/a'} s; page load ≤ {worst:.1f} s "
                        f"(first visit ≤ {max(chk['page_load_s_first'].values()):.1f} s). "
                        "Re-measure on the demo laptop."))
        rows.append(row("Offline", "all pages work with Wi-Fi off",
                        "met" if not chk["network_attempts"] and not chk["page_errors"] else "not met",
                        f"every page run with all network connections blocked: {len(chk['network_attempts'])} "
                        f"attempts, {len(chk['page_errors'])} page errors. Wi-Fi-off dry run still to do."))
    smoke = workdir() / "reports" / "docker_smoke.json"
    if smoke.exists():
        d = json.loads(smoke.read_text())
        rows.append(row("Fresh install", "`docker run` works on a clean machine",
                        "pending" if d.get("ok") else "not met",
                        f"this machine: healthy after {d.get('healthy_after_s')} s with --network none, "
                        f"pages {d.get('pages')}; second laptop still to do"))
    else:
        rows.append(row("Fresh install", "`docker run` works on a clean machine", "pending",
                        "image not built yet (make docker-build docker-smoke), then a second laptop"))
    rep = {"rows": rows, "synthetic_workdir": s["synthetic"], "git_sha": git_sha(),
           "created_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    path("models", "acceptance.json").write_text(json.dumps(rep, indent=2, default=float))
    for r in rows:
        log.info("%-34s %-8s %s", r["check"], r["status"], r["evidence"])
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", action="store_true", help="also rewrite models/golden_predictions.json")
    ap.add_argument("--no-live", action="store_true", help="skip the page/offline/speed checks")
    a = ap.parse_args()
    if a.golden:
        write_golden()
    acceptance(live=not a.no_live)


if __name__ == "__main__":
    main()
