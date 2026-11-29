"""A1 — Fetch the Mamun et al. 2019 adsorption dataset from Catalysis-Hub to Parquet.

Resumable: each page is appended to a JSONL checkpoint together with its cursor, so a
timeout or a killed process continues from the last good page instead of restarting.

    python -m catscreen.a_fetch            # full fetch (needs CATHUB_API_KEY in .env)
    python -m catscreen.a_fetch --probe    # 2 rows, prints the raw schema
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import pandas as pd
import requests

from catscreen.common.io import get_logger, load_config, load_dotenv, path, save_table

log = get_logger("a_fetch")

NODE_FIELDS = """
  id Equation reactionEnergy activationEnergy surfaceComposition chemicalComposition
  facet sites reactants products dftCode dftFunctional coverages
  reactionSystems { name energyCorrection aseId }
"""

QUERY = """query($pub: String!, $first: Int!, $after: String) {
  reactions(pubId: $pub, first: $first, after: $after, order: "id") {
    totalCount
    pageInfo { hasNextPage endCursor }
    edges { node { NODE_FIELDS } }
  }
}""".replace("NODE_FIELDS", NODE_FIELDS)


class CatHubClient:
    def __init__(self, cfg: dict):
        load_dotenv()
        key = os.environ.get("CATHUB_API_KEY")
        if not key:
            sys.exit(
                "CATHUB_API_KEY is not set. Get a free key (ORCID sign-in) at "
                "https://api-catalysis-hub.slac.stanford.edu/auth/login and put "
                "CATHUB_API_KEY=<key> in CatScreen/.env"
            )
        self.url = cfg["url"]
        self.timeout = cfg["timeout_s"]
        self.retries = cfg["max_retries"]
        # Be polite: the structure download makes one request per geometry, and an unthrottled
        # burst got our key deactivated on 29 Nov 2026 (429s, then 403 "key deactivated").
        self.min_interval = cfg.get("min_interval_s", 1.0)
        self._last = 0.0
        self.session = requests.Session()
        self.session.headers.update({"X-API-Key": key, "Content-Type": "application/json"})

    def query(self, query: str, variables: dict) -> dict:
        for attempt in range(1, self.retries + 1):
            time.sleep(max(0.0, self._last + self.min_interval - time.monotonic()))
            self._last = time.monotonic()
            try:
                r = self.session.post(
                    self.url, json={"query": query, "variables": variables}, timeout=self.timeout
                )
                if r.status_code in (401, 403):  # bad or deactivated key: retrying only makes it worse
                    sys.exit(f"Catalysis-Hub refused the key (HTTP {r.status_code}): {r.text[:300]}")
                if r.status_code == 429:
                    wait = float(r.headers.get("Retry-After") or min(300, 30 * attempt))
                    log.warning("rate limited (429); waiting %.0fs", wait)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                body = r.json()
                if body.get("errors"):
                    raise RuntimeError(body["errors"])
                return body["data"]
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                wait = min(60, 2**attempt)
                log.warning("attempt %d/%d failed: %s; retry in %ds", attempt, self.retries, exc, wait)
                time.sleep(wait)
        raise RuntimeError(f"query failed after {self.retries} attempts")


def fetch(probe: bool = False) -> None:
    cfg = load_config()["catalysis_hub"]
    client = CatHubClient(cfg)

    if probe:
        data = client.query(QUERY, {"pub": cfg["pub_id"], "first": 2, "after": None})
        r = data["reactions"]
        print(f"totalCount = {r['totalCount']}")
        print(json.dumps([e["node"] for e in r["edges"]], indent=2))
        return

    ckpt = path("raw", "mamun_raw.pages.jsonl")
    cursor, n_done, total, has_next = None, 0, None, True
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            page = json.loads(line)
            if page.get("order") != "id":
                # Without an explicit order the server returns deep pages in a different order on
                # every request (checked 29 Nov 2026): pages overlap and rows go missing.
                sys.exit(f"{ckpt} was written without order=id; delete it and fetch again")
            cursor, total = page["endCursor"], page["totalCount"]
            has_next = page.get("hasNextPage", True)
            n_done += len(page["nodes"])
        log.info("resuming after %d rows (cursor %s)", n_done, cursor)

    with open(ckpt, "a") as fh:
        while has_next:
            data = client.query(
                QUERY, {"pub": cfg["pub_id"], "first": cfg["page_size"], "after": cursor}
            )["reactions"]
            nodes = [e["node"] for e in data["edges"]]
            total = data["totalCount"]
            cursor = data["pageInfo"]["endCursor"]
            has_next = data["pageInfo"]["hasNextPage"]
            fh.write(json.dumps({"order": "id", "endCursor": cursor, "hasNextPage": has_next,
                                 "totalCount": total, "nodes": nodes}) + "\n")
            fh.flush()
            n_done += len(nodes)
            log.info("fetched %d / %d", n_done, total)

    rows = [n for line in ckpt.read_text().splitlines() for n in json.loads(line)["nodes"]]
    df = pd.DataFrame(rows)
    n_dup = int(df["id"].duplicated().sum())
    df = df.drop_duplicates(subset="id")
    # reactionSystems is a list of dicts; store as JSON text so the Parquet stays flat.
    df["reactionSystems"] = df["reactionSystems"].map(json.dumps)
    if total is not None and (len(df) != total or n_dup):
        sys.exit(f"fetched {len(df)} unique rows ({n_dup} duplicates) but the server reports {total}: "
                 f"paging is not stable. Delete {ckpt} and fetch again.")

    out = path("raw", "mamun_raw.parquet")
    save_table(df, out, source=cfg["url"], pub_id=cfg["pub_id"], server_total=total)
    log.info("wrote %s (%d rows)", out, len(df))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="A1: fetch Mamun dataset from Catalysis-Hub")
    ap.add_argument("--probe", action="store_true", help="fetch 2 rows and print them")
    fetch(ap.parse_args().probe)
