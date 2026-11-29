"""B2b — Build the 10% hand-check sheet for the curated inhibitor set (Phase 1 exit gate).

Sample: all rows touched by a non-trivial curation step (salt stripped, duplicates merged),
capped, plus random rows up to 10% of the set. Output: a CSV to fill in and an HTML page that
draws each source structure next to its standardised form, so the chemist can confirm that
standardisation did not change the molecule (charge, tautomer, stereo, fragment choice).

    python -m catscreen.b_handcheck
"""

from __future__ import annotations

import html

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from catscreen.common.io import get_logger, load_config, path

log = get_logger("b_handcheck")


def svg(smiles: str, size: int = 260) -> str:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return "<em>unparseable</em>"
    d = rdMolDraw2D.MolDraw2DSVG(size, size)
    d.DrawMolecule(mol)
    d.FinishDrawing()
    return d.GetDrawingText().replace("<?xml version='1.0' encoding='iso-8859-1'?>", "")


def sample(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    n_target = max(1, round(0.1 * len(df)))
    changed = df[(df["counterion"] != "") | (df["n_merged"].astype(float) > 1)]
    risky = changed.sample(min(len(changed), n_target // 3), random_state=seed)
    rest = df.drop(risky.index).sample(n_target - len(risky), random_state=seed)
    return pd.concat([risky.assign(why="salt/merged"), rest.assign(why="random")])


def page(rows: pd.DataFrame) -> str:
    cells = []
    for i, r in enumerate(rows.itertuples(), 1):
        removed = f" · removed {html.escape(r.counterion)}" if r.counterion else ""
        cells.append(f"""
<section>
  <h2>{i}. {html.escape(str(r.name))} <small>IE {float(r.ie_percent):.1f}% · {r.why}</small></h2>
  <div class="pair">
    <figure>{svg(r.smiles)}<figcaption>source</figcaption></figure>
    <figure>{svg(r.std_smiles)}<figcaption>standardised{removed}</figcaption></figure>
  </div>
  <code>{html.escape(r.std_smiles)}</code>
</section>""")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inhibitor hand-check</title>
<style>
 :root {{ --bg:#fff; --fg:#1b1b1b; --muted:#666; --line:#ddd; }}
 @media (prefers-color-scheme: dark) {{ :root {{ --bg:#141414; --fg:#eee; --muted:#aaa; --line:#333; }} }}
 body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,sans-serif; margin:0 auto;
        max-width:900px; padding:16px; }}
 section {{ border-top:1px solid var(--line); padding:12px 0; }}
 h2 {{ font-size:16px; margin:0 0 8px; }} small {{ color:var(--muted); font-weight:normal; }}
 .pair {{ display:flex; flex-wrap:wrap; gap:16px; }} figure {{ margin:0; }}
 figure svg {{ background:#fff; border-radius:6px; max-width:100%; height:auto; }}
 figcaption {{ color:var(--muted); font-size:13px; }}
 code {{ font-size:12px; word-break:break-all; color:var(--muted); }}
</style></head><body>
<h1>Inhibitor hand-check ({len(rows)} molecules)</h1>
<p>Compare each pair against the source (Fe-HCl-317 xlsx "structure" column or the original paper).
Record the result in <code>data/processed/inhibitors_handcheck.csv</code> (check_ok = yes/no).</p>
{''.join(cells)}
</body></html>"""


def main() -> None:
    seed = load_config()["seed"]
    df = pd.read_csv(path("processed", "inhibitors_curated.csv"), keep_default_na=False)
    rows = sample(df, seed)
    cols = ["name", "why", "smiles", "std_smiles", "counterion", "ie_percent", "source"]
    rows[cols].assign(check_ok="", note="").to_csv(path("processed", "inhibitors_handcheck.csv"), index=False)
    out = path("processed", "inhibitors_handcheck.html")
    out.write_text(page(rows))
    log.info("hand-check sheet: %d rows (%d salt/merged) -> %s", len(rows), int((rows["why"] != "random").sum()), out)


if __name__ == "__main__":
    main()
