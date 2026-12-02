# Module B source data (download yourself)

These third-party files are **not redistributed** with CatScreen. Download them into this folder
(`data/raw/b/`) under the exact names below, then run `make data-b`.

| Save as | Source | Licence |
|---|---|---|
| `Fe-HCl-317_dataset.xlsx` | Fe-HCl-317 dataset, Pham, Le & Son, *RSC Adv.* 2024, [doi:10.1039/d4ra02159b](https://doi.org/10.1039/d4ra02159b); spreadsheet from [github.com/pth-lab/Fe-HCl-317-dataset](https://github.com/pth-lab/Fe-HCl-317-dataset) | Paper CC BY-NC; the repository has no licence. **Non-commercial use only.** |
| `ijms-2022-drugs_supplementary.xlsx` | Supplementary table of *Int. J. Mol. Sci.* 2022, 23, 5086, [doi:10.3390/ijms23095086](https://doi.org/10.3390/ijms23095086) | CC BY 4.0 |

The published results were produced from files with these SHA-256 hashes (also recorded in
`inhibitors_collected.csv.meta.json`):

```
c54c85818c8383b9552ce053c12083a24cb1bda9bd480070dd744920f0053661  Fe-HCl-317_dataset.xlsx
603b06b108bcf07f6fc914c9c68002a5653b04d2f37c064513f5770f7e569bf6  ijms-2022-drugs_supplementary.xlsx
```

Check them with `sha256sum -c` after downloading. If the upstream files have changed, the pipeline still runs,
but the numbers may differ from the README and the locked test split (`data/splits/b_scaffold_split.json`)
may no longer match.
