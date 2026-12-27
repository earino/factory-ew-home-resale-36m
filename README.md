---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-7cd8d13170016748**

[Dataset website](https://earino.github.io/factory-ew-home-resale-36m/versions/v-7cd8d13170016748/) · [GitHub release](https://github.com/earino/factory-ew-home-resale-36m/releases/tag/v-7cd8d13170016748) · [Hugging Face](https://huggingface.co/datasets/earino/factory-ew-home-resale-36m/tree/v-7cd8d13170016748) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 974fd4b2abd268194473fd2722b44027669223ac48f40befc5cb85642ec5b9e8
<!-- /dataset-factory:links -->

# Will a home that has just sold in England and Wales be sold again within 36 months? Forward turnover prediction from HM Land Registry Price Paid Data

Will a residential property that has just been sold in England or Wales be sold again within 36 months?

Derived from HM Land Registry (UK Government). This is not its official product.

Prediction time: The Date of Transfer (completion) of the index sale, shipped as the carried date_of_transfer time column. Only fields on that single transaction record plus national property-type medians computed from PPD sales dated before the first day of the index month are used.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.61121754137175,
    "brier": 0.05261682967167466
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.05330215435498335
  },
  "calendar_identity": {
    "auc": 0.5014717135921922,
    "brier": 0.05330395264008122
  }
}
```

## Limitations

- Only the 16 documented transaction fields are usable once the address fields are withheld; there is no floor area, room count, condition, energy rating or neighbourhood variable, so attainable signal is limited and the task is deliberately hard.
- Property identity is a normalised Postcode + PAON + SAON string, not a stable identifier; conversions of houses into flats, renumbering and mis-keyed addresses create both false matches and missed matches.
- PPD excludes sales not for value, right-to-buy discounts, transfers between parties (for example on divorce), compulsory purchase and leases of seven years or less, so the population is not all housing transactions.
- 2020-2021 index sales are excluded by design, so eval and holdout straddle the pandemic; their 36-month label windows still overlap the 2021-2022 boom and the 2022-2023 slowdown.
- A zero can mean the property did not sell or that a later sale had not been lodged by the October-2026 vintage; registration lag under-counts resales in the most recent label windows.
- Current-vintage retrospective construction: the yearly files are monthly-updated snapshots, so historical rows reflect later corrections and late registrations and do not demonstrate what an operational system saw at the time.
- The Royal Mail / Ordnance Survey address fields are used only for internal matching and are never redistributed; anyone rebuilding the dataset must obtain their own copy of PPD and rely on the separate permission for personal/non-commercial use or for providing residential property price information services.
- England and Wales only; Scotland and Northern Ireland keep separate registers, so results do not transfer.
- Current-vintage retrospective construction: the yearly PPD files are monthly-updated snapshots, so historical rows include later corrections and late registrations and do not prove what an operational system saw at prediction time.
- The 36-month label requires repeated sales; registration lag can cause a true later sale to be absent from the vintage. The builder checks that the release extends through every included row horizon before treating absence as a 0.
- label_source_columns now names only the withheld address fields used to resolve later sales of the same property. The label also depends on the future records' Date of Transfer, which is never shipped; the shipped date_of_transfer column is the index sale's own completion date, that is, the prediction instant and the conservative day-cluster event key, so it is carried as a non-feature column and is not a label source.
- A zero can mean the property did not sell or that a later sale had not been lodged by the release vintage; registration lag under-counts resales in the most recent label windows.
- The Royal Mail and Ordnance Survey address fields are used only for internal matching and are never redistributed; anyone rebuilding the dataset must obtain their own copy of PPD and rely on the separate permission for personal or non-commercial use.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
