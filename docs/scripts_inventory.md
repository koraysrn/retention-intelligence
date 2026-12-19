# Scripts Inventory and Ownership

Every helper script has an explicit status and owner. Status labels follow the
documentation standard: `implemented`, `prototype`, `planned`, `out-of-scope`.

| Script | Status | Owner | Entrypoint / usage | Notes |
|---|---|---|---|---|
| `scripts/bootstrap.sh` | implemented | Platform | `make setup` | Creates the local environment and copies templates |
| `scripts/download_data.py` | implemented | Data platform | `make data` | HTTPS download with SHA-256 and size cap, or fixture copy |
| `scripts/ingest.py` | implemented | Data platform | `make ingest` | Loads CSV/orders into DuckDB |
| `scripts/build_features.py` | implemented | ML platform | `make features` | As-of feature mart and training set |
| `scripts/train_ensemble.py` | implemented | ML platform | `make train` | Calibrated ensemble, SHAP, serving config |
| `scripts/train_customer_models.py` | implemented | ML platform | `make customer-models` | Segmentation, CLV and cart-abandon outputs |
| `scripts/run_ab_experiment.py` | implemented | Experimentation | `make ab-experiment` | Assignment, CUPED and sequential report |
| `scripts/run_pipeline.py` | implemented | Platform | `python -m scripts.run_pipeline` | Local pipeline orchestration helper |
| `scripts/check_drift.py` | implemented | ML platform | `make drift-check` | Drift CLI, retrain trigger and rollback flag |
| `scripts/faz0_data_quality.py` | prototype | Data platform | `python -m scripts.faz0_data_quality` | Early data quality report; not in CI |
| `scripts/generate_fixture.py` | prototype | Data platform | `python -m scripts.generate_fixture` | Synthetic fixture generator; not in CI |
| `scripts/tune_model.py` | prototype | ML platform | `python -m scripts.tune_model` | Manual hyperparameter sweep; not in CI or pipeline |
| `scripts/audit_versions.py` | prototype | Platform | `python -m scripts.audit_versions` | Manual dependency version audit helper |
| `scripts/release.py` | implemented | Release engineering | `python -m scripts.release --bump minor` | Semantic version bump across manifests |
| `scripts/release_notes.py` | implemented | Release engineering | `python -m scripts.release_notes` | Commit/PR release note generator |
| `scripts/apply_branch_protection.py` | implemented | Release engineering | `python -m scripts.apply_branch_protection --apply` | Applies branch protection JSON policy |
| `scripts/dependabot_policy.py` | implemented | Release engineering | workflow helper | Classifies Dependabot patch/minor/major updates |
| `scripts/evaluate_rag.py` | implemented | Agent platform | `make eval-rag` | Retrieval evaluation set runner |
| `scripts/evaluate_prompts.py` | implemented | Agent platform | `make eval-prompts` | Prompt/model evaluation set runner |
| `scripts/backup_artifacts.py` | implemented | SRE | `make backup` | Backup and restore procedures with checksums |
| `scripts/dsar.py` | implemented | Privacy / DPO | `make dsar-access CUSTOMER_ID=<id>` | KVKK/GDPR access export and erasure dry-run/apply |
| `scripts/check_docs_consistency.py` | implemented | Documentation | `python -m scripts.check_docs_consistency` | Status labels, diagram split and README/ADR checks |

`train_customer_models.py` is part of the product pipeline (`make pipeline`, CI
fixture preparation and tests). `tune_model.py` is intentionally excluded from
CI; its usage and ownership are recorded here so it is not mistaken for a
production entrypoint.
