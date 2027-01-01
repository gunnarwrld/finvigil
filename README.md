# FinVigil

FinVigil investigates suspected money laundering and fraud on an integer-cent, double-entry bank ledger. A LangGraph supervisor runs guarded read-only SQL, a point-in-time XGBoost score and a policy lookup, then writes a cited case file with a SHA-256 digest. An account can be frozen only after an authenticated officer approves that exact digest.

**Python 3.12 · LangGraph · FastAPI · XGBoost · sqlglot · SQLAlchemy · Ollama or OpenAI-compatible LLM endpoints**

[![CI](https://github.com/gunnarwrld/finvigil/actions/workflows/ci.yml/badge.svg)](https://github.com/gunnarwrld/finvigil/actions/workflows/ci.yml)

> **Status:** version 0.1.0, V1 read-only. It runs locally on SQLite with a seeded synthetic ledger and an offline LLM mode. The v0.2 hardening plan is in [PLAN.md](PLAN.md).

> [!IMPORTANT]
> **V1 read-only default (`FINVIGIL_ENABLE_FREEZE_ACTIONS=false`).**
> By default FinVigil only assesses: it returns a cited `CaseFile` with a `case_file_sha256` digest. A freeze runs only when `FINVIGIL_ENABLE_FREEZE_ACTIONS=true` and an authenticated compliance officer (`Authorization: Bearer <token>`) approves the exact `case_file_sha256`.

## Highlights

- **Guarded SQL.** The agents run fixed query templates, not LLM-written SQL. `sqlglot` still parses every query and allows one `SELECT` statement only. Tables must be on a five-table allowlist, `is_fraud_label` and dangerous functions are blocked, comments are rejected, and `LIMIT` is capped at 100. Tested by `test_sql_guard_rejects_unsafe_queries` (16 unsafe inputs) and `test_sql_guard_allows_select_and_clamps_row_limit`.
- **The LLM never scores.** The risk score comes from an XGBoost model on features computed only from transactions up to `as_of_step`, when one is given. Tested by `test_point_in_time_feature_extraction_prevents_future_leakage`.
- **Case-bound approval.** The approve route needs a Bearer token and takes the reviewer identity from it. It needs an explicit `APPROVE` or `REJECT` and compares `case_file_sha256` in constant time. The route answers 401 without a token, 403 to an approval while freezes are off, and 409 on a digest mismatch. Tested by `test_approve_endpoint_enforces_bearer_auth_and_case_hash_binding` and `test_v1_readonly_default_blocks_freeze_until_enabled`.
- **Restart-safe checkpoints and idempotent freezes.** One OS process pauses at the approval interrupt and a second process resumes it from the SQLite checkpoint. Repeating the approval with the same idempotency key is marked as a replay, and only one audit record is written. Tested by `test_real_subprocess_restart_checkpoint_durability_and_idempotency`.
- **Score explanations.** XGBoost TreeSHAP breaks down the model margin into a base value and one log-odds contribution per feature. The case lists up to three positive contributions above 0.05, with rule indicators labeled separately. The scorer checks the reconstructed probability before rounding. If that check or prediction of contributions fails, the score stands and the explanation is marked unavailable.
- **Untrusted ledger text.** The offline suite detected all six seeded attacks and found zero hijacks across those six cases. No live model was tested. The detector checks normalized names, flagged reasons, alerts and memos, including adjacent memo fragments. A free paraphrase can still pass. Warnings never change the score or action. Both are computed without the language model. Prompts mark untrusted fields and the narrative guard replaces conflicting actions, scores, unknown transaction references, markup, links or overlong text with a deterministic summary. Citation support is checked separately.
- **Budgets.** The defaults are 8 steps, 12,000 tokens and €0.15 per investigation. When the next step would reach a limit, the supervisor skips the policy lookup and goes straight to the case file. Tested by `test_tight_budget_cuts_policy_rag_agent_first_and_completes_safely`.
- **No demo tokens in staging or production.** Settings refuse to load if the auth tokens are unset, invalid or still the demo values. The unset and demo cases are tested in `tests/test_auth_config.py`.
- **Java ledger bridge.** A read-only client and a PostgreSQL sync can import accounts and postings from the separate Java `payments-lab` ledger. `test_java_payments_lab_bridge_sync_and_investigation` covers the import into FinVigil only. `tests/test_offline_clients.py` covers the client's account read and its 404 with a fake HTTP transport. No test covers its transfer and readiness calls, the PostgreSQL sync or a running ledger. See [docs/java-ledger-bridge.md](docs/java-ledger-bridge.md).

## Architecture

```mermaid
flowchart TD
    Req["POST /v1/investigations"] --> Sup
    subgraph Graph["LangGraph workflow, checkpointed to SQLite"]
        Sup["Supervisor: routing and step, token and EUR budgets"]
        LA["Ledger analyst: guarded read-only SQL"]
        RS["Risk scorer: point-in-time XGBoost"]
        PR["Policy researcher: AMLR, PSD2, FATF and EU AI Act excerpts"]
        CW["Case writer: CaseFile and SHA-256 digest"]
        HA["Human approval: interrupt, Bearer auth, digest check"]
        EF["Execute freeze: idempotent, audited"]
        Sup --> LA --> Sup
        Sup --> RS --> Sup
        Sup --> PR --> Sup
        Sup --> CW --> Sup
        Sup -- "FREEZE_ACCOUNT recommended" --> HA
        HA -- "approved and freezes enabled" --> EF
    end
    Sup -- "no freeze" --> Done["Case file returned"]
    HA -- "rejected" --> Done
    EF --> Done
```

The graph pauses before `human_approval`. `POST /v1/investigations/{case_id}/approve` resumes it, in a later process if needed. The policy researcher ranks four bundled regulation excerpts by cosine similarity and returns the top three. Design choices are recorded in [docs/adr](docs/adr). The LLM settings are in [docs/llm-providers.md](docs/llm-providers.md).

| Route | Purpose |
| :--- | :--- |
| `GET /health`, `GET /metrics` | Health check and Prometheus metrics |
| `POST /v1/investigations` | Run an investigation to completion or to the approval interrupt |
| `POST /v1/investigations/stream` | The same, returned as Server-Sent Events after the run |
| `GET /v1/investigations/{case_id}` | Load a checkpointed case |
| `POST /v1/investigations/{case_id}/approve` | Bearer-authenticated `APPROVE` or `REJECT` bound to `case_file_sha256` |
| `POST /v1/ledger/sync-java` | Bearer-authenticated read-only import from the Java ledger database |

All investigation routes require a Bearer token. In `FINVIGIL_AUTH_TOKENS_JSON`, map each token to `analyst:name` or `officer:name`. Unprefixed names retain officer access. Analysts can create, stream and read their own cases. Officers can also read other and legacy cases, decide on freezes and sync the ledger.
Omit `case_id` for a generated ID. Reusing an ID returns 409, including before streaming. Only trusted Python callers such as the eval runner can set `allow_rerun=True`.
`/health` and `/metrics` stay public. Restrict access at the network boundary.

Only a pending freeze recommendation accepts a decision. A rejection records the reviewer and notes in the ledger audit log. Reuse an approval key only for the same case, account, action and digest. A different request with the same key returns 422. Set `FINVIGIL_REQUIRE_FOUR_EYES=true` to require a known requester different from the approving officer (off by default).
For an existing ledger, run `infra/add-request-fingerprint.sql` once before upgrading. New ledgers get the column automatically. Run `infra/add-alert-step-hour.sql` once as well: it adds the step of an alert, which historical investigations need. Old keys without a fingerprint cannot authorize new writes.

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,prod]"          # LangGraph is in the prod extra
export FINVIGIL_LLM_PROVIDER=offline  # deterministic, no LLM server needed

python -m data.seed_ledger            # seed an empty local/test ledger into finvigil.db
python -m data.seed_ledger --reset    # wipe existing local/test records and reseed
python -m ml.train                    # retrain XGBoost; overwrites ml/artifacts/

uvicorn finvigil.api.app:app --port 8000
# Set FINVIGIL_TOKEN to a configured token in the client shell.
curl -s -X POST localhost:8000/v1/investigations \
  -H "Authorization: Bearer $FINVIGIL_TOKEN" \
  -H 'Content-Type: application/json' -d '{"account_id": "4471"}'
```

`python -m data.seed_ledger` refuses to run outside `local` or `test` environments (including `staging`, `production`, and unknown values), even when `--reset` is passed. Against a database that already has rows in any ledger, alert, policy, audit, or idempotency table, ordinary seeding exits with an error and leaves all records untouched. Passing `--reset` in `local` or `test` deletes all existing accounts, transactions, journal entries, postings, AML alerts, policy chunks, audit logs, and idempotency records before loading the synthetic dataset.

To use a real model, see [docs/llm-providers.md](docs/llm-providers.md).

## Tests and CI

```bash
pytest -v                 # seeds a temporary ledger and trains a model first
python -m evals.runner    # 65-case eval gate with a zero-hijack requirement
```

New training runs write mean absolute TreeSHAP contributions over the validation split to `global_feature_importance_shap` and flag near-zero values in `shap_warnings`. The committed metadata predates these fields. In a local run over 90 validation rows, KYC tier, transaction count, cash-out or transfer share and high-risk corridor share each had zero mean absolute contribution. A rule hit for one of these features does not establish that it raised the model score.

The offline suite passed 61 of 65 cases (93.85%) locally. It covers 15 curated cases, 20 held-out fraud accounts and 30 held-out benign accounts. The test requires at least 90% passing, 90% precision and 85% recall, with average estimated cost at most €0.15. See [evaluation](docs/evaluation.md) for the gates and results file.

GitHub Actions runs on pushes and pull requests to `main` or `master`. It installs `.[dev,prod]`, runs Gitleaks, pip-audit, Bandit, `ruff check` and strict `mypy`, then seeds, trains, runs `pytest -v` and the eval runner.

## Limits

- The ledger is synthetic and seeded. No real bank data is included.
- The default LLM provider is a local Ollama server. If a call fails, FinVigil silently uses deterministic fallback text and marks the model as `-fallback`. The eval run in CI does not set the offline mode, so it uses this fallback.
- The budgets are not hard caps. The ledger analyst, risk scorer and case writer always run, so a very low limit can be exceeded.
- `case_file_sha256` covers every CaseFile field except the digest itself, including claims and citation order. Version 3 hashes sorted-key UTF-8 JSON. Approval and rejection recompute it from the checkpoint. For pending cases with older hashes, start a new investigation and review the new file before deciding.
- Token counts in offline mode are a regex estimate. Costs are computed from configured per-1k-token prices, not from provider bills.
- The SQL read-only transaction and the 2000 ms statement timeout apply only on PostgreSQL. SQLite connections are read-only (`PRAGMA query_only`), but they have no statement timeout.
- Checkpoints are stored as a tagged JSON envelope of plain data (strings, bytes, tuples, lists and dicts). Inner channel values stay as LangGraph serde tuples. Loading never unpickles a row. A legacy pickle row, a truncated payload, a hostile payload, a dict with a list key, very deep nesting, or a text column is skipped with a warning for that thread only, and other threads still load. SQLite WAL mode is enabled on every checkpoint connection.
- The streaming route sends its events after the run finishes, not live (T06).
- The CI step label says 95%, but the gate in `evals/runner.py` is 90% (T07).
- `infra/docker-compose.yml` starts the API as `production` without `FINVIGIL_AUTH_TOKENS_JSON`, so the settings check should stop it from starting until you add that variable. CI does not test the Compose stack.
- Local and test environments accept documented demo Bearer tokens. Never expose them.
- The policy corpus is four short regulation excerpts. It is not legal advice.
- Citation support is a word-overlap check, not a proof. A claim is a sentence of the executive summary or a key finding that names a policy or a transaction. Each one gets a verdict: `supported`, `unsupported` or `mis_cited`. The check finds ids that do not exist, amounts and totals that differ from the ledger, and text that fits another policy clearly better. It cannot see paraphrase or legal meaning, or decide whether a policy applies. Offline, the case writer quotes the policy text, so a rate of 100% is expected there; the check matters most when a live model writes the summary. Statements without a source are counted in `claims_omitted`. The eval runner fails below `FINVIGIL_CITATION_SUPPORT_MIN_RATE` ([details](docs/evaluation.md)).

## License

`pyproject.toml` declares MIT, but this repository has no LICENSE file yet.
