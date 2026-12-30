# Java ledger bridge

FinVigil can import accounts and postings from the separate Java `payments-lab` ledger. The code is in `src/finvigil/ledger_client.py`. Both paths only read from the Java side. The imported rows are written to FinVigil's own database.

`FINVIGIL_LEDGER_SOURCE` decides what happens when an investigated account is not in FinVigil's database:

| Value | Behaviour |
| :--- | :--- |
| `local_db` (default) | The investigation fails with "does not exist in the ledger" |
| `java_ledger_api` | Fetches that account through the HTTP client and imports it |
| `java_postgres` | Runs the full database sync, then looks again |

## HTTP client

`JavaLedgerReadOnlyClient` reads from the Java service's API:

- `GET /v1/accounts/{accountId}`
- `GET /v1/accounts/{accountId}/entries`
- `GET /v1/transfers/{transferId}`
- `GET /health/ready`

Its base URL is `FINVIGIL_JAVA_LEDGER_BASE_URL` (default `http://localhost:8080`), and its optional key is `FINVIGIL_JAVA_LEDGER_API_KEY`.

## Database sync

`sync_from_java_ledger_postgres` reads straight from the Java ledger's PostgreSQL database at `FINVIGIL_JAVA_LEDGER_DATABASE_URL`. The default is a local-only URL on `127.0.0.1:55432`, database `payments`. The authenticated route `POST /v1/ledger/sync-java` runs this sync and returns row counts. The database host is included in the response, but the credentials are not.

## What is tested

`test_java_payments_lab_bridge_sync_and_investigation` builds an account view in the Java format and imports it with `sync_account_view_into_finvigil`. It then checks that an investigation cites the imported transfer and recommends a freeze. `tests/test_offline_clients.py` calls `fetch_account_view` with a fake HTTP transport: a statement in two pages, the Bearer header and a 404. No test calls `fetch_transfer`, `check_readiness`, the PostgreSQL sync or the sync route, and none runs against a real `payments-lab` service, which this repository does not include.
