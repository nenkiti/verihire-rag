"""API schema, Neon asyncpg URL normalization, and OpenAPI contract tests."""

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import app


def test_neon_asyncpg_url_normalization() -> None:
    s = Settings(
        DATABASE_URL="postgresql://user:pass@ep-cool-pooler.ap-southeast-1.aws.neon.tech/neondb?channel_binding=require&sslmode=require",
        GEMINI_API_KEY="AQ.test-key",
    )
    clean_url, connect_args = s.async_database_config
    assert clean_url.startswith("postgresql+asyncpg://")
    assert "channel_binding" not in clean_url
    assert "sslmode" not in clean_url
    assert connect_args.get("ssl") == "require"
    assert connect_args.get("statement_cache_size") == 0


def test_openapi_schema_and_golden_dataset_endpoint() -> None:
    schema = app.openapi()
    assert schema["info"]["title"] == "VeriHire RAG API"
    paths = schema["paths"]
    for expected in [
        "/api/health",
        "/api/documents",
        "/api/documents/upload",
        "/api/documents/text",
        "/api/documents/search",
        "/api/analysis/run",
        "/api/evals/run",
        "/api/evals/runs",
        "/api/evals/dataset",
    ]:
        assert expected in paths

    # Test static root & dataset endpoints without invoking DB lifespan
    client = TestClient(app)
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["service"] == "VeriHire RAG API"

    ds_res = client.get("/api/evals/dataset")
    assert ds_res.status_code == 200
    data = ds_res.json()
    assert len(data) == 15
    assert sum(1 for item in data if item["is_adversarial"]) >= 4
