"""Unit tests for shared secret, OTP, credential, and card redaction."""

from __future__ import annotations

import json
from pathlib import Path

from beyond.knowledge import KnowledgeBase
from beyond.memory import MemoryStore
from beyond.safety.audit import AuditLogger, REDACTED_VALUE, sanitize_args, scrub_secrets
from beyond.safety.redact import is_luhn_valid, redact_text, redact_value


def _dummy_embed(text: str) -> list[float]:
    return [1.0, 0.0, 0.0]


def test_redact_api_keys_and_tokens() -> None:
    samples = [
        "openai sk-proj-abcdefghijklmnopqrstuvwxyz1234",
        "legacy sk-abcdefghijklmnopqrstuvwxyz",
        "github ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234",
        "ghpat github_pat_1234567890abcdefghij_klmnop",
        "google AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGt",
        "aws AKIAIOSFODNN7EXAMPLE",
        "slack xoxb-1234567890-1234567890-abcdef",
        "stripe sk_live_51N9xYzAbCdEfGhIjKlMn",
        "hf hf_abcdefghijklmnopqrstuvwxyz1234",
        "groq gsk_abcdefghijklmnopqrstuvwxyz1234",
        "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.signature12345",
        "Authorization: Bearer my_super_secret_token_12345",
    ]
    for sample in samples:
        redacted = redact_text(sample)
        assert REDACTED_VALUE in redacted, f"Failed to redact: {sample}"
        assert redacted != sample


def test_redact_private_key_block() -> None:
    pem = (
        "key:\n"
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIBOgIBAAJBALe7\n"
        "-----END RSA PRIVATE KEY-----\n"
        "done"
    )
    redacted = redact_text(pem)
    assert "MIIBOgIBAAJBALe7" not in redacted
    assert REDACTED_VALUE in redacted
    assert redacted.endswith("done")


def test_redact_otps_without_false_positives_on_years() -> None:
    assert REDACTED_VALUE in redact_text("Your verification code is 482910.")
    assert REDACTED_VALUE in redact_text("2FA code: 991234")
    assert REDACTED_VALUE in redact_text("One-time password is 7788")
    assert REDACTED_VALUE in redact_text("otp=654321")

    benign = "In 2026 the project reached 1200 stars and 42 contributors."
    assert redact_text(benign) == benign


def test_redact_payment_cards_with_luhn_and_no_false_positives() -> None:
    assert is_luhn_valid("4111111111111111")
    assert not is_luhn_valid("4111111111111112")

    card_texts = [
        "Card: 4111 1111 1111 1111",
        "MC 5500-0000-0000-0004",
        "Amex 3782 822463 10005",
        "Discover 6011111111111117",
    ]
    for text in card_texts:
        redacted = redact_text(text)
        assert REDACTED_VALUE in redacted, f"Failed to redact card: {text}"

    non_cards = [
        "Timestamp 20261214113346",
        "Invalid Luhn 4111 1111 1111 1112",
        "Phone 1-800-555-0199",
        "Year 2026 and order #1234567890",
    ]
    for text in non_cards:
        assert redact_text(text) == text


def test_redact_kv_secrets_and_structured_values() -> None:
    assert redact_text('password="MySecretPassword1"') == f'password="{REDACTED_VALUE}"'
    assert redact_text("api_key: supersecret99") == f"api_key: {REDACTED_VALUE}"
    assert redact_text("client_secret=abc123xyz") == f"client_secret={REDACTED_VALUE}"

    nested = {
        "user": "alice",
        "password": "p1",
        "notes": ("Bearer token_abcdef123456", 42),
    }
    sanitized = json.loads(sanitize_args(nested))
    assert sanitized["user"] == "alice"
    assert sanitized["password"] == REDACTED_VALUE
    assert REDACTED_VALUE in sanitized["notes"][0]
    assert sanitized["notes"][1] == 42
    assert redact_value("otp=123456") == f"otp={REDACTED_VALUE}"
    assert scrub_secrets("ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234") == REDACTED_VALUE


def test_audit_logger_reuses_redactor(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.db")
    try:
        logger.record(
            tool_name="pay",
            tier=2,
            group_name="web",
            args={"note": "card 4111 1111 1111 1111", "secret": "s3cr3t"},
            decision="allow",
            tainted=False,
            outcome="ok",
        )
        rows = logger.recent(limit=1)
        stored = json.loads(rows[0]["args_json"])
        assert "4111" not in stored["note"]
        assert REDACTED_VALUE in stored["note"]
        assert stored["secret"] == REDACTED_VALUE
    finally:
        logger.close()


def test_memory_store_redacts_before_saving_and_embedding(tmp_path: Path) -> None:
    embedded_inputs: list[str] = []

    def tracking_embed(text: str) -> list[float]:
        embedded_inputs.append(text)
        return [1.0, 0.0, 0.0] if "OpenAI" in text else [0.0, 1.0, 0.0]

    with MemoryStore(db_path=tmp_path / "memory.db", embed_fn=tracking_embed) as store:
        store.remember("My OpenAI key is sk-proj-abcdefghijklmnopqrstuvwxyz1234")
        store.remember("Backup card is 4111 1111 1111 1111 and otp=987654")
        facts = [row["fact"] for row in store.list_all()]

    assert len(facts) == 2
    for fact in facts:
        assert "sk-proj-" not in fact
        assert "4111" not in fact
        assert "987654" not in fact
        assert REDACTED_VALUE in fact
    for emb_text in embedded_inputs:
        assert "sk-proj-" not in emb_text
        assert "4111" not in emb_text
        assert "987654" not in emb_text


def test_knowledge_base_redacts_docs_and_summaries(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "notes.md").write_text(
        "Deploy token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234\n"
        "Verification code is 482910\n"
        "Card 5500-0000-0000-0004\n",
        encoding="utf-8",
    )

    embedded_inputs: list[str] = []

    def tracking_embed(text: str) -> list[float]:
        embedded_inputs.append(text)
        return [1.0, 0.0, 0.0] if "OpenAI" in text else [0.0, 1.0, 0.0]

    with KnowledgeBase(db_path=tmp_path / "knowledge.db", embed_fn=tracking_embed) as kb:
        stats = kb.index_folders([docs_dir])
        assert stats["indexed_files"] == 1
        sid = kb.save_session_summary(
            "User shared password=TopSecret99 and card 4111 1111 1111 1111",
            turns_count=3,
        )
        assert sid > 0

        chunk_rows = kb._conn.execute("SELECT content FROM doc_chunks").fetchall()
        session_rows = kb._conn.execute("SELECT summary FROM sessions").fetchall()

    chunk_text_all = "\n".join(r["content"] for r in chunk_rows)
    assert "ghp_" not in chunk_text_all
    assert "482910" not in chunk_text_all
    assert "5500-0000-0000-0004" not in chunk_text_all
    assert REDACTED_VALUE in chunk_text_all

    summary_text = session_rows[0]["summary"]
    assert "TopSecret99" not in summary_text
    assert "4111" not in summary_text
    assert REDACTED_VALUE in summary_text

    for emb_text in embedded_inputs:
        assert "ghp_" not in emb_text
        assert "TopSecret99" not in emb_text
        assert "4111" not in emb_text
