"""設定モデルのテスト。"""

from unittest.mock import patch

import pytest
from pydantic import SecretStr, ValidationError

from shared.config import Settings


class TestSettings:
    def test_default_values(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.qdrant_host == "localhost"
            assert settings.qdrant_port == 6333
            assert settings.qdrant_collection == "artworks_v1"
            assert settings.vector_dim == 1152

    def test_lm_studio_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.lm_studio_url == "http://localhost:1234"

    def test_embedding_service_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.embedding_service_url == "http://localhost:8100"

    def test_env_override(self) -> None:
        env = {"QDRANT_HOST": "qdrant-server", "QDRANT_PORT": "6334"}
        with patch.dict("os.environ", env, clear=True):
            settings = Settings(_env_file=None)
            assert settings.qdrant_host == "qdrant-server"
            assert settings.qdrant_port == 6334


class TestReindexSettingsDefaults:
    """zero-downtime-reindex で追加される設定項目の既定値。"""

    def test_qdrant_alias_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.qdrant_alias == "artworks_current"

    def test_qdrant_api_key_default_none(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.qdrant_api_key is None

    def test_reindex_validation_ratio_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.reindex_validation_ratio == 0.9

    def test_reindex_sample_queries_path_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.reindex_sample_queries_path == "config/reindex_samples.json"

    def test_log_format_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.log_format == "json"

    def test_log_level_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.log_level == "INFO"

    def test_service_name_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.service_name == "image-search"

    def test_env_name_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.env_name == "local"


class TestReindexSettingsEnvOverride:
    """zero-downtime-reindex の設定項目を環境変数から上書きできる。"""

    def test_qdrant_alias_override(self) -> None:
        with patch.dict("os.environ", {"QDRANT_ALIAS": "artworks_staging"}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.qdrant_alias == "artworks_staging"

    def test_qdrant_api_key_override_wraps_in_secret_str(self) -> None:
        with patch.dict("os.environ", {"QDRANT_API_KEY": "secret-key-123"}, clear=True):
            settings = Settings(_env_file=None)
            assert isinstance(settings.qdrant_api_key, SecretStr)
            assert settings.qdrant_api_key.get_secret_value() == "secret-key-123"

    def test_qdrant_api_key_not_exposed_in_repr(self) -> None:
        with patch.dict("os.environ", {"QDRANT_API_KEY": "secret-key-123"}, clear=True):
            settings = Settings(_env_file=None)
            assert "secret-key-123" not in repr(settings)
            assert "secret-key-123" not in str(settings)

    def test_qdrant_api_key_empty_string_normalized_to_none(self) -> None:
        """docker-compose の ${QDRANT_API_KEY:-} 起因の空文字を None 化する。"""
        with patch.dict("os.environ", {"QDRANT_API_KEY": ""}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.qdrant_api_key is None

    def test_reindex_validation_ratio_override(self) -> None:
        with patch.dict("os.environ", {"REINDEX_VALIDATION_RATIO": "0.75"}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.reindex_validation_ratio == 0.75

    def test_reindex_sample_queries_path_override(self) -> None:
        env = {"REINDEX_SAMPLE_QUERIES_PATH": "/tmp/samples.json"}
        with patch.dict("os.environ", env, clear=True):
            settings = Settings(_env_file=None)
            assert settings.reindex_sample_queries_path == "/tmp/samples.json"

    def test_log_format_override_text(self) -> None:
        with patch.dict("os.environ", {"LOG_FORMAT": "text"}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.log_format == "text"

    def test_log_level_override(self) -> None:
        with patch.dict("os.environ", {"LOG_LEVEL": "DEBUG"}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.log_level == "DEBUG"

    def test_service_name_override(self) -> None:
        with patch.dict("os.environ", {"SERVICE_NAME": "ingestion"}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.service_name == "ingestion"

    def test_env_name_override(self) -> None:
        with patch.dict("os.environ", {"ENV_NAME": "staging"}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.env_name == "staging"


class TestRewriteSettingsDefaults:
    """query-rewrite-rrf-fusion で追加される書き換え設定の既定値。"""

    def test_rewrite_enabled_default_true(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.rewrite_enabled is True

    def test_rewrite_model_default_empty(self) -> None:
        """空文字なら lm_studio_model を流用する規約。"""
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.rewrite_model == ""

    def test_rewrite_timeout_default_5s(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.rewrite_timeout_s == 5.0


class TestRewriteSettingsEnvOverride:
    """書き換え設定を環境変数から上書きできる。"""

    def test_rewrite_enabled_override_false(self) -> None:
        with patch.dict("os.environ", {"REWRITE_ENABLED": "false"}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.rewrite_enabled is False

    def test_rewrite_model_override(self) -> None:
        with patch.dict("os.environ", {"REWRITE_MODEL": "qwen3-4b"}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.rewrite_model == "qwen3-4b"

    def test_rewrite_timeout_override(self) -> None:
        with patch.dict("os.environ", {"REWRITE_TIMEOUT_S": "2.5"}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.rewrite_timeout_s == 2.5


class TestReindexSettingsValidation:
    """値の妥当性検証。"""

    def test_log_format_invalid_value_raises(self) -> None:
        with patch.dict("os.environ", {"LOG_FORMAT": "xml"}, clear=True):
            with pytest.raises(ValidationError):
                Settings(_env_file=None)

    def test_log_level_invalid_value_raises(self) -> None:
        with patch.dict("os.environ", {"LOG_LEVEL": "FOO"}, clear=True):
            with pytest.raises(ValidationError):
                Settings(_env_file=None)


class TestHybridSettingsDefaults:
    """e5-bm25-hybrid-reindex で追加される設定の既定値 (Req 1.5, 2.4, 4.4)。"""

    def test_text_embedding_model_id_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.text_embedding_model_id == "intfloat/multilingual-e5-large"

    def test_text_vector_dim_default_1024(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.text_vector_dim == 1024

    def test_text_prefixes_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.text_query_prefix == "query: "
            assert settings.text_doc_prefix == "passage: "

    def test_bm25_model_id_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.bm25_model_id == "Qdrant/bm25"

    def test_search_mode_default_legacy(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.search_mode == "legacy"

    def test_text_branch_query_source_default_raw(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.text_branch_query_source == "raw"

    def test_rerank_weights_default_match_current_constants(self) -> None:
        """既定値は現行リランカー定数と同値 (挙動不変、Req 4.4)。"""
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.rerank_w_vector == 0.65
            assert settings.rerank_w_motif == 0.15
            assert settings.rerank_w_color == 0.10
            assert settings.rerank_w_brightness == 0.05
            assert settings.rerank_w_freeform == 0.05


class TestHybridSettingsEnvOverride:
    """e5-bm25-hybrid-reindex の設定を環境変数から上書きできる。"""

    def test_text_embedding_model_id_override(self) -> None:
        env = {"TEXT_EMBEDDING_MODEL_ID": "intfloat/multilingual-e5-base"}
        with patch.dict("os.environ", env, clear=True):
            settings = Settings(_env_file=None)
            assert settings.text_embedding_model_id == "intfloat/multilingual-e5-base"

    def test_text_vector_dim_override(self) -> None:
        with patch.dict("os.environ", {"TEXT_VECTOR_DIM": "768"}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.text_vector_dim == 768

    def test_search_mode_override_hybrid(self) -> None:
        with patch.dict("os.environ", {"SEARCH_MODE": "hybrid"}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.search_mode == "hybrid"

    def test_search_mode_invalid_value_raises(self) -> None:
        with patch.dict("os.environ", {"SEARCH_MODE": "both"}, clear=True):
            with pytest.raises(ValidationError):
                Settings(_env_file=None)

    def test_text_branch_query_source_override_rewritten(self) -> None:
        env = {"TEXT_BRANCH_QUERY_SOURCE": "rewritten"}
        with patch.dict("os.environ", env, clear=True):
            settings = Settings(_env_file=None)
            assert settings.text_branch_query_source == "rewritten"

    def test_text_branch_query_source_invalid_value_raises(self) -> None:
        env = {"TEXT_BRANCH_QUERY_SOURCE": "original"}
        with patch.dict("os.environ", env, clear=True):
            with pytest.raises(ValidationError):
                Settings(_env_file=None)

    def test_rerank_weight_override(self) -> None:
        with patch.dict("os.environ", {"RERANK_W_VECTOR": "0.5"}, clear=True):
            settings = Settings(_env_file=None)
            assert settings.rerank_w_vector == 0.5
