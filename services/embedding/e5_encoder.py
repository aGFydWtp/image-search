"""multilingual-e5 モデルラッパー。sentence-transformers + MPS/CPUバックエンドで推論する。

text_semantic ベクトル (1024 次元) の生成を担う。プレフィックス
(`query: ` / `passage: `) の付与は呼び出し側 (app の /embed/text/e5) の責務。
"""

import logging

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "intfloat/multilingual-e5-large"


class E5Encoder:
    """multilingual-e5 によるテキスト埋め込み生成。MPS 優先・CPU フォールバック。"""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "auto") -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"

        logger.info("Loading e5 model %s on %s...", model_id, device)
        try:
            self._model = SentenceTransformer(model_id, device=device)
        except Exception:
            if device != "mps":
                raise
            logger.warning(
                "Failed to load e5 model on MPS, falling back to CPU: %s", model_id
            )
            device = "cpu"
            self._model = SentenceTransformer(model_id, device="cpu")

        self._device = device
        self.model_id = model_id
        self.vector_dim = int(self._model.get_sentence_embedding_dimension())
        logger.info("e5 model loaded successfully (dim=%d)", self.vector_dim)

    def encode(self, text: str) -> list[float]:
        """プレフィックス付与済みテキストから埋め込みベクトルを生成する。"""
        vector = self._model.encode([text], show_progress_bar=False)[0]
        return [float(v) for v in vector]

    def warmup(self) -> None:
        """モデルのウォームアップ（初回推論の遅延を回避）。"""
        logger.info("Warming up e5 model...")
        self.encode("query: warmup")
        logger.info("e5 warmup complete")
