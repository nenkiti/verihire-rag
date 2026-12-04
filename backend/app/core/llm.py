"""LLM and Embedding provider factory.

Defaults to native Google Gemini (`langchain-google-genai` / `google-genai` SDK) so
Google AI Studio `AQ.` keys work cleanly without OpenAI-compatible endpoints.
Supports optional `OPENAI_API_KEY` fallback and deterministic mock mode for CI.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
import math
import re
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class LLMGenerationResult:
    """Normalized LLM output with latency and token telemetry."""

    content: str
    provider: str
    model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


def estimate_tokens(text: str) -> int:
    """Lightweight heuristic token counter (~4 chars per token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def deterministic_embed(text: str, dims: int = 768) -> list[float]:
    """Deterministic bag-of-trigrams + token hash embedding for offline/CI fallback.

    Preserves semantic token overlap so cosine similarity behaves meaningfully
    in automated CI regression checks without calling external APIs.
    """
    vec = [0.0] * dims
    tokens = re.findall(r"[a-z0-9\+\#\.]{2,}", text.lower())
    if not tokens:
        return vec

    features: list[str] = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i + 1]}")

    for feat in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        idx1 = int.from_bytes(digest[0:4], "big") % dims
        idx2 = int.from_bytes(digest[4:8], "big") % dims
        sign1 = 1.0 if digest[8] % 2 == 0 else -1.0
        sign2 = 1.0 if digest[9] % 2 == 0 else -1.0
        vec[idx1] += sign1 * 1.0
        vec[idx2] += sign2 * 0.5

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [round(v / norm, 6) for v in vec]
    return vec


class AIProviderFactory:
    """Unified provider factory for chat completions and embeddings."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._gemini_embedder: Any = None
        self._gemini_chat_model_resolved: str | None = None
        self._gemini_embed_model_resolved: str | None = None
        self._openai_embedder: Any = None
        self._query_embed_cache: dict[str, list[float]] = {}

    @property
    def provider_name(self) -> str:
        return self.settings.active_provider

    @property
    def active_chat_model(self) -> str:
        if self.provider_name == "gemini":
            return self._gemini_chat_model_resolved or self.settings.gemini_model
        if self.provider_name == "openai":
            return self.settings.openai_model
        return "deterministic-rag-mock-v1"

    @property
    def active_embedding_model(self) -> str:
        if self.provider_name == "gemini":
            return (
                self._gemini_embed_model_resolved
                or self.settings.gemini_embedding_model
            )
        if self.provider_name == "openai":
            return self.settings.openai_embedding_model
        return "deterministic-hash-768"

    def _build_gemini_chat(
        self, model_name: str | None = None, temperature: float = 0.1
    ) -> Any:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name or self._gemini_chat_model_resolved or self.settings.gemini_model,
            google_api_key=self.settings.gemini_api_key,
            temperature=temperature,
            max_retries=1,
        )

    def _build_openai_chat(self, temperature: float = 0.1) -> Any:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=self.settings.openai_model,
            api_key=self.settings.openai_api_key,
            temperature=temperature,
            max_retries=2,
        )

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into fixed-dimension vectors."""
        if not texts:
            return []

        dims = self.settings.embedding_dimensions
        provider = self.provider_name

        if provider == "gemini" and self.settings.gemini_api_key:
            return await self._embed_with_gemini(texts, dims)
        if provider == "openai" and self.settings.openai_api_key:
            return await self._embed_with_openai(texts, dims)
        return [deterministic_embed(t, dims) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single search query with bounded in-memory caching for free-tier quota efficiency."""
        cache_key = f"{self.provider_name}:{text.strip()}"
        if cache_key in self._query_embed_cache:
            return self._query_embed_cache[cache_key]
        vectors = await self.embed_texts([text])
        vec = vectors[0] if vectors else [0.0] * self.settings.embedding_dimensions
        if len(self._query_embed_cache) > 256:
            self._query_embed_cache.clear()
        self._query_embed_cache[cache_key] = vec
        return vec

    async def _embed_with_gemini(
        self, texts: list[str], dims: int
    ) -> list[list[float]]:
        """Use native langchain-google-genai GoogleGenerativeAIEmbeddings.

        Automatically falls back to `models/gemini-embedding-001` if
        `text-embedding-004` is unavailable for the API key/region.
        """
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        candidate_models = [
            self._gemini_embed_model_resolved or self.settings.gemini_embedding_model,
            "models/text-embedding-004",
            "models/gemini-embedding-001",
            "gemini-embedding-001",
        ]
        seen: set[str] = set()
        ordered_candidates: list[str] = []
        for m in candidate_models:
            if m and m not in seen:
                seen.add(m)
                ordered_candidates.append(m)

        last_err: Exception | None = None
        for model_name in ordered_candidates:
            try:
                embedder = GoogleGenerativeAIEmbeddings(
                    model=model_name,
                    google_api_key=self.settings.gemini_api_key,
                )
                # Pass output_dimensionality when supported so vectors stay at 768 dims
                try:
                    raw_vecs = await embedder.aembed_documents(
                        texts, output_dimensionality=dims
                    )
                except TypeError:
                    raw_vecs = await embedder.aembed_documents(texts)

                normalized = [self._fit_dimensions(v, dims) for v in raw_vecs]
                self._gemini_embed_model_resolved = model_name
                return normalized
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "Gemini embedding with model '%s' failed: %s", model_name, exc
                )
                continue

        logger.error(
            "All Gemini embedding models failed (%s); falling back to deterministic embeddings.",
            last_err,
        )
        return [deterministic_embed(t, dims) for t in texts]

    async def _embed_with_openai(
        self, texts: list[str], dims: int
    ) -> list[list[float]]:
        from langchain_openai import OpenAIEmbeddings

        try:
            if self._openai_embedder is None:
                self._openai_embedder = OpenAIEmbeddings(
                    model=self.settings.openai_embedding_model,
                    api_key=self.settings.openai_api_key,
                    dimensions=dims,
                )
            raw_vecs = await self._openai_embedder.aembed_documents(texts)
            return [self._fit_dimensions(v, dims) for v in raw_vecs]
        except Exception as exc:
            logger.error(
                "OpenAI embedding failed (%s); falling back to deterministic embeddings.",
                exc,
            )
            return [deterministic_embed(t, dims) for t in texts]

    @staticmethod
    def _fit_dimensions(vec: list[float], dims: int) -> list[float]:
        """Truncate or pad vector to exact target dimension and L2-normalize."""
        if len(vec) > dims:
            vec = vec[:dims]
        elif len(vec) < dims:
            vec = list(vec) + [0.0] * (dims - len(vec))
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            return [float(v / norm) for v in vec]
        return [float(v) for v in vec]

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMGenerationResult:
        """Invoke the configured chat model via LangChain and capture telemetry."""
        start = time.perf_counter()
        provider = self.provider_name
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        if provider == "gemini" and self.settings.gemini_api_key:
            candidate_models = [
                self._gemini_chat_model_resolved or self.settings.gemini_model,
                "gemini-3.5-flash-lite",
                "gemini-flash-latest",
                "gemini-3.5-flash",
            ]
            seen: set[str] = set()
            ordered_models: list[str] = []
            for m in candidate_models:
                if m and m not in seen:
                    seen.add(m)
                    ordered_models.append(m)

            last_err: Exception | None = None
            for model_name in ordered_models:
                try:
                    chat = self._build_gemini_chat(
                        model_name=model_name, temperature=temperature
                    )
                    response = await chat.ainvoke(messages)
                    self._gemini_chat_model_resolved = model_name
                    return self._format_langchain_response(
                        response=response,
                        provider="gemini",
                        model=model_name,
                        start=start,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                    )
                except Exception as exc:
                    last_err = exc
                    logger.warning(
                        "Gemini generation with '%s' failed: %s", model_name, exc
                    )
                    # Only fall back across model names on 404/not-found/deprecated errors
                    err_str = str(exc).lower()
                    if "404" in err_str or "not found" in err_str or "no longer available" in err_str:
                        continue
                    break

            if self.settings.openai_api_key:
                provider = "openai"
            elif last_err is not None:
                raise last_err

        if provider == "openai" and self.settings.openai_api_key:
            chat = self._build_openai_chat(temperature=temperature)
            response = await chat.ainvoke(messages)
            return self._format_langchain_response(
                response=response,
                provider="openai",
                model=self.settings.openai_model,
                start=start,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )

        # Deterministic offline fallback for CI and tests
        latency_ms = (time.perf_counter() - start) * 1000.0
        mock_text = self._deterministic_synthesis(user_prompt)
        p_tokens = estimate_tokens(system_prompt + user_prompt)
        c_tokens = estimate_tokens(mock_text)
        return LLMGenerationResult(
            content=mock_text,
            provider="mock",
            model="deterministic-rag-mock-v1",
            latency_ms=round(latency_ms, 2),
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            total_tokens=p_tokens + c_tokens,
        )

    @staticmethod
    def _format_langchain_response(
        response: Any,
        provider: str,
        model: str,
        start: float,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGenerationResult:
        latency_ms = (time.perf_counter() - start) * 1000.0
        raw_content = getattr(response, "content", "")
        if isinstance(raw_content, list):
            parts = []
            for item in raw_content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(str(item))
            content = "\n".join(parts).strip()
        else:
            content = str(raw_content).strip()

        usage = getattr(response, "usage_metadata", None) or {}
        prompt_tokens = int(
            usage.get("input_tokens")
            or estimate_tokens(system_prompt + "\n" + user_prompt)
        )
        completion_tokens = int(
            usage.get("output_tokens") or estimate_tokens(content)
        )
        total_tokens = int(
            usage.get("total_tokens") or (prompt_tokens + completion_tokens)
        )

        return LLMGenerationResult(
            content=content,
            provider=provider,
            model=model,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    @staticmethod
    def _deterministic_synthesis(user_prompt: str) -> str:
        """Synthesize a strictly grounded answer from cited context blocks in mock mode."""
        chunk_matches = re.findall(
            r"\[(R-\d+|JD-\d+|C-\d+|[0-9a-fA-F\-]{6,})\]\s*\([^)]+\):\s*(.+?)(?=\n\[|\Z)",
            user_prompt,
            flags=re.DOTALL,
        )
        if not chunk_matches:
            return (
                "No retrieved context chunks were provided to verify this query. "
                "Cannot confirm claims without grounded evidence."
            )

        lines = ["Based strictly on the retrieved evidence:"]
        for cid, snippet in chunk_matches[:4]:
            clean = " ".join(snippet.strip().split())
            if len(clean) > 220:
                clean = clean[:217].rstrip() + "..."
            lines.append(f"- {clean} [{cid}]")
        return "\n".join(lines)


_factory_instance: AIProviderFactory | None = None


def get_ai_factory() -> AIProviderFactory:
    global _factory_instance
    if _factory_instance is None:
        _factory_instance = AIProviderFactory()
    return _factory_instance
