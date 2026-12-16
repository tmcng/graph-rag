"""Theo dõi token, độ trễ, chi phí và ngoại suy quy mô từ mẫu 5 bài sang 74 bài + 80 câu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import tiktoken

from .config import DEFAULT_USD_TO_VND


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    pricing: Tuple[float, float],
) -> float:
    """Tính chi phí USD ước tính từ số token và bảng giá trên 1 triệu token."""
    in_price, out_price = pricing
    return (prompt_tokens / 1_000_000.0) * in_price + (completion_tokens / 1_000_000.0) * out_price


@dataclass
class PhaseStats:
    """Thống kê token và độ trễ của một pha (indexing hoặc querying)."""

    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self, pricing: Tuple[float, float] = (0.0, 0.0)) -> Dict[str, float | int]:
        cost_usd = estimate_cost_usd(self.prompt_tokens, self.completion_tokens, pricing)
        return {
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_seconds": round(self.latency_seconds, 4),
            "cost_usd": round(cost_usd, 6),
            "cost_vnd": round(cost_usd * DEFAULT_USD_TO_VND, 2),
        }


class UsageTracker:
    """Bộ đếm token theo pha, ưu tiên usage thực từ API và fallback tiktoken."""

    def __init__(self, pricing: Tuple[float, float] = (0.0, 0.0), encoding_name: str = "cl100k_base") -> None:
        self.pricing = pricing
        try:
            self._encoder = tiktoken.get_encoding(encoding_name)
        except Exception:
            self._encoder = None
        self.current_phase = "general"
        self.phases: Dict[str, PhaseStats] = {}

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._encoder is not None:
            return len(self._encoder.encode(text))
        return max(1, len(text.split()))

    def set_phase(self, phase: str) -> None:
        self.current_phase = phase
        if phase not in self.phases:
            self.phases[phase] = PhaseStats()

    def record_call(
        self,
        prompt_text: str,
        completion_text: str,
        latency_seconds: float,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        phase: str | None = None,
    ) -> None:
        target = phase or self.current_phase
        if target not in self.phases:
            self.phases[target] = PhaseStats()
        stats = self.phases[target]
        p_tok = prompt_tokens if prompt_tokens is not None else self.count_tokens(prompt_text)
        c_tok = completion_tokens if completion_tokens is not None else self.count_tokens(completion_text)
        stats.llm_calls += 1
        stats.prompt_tokens += int(p_tok)
        stats.completion_tokens += int(c_tok)
        stats.latency_seconds += float(latency_seconds)

    def snapshot_phase(self, phase: str) -> PhaseStats:
        s = self.phases.get(phase, PhaseStats())
        return PhaseStats(
            llm_calls=s.llm_calls,
            prompt_tokens=s.prompt_tokens,
            completion_tokens=s.completion_tokens,
            latency_seconds=s.latency_seconds,
        )

    @staticmethod
    def diff_stats(after: PhaseStats, before: PhaseStats) -> PhaseStats:
        return PhaseStats(
            llm_calls=max(0, after.llm_calls - before.llm_calls),
            prompt_tokens=max(0, after.prompt_tokens - before.prompt_tokens),
            completion_tokens=max(0, after.completion_tokens - before.completion_tokens),
            latency_seconds=max(0.0, after.latency_seconds - before.latency_seconds),
        )

    def extrapolate_cost(
        self,
        sample_articles: int,
        target_articles: Tuple[int, ...] = (30, 50, 74),
        sample_queries: int = 0,
        target_queries: int = 80,
    ) -> Dict[str, dict]:
        """Ngoại suy chi phí từ tập mẫu (ví dụ 5 bài) sang tập 74 bài Nhà Nguyễn và 80 câu benchmark."""
        if sample_articles <= 0:
            raise ValueError("sample_articles phải lớn hơn 0.")
        idx_stats = self.phases.get("indexing", PhaseStats())
        qry_stats = self.phases.get("querying", PhaseStats())

        per_art_p = idx_stats.prompt_tokens / sample_articles
        per_art_c = idx_stats.completion_tokens / sample_articles
        per_art_calls = idx_stats.llm_calls / sample_articles

        report: Dict[str, dict] = {
            "sample_measured": {
                "articles": sample_articles,
                "queries": sample_queries,
                "indexing": idx_stats.to_dict(self.pricing),
                "querying": qry_stats.to_dict(self.pricing),
            },
            "projections": {},
        }
        for n in target_articles:
            proj_idx_p = int(round(per_art_p * n))
            proj_idx_c = int(round(per_art_c * n))
            if sample_queries > 0 and qry_stats.total_tokens > 0:
                proj_qry_p = int(round((qry_stats.prompt_tokens / sample_queries) * target_queries))
                proj_qry_c = int(round((qry_stats.completion_tokens / sample_queries) * target_queries))
            else:
                proj_qry_p, proj_qry_c = 0, 0
            cost_usd = estimate_cost_usd(
                proj_idx_p + proj_qry_p,
                proj_idx_c + proj_qry_c,
                self.pricing,
            )
            report["projections"][f"{n}_articles_{target_queries}_queries"] = {
                "projected_indexing_calls": int(round(per_art_calls * n)),
                "projected_indexing_tokens": proj_idx_p + proj_idx_c,
                "projected_querying_tokens": proj_qry_p + proj_qry_c,
                "projected_total_tokens": proj_idx_p + proj_idx_c + proj_qry_p + proj_qry_c,
                "projected_cost_usd": round(cost_usd, 4),
                "projected_cost_vnd": round(cost_usd * DEFAULT_USD_TO_VND, 2),
            }
        return report
