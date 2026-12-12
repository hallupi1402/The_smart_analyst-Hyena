"""Select evidence for the final prompt, keeping chart captions with their sources."""

import re

from backend.app.core.observability.trace import RAGTrace


def needs_image_analysis(analysis: dict, question: str) -> bool:
    data_types = analysis.get("data_types_needed") or []
    if "image" in {str(item).lower() for item in data_types}:
        return True

    return has_image_keywords(question)


def _select_context_chunks(
    chunks: list[dict],
    top_k: int,
    needs_image: bool,
    trace: RAGTrace,
) -> list[dict]:
    if not needs_image:
        image_count = sum(
            chunk.get("source_collection") == "image" for chunk in chunks
        )
        chunks = [
            chunk for chunk in chunks
            if chunk.get("source_collection") != "image"
        ]
        trace.set_metric("non_intent_images_excluded", image_count)
    return chunks[:top_k]


def has_image_keywords(question: str) -> bool:
    normalized = question.lower()
    image_keywords = [
        "biểu đồ",
        "chart",
        "figure",
        "đồ thị",
        "ảnh",
        "image",
        "diagram",
        "diễn biến giá cổ phiếu",
        "vn-index",
    ]
    return any(keyword in normalized for keyword in image_keywords) or bool(
        re.search(r"\bhình(?:\s+\d+)?\b", normalized)
    )


def _get_usable_image_candidates(chunks: list[dict]) -> list[dict]:
    candidates = [
        chunk
        for chunk in chunks
        if chunk.get("source_collection") == "image"
        and _has_image_caption(chunk)
    ]
    return sorted(candidates, key=lambda chunk: float(chunk.get("score") or 0), reverse=True)


def _has_image_caption(chunk: dict) -> bool:
    metadata = chunk.get("metadata") or {}
    content = (chunk.get("content") or "").strip()
    if not content:
        return False
    if metadata.get("image_status") == "pending" or metadata.get("chunk_type") == "image_pending":
        return False
    if content.lower().startswith("pending chart/image crop"):
        return False
    return True


def _ensure_image_context(
    chunks: list[dict],
    image_candidates: list[dict],
    needs_image: bool,
    trace: RAGTrace,
) -> list[dict]:
    if not needs_image:
        trace.set_metric("image_forced_into_context", False)
        return chunks

    selected_images = [
        chunk
        for chunk in chunks
        if chunk.get("source_collection") == "image"
        and _has_image_caption(chunk)
    ]
    selected_ids = {chunk.get("id") for chunk in selected_images}

    if not image_candidates:
        trace.set_metric("image_forced_into_context", False)
        trace.set_metric("image_force_reason", "no_usable_image_caption")
        return chunks

    added_images = []
    for candidate in image_candidates:
        candidate_id = candidate.get("id")
        if candidate_id in selected_ids:
            continue
        selected_images.append(candidate)
        added_images.append(candidate)
        selected_ids.add(candidate_id)
        if len(selected_images) >= 2:
            break

    trace.set_metric("image_forced_into_context", bool(added_images))
    if added_images:
        trace.set_metric(
            "forced_image_scores",
            [round(float(chunk.get("score") or 0), 4) for chunk in added_images],
        )

    non_image_chunks = [
        chunk
        for chunk in chunks
        if chunk.get("source_collection") != "image"
    ]

    # Prioritize image chunks if query explicitly asks for charts/figures
    question_lower = trace.question.lower()
    if any(kw in question_lower for kw in ["biểu đồ", "hình", "chart", "figure"]):
        return selected_images + non_image_chunks

    return non_image_chunks + selected_images


def select_context(
    chunks: list[dict], top_k: int, needs_image: bool, trace: RAGTrace
) -> list[dict]:
    candidates = _get_usable_image_candidates(chunks)
    with trace.step("rerank"):
        selected = _select_context_chunks(chunks, top_k, needs_image, trace)
    trace.record_chunks("rerank", selected)
    selected = _ensure_image_context(selected, candidates, needs_image, trace)
    trace.record_chunks("context_selection", selected)
    images = [chunk.get("metadata") or {} for chunk in selected if chunk.get("source_collection") == "image"]
    trace.set_metric("selected_image_count", len(images))
    trace.set_metric(
        "selected_image_paths",
        [meta.get("image_path") or meta.get("local_image_path") for meta in images],
    )
    return selected
