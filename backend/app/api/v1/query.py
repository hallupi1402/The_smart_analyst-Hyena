import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from backend.app.api.deps import get_rag_engine, get_retriever
from backend.app.models.query import QueryRequest, QueryResponse

router = APIRouter()


@router.post("/", response_model=QueryResponse)
async def query(request: QueryRequest):
    try:
        result = await get_rag_engine().query(request)
        return QueryResponse(
            answer=result["answer"], sources=result["sources"], question=request.question
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/stream")
async def query_stream(request: QueryRequest):
    async def event_generator():
        try:
            async for event in get_rag_engine().stream_query(request):
                payload = event if isinstance(event, dict) else {"token": event}
                yield f"data: {json.dumps(payload)}\n\n"

            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/similar")
async def find_similar(request: QueryRequest):
    """Return ranked chunks without analysis, cache or answer generation."""
    try:
        top_k = max(1, request.top_k)
        filters = request.filters()
        options = request.retrieval_options(for_answer=False)
        chunks = get_retriever().retrieve(
            question=request.question, filters=filters or None, **options
        )
        return {
            "question": request.question,
            "retrieval_config": {
                "top_k": top_k,
                **options,
                "use_cache": request.use_cache,
                "filters": filters,
            },
            "results": chunks[:top_k],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/cache/stats")
async def cache_stats():
    try:
        cache = get_rag_engine().cache
        return {"cache": cache.stats() if cache else {"status": "disabled"}}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
