# HYENA V2 — Agentic Multimodal RAG Upgrade Plan

> **Ngày lập kế hoạch:** 10/12/2026  
> **Repository:** [The_smart_analyst-Hyena](https://github.com/hallupi1402/The_smart_analyst-Hyena)  
> **Định hướng:** Agentic Multimodal RAG for Financial Document Intelligence

## 1. Mục tiêu dự án

Nâng cấp Hyena từ một chatbot hỏi đáp trên báo cáo tài chính thành hệ thống AI có khả năng truy xuất đa phương thức, phân tích số liệu, chủ động tìm kiếm bằng chứng và trình bày kết quả dưới dạng báo cáo hoặc dashboard có trích dẫn.

Ba mục tiêu chính:

1. **True Multimodal Retrieval:** Truy xuất trực tiếp văn bản, bảng biểu và hình ảnh trang PDF thay vì phụ thuộc hoàn toàn vào bản tóm tắt hình ảnh.
2. **Agentic Financial Reasoning:** Chủ động phân rã câu hỏi, tìm kiếm nhiều bước, gọi công cụ tính toán và kiểm chứng bằng chứng.
3. **Interactive AI Application:** Trình bày kết quả dưới dạng bảng, biểu đồ, tài liệu nguồn và dashboard tương tác.

Câu hỏi nghiên cứu: Việc bổ sung visual retrieval, hybrid search và agentic reasoning có cải thiện độ chính xác truy xuất và trả lời câu hỏi tài chính so với Hyena hiện tại không? Mức cải thiện có tương xứng với chi phí và độ trễ phát sinh không?

## 2. Baseline — Hyena hiện tại

Kiến trúc dưới đây được tổng hợp từ phần review README trước đó; cần kiểm tra mã nguồn và cấu hình thực tế trước khi triển khai.

| Thành phần | Baseline dự kiến |
|---|---|
| Document parsing | LlamaParse |
| Multimodal processing | Text chunks, table Markdown, image summaries |
| Embedding | OpenAI text embedding |
| Vector database | Qdrant |
| Retrieval | Bi-encoder, Top 20 |
| Reranking | BGE-Reranker-v2-m3, Top 5 |
| Generation | OpenAI LLM |
| Query routing | Intent Analyzer |
| Semantic cache | Redis, similarity threshold 0.92 |
| Background jobs | Celery |
| Backend | FastAPI |
| Deployment | Docker, Nginx |
| Evaluation | Thư mục `eval`, RAGAS-related files |

```mermaid
flowchart TD
    A[Financial PDF] --> B[LlamaParse]
    B --> C[Text chunks]
    B --> D[Table Markdown]
    B --> E[Image summaries]
    C --> F[Text embedding]
    D --> F
    E --> F
    F --> G[Qdrant]
    Q[User query] --> H[Dense retrieval Top 20]
    G --> H
    H --> I[Text reranker Top 5]
    I --> J[LLM answer]
```

### Hạn chế cần xác minh bằng thực nghiệm

- Image summary có thể làm mất bố cục, nhãn biểu đồ và số liệu gốc.
- Dense retrieval có thể bỏ sót tên chỉ tiêu kế toán, mã doanh nghiệp, năm và thuật ngữ chính xác.
- Bảng Markdown không đảm bảo truy vấn hoặc tính toán chính xác trên nhiều kỳ báo cáo.
- Single-shot retrieval có thể thiếu bằng chứng khi câu hỏi yêu cầu nhiều tài liệu.
- Semantic cache có thể nhầm câu hỏi gần nghĩa nhưng khác công ty, kỳ báo cáo hoặc phiên bản tài liệu.
- Cần đo citation accuracy và numerical accuracy, không chỉ chất lượng câu trả lời chung.

## 3. Kiến trúc mục tiêu

```mermaid
flowchart TD
    subgraph ING[Document ingestion]
        A[Financial PDF] --> B[Layout-aware parser]
        B --> C[Text and metadata]
        B --> D[Page images]
        B --> E[Structured tables]
        C --> F[Dense and sparse embedding]
        D --> G[Visual embedding]
        F --> H[Qdrant]
        G --> H
        E --> I[DuckDB or PostgreSQL]
        B --> S[Original PDF and evidence store]
    end
    subgraph QUERY[Query engine]
        Q[User query] --> R[Router and planner]
        R --> T[Hybrid retrieval]
        H --> T
        T --> U[RRF and multimodal reranker]
        R --> V[Read source]
        S --> V
        R --> W[SQL and calculation tools]
        I --> W
        U --> X[Evidence verification]
        V --> X
        W --> X
        X -->|Missing evidence: bounded retry| R
        X -->|Sufficient evidence| Y[LLM synthesis]
        Y --> Z[Answer, citations, charts and dashboard]
    end
```

### Technology stack đề xuất

| Layer | Giữ lại / nâng cấp | Ứng viên |
|---|---|---|
| Parsing | Giữ baseline, benchmark parser mới | LlamaParse, PaddleOCR-VL, Docling, MinerU, Nemotron Parse |
| Text retrieval | Giữ dense, bổ sung sparse | OpenAI embedding, BM25 hoặc sparse encoder |
| Visual retrieval | Thêm nhánh độc lập | Qwen3-VL-Embedding, Nemotron Embed, ColPali/ColQwen, Jina Embeddings v4 |
| Vector storage | Giữ | Qdrant: dense, sparse, multivector nếu cần |
| Rank fusion | Thêm | Reciprocal Rank Fusion (RRF) |
| Reranking | Benchmark | BGE hiện tại, Qwen3-VL-Reranker, Nemotron Rerank |
| Structured data | Thêm | DuckDB hoặc PostgreSQL |
| Agent orchestration | Thêm | LangGraph hoặc stateful agent loop tự triển khai |
| Tools | Thêm | Read-only SQL, calculator, PDF evidence reader |
| Frontend | Nâng cấp | Streaming, chart components, PDF viewer; AG-UI/MCP Apps nếu phù hợp |
| Evaluation | Mở rộng | Retrieval metrics, numerical accuracy, citations, cost, latency |
| Infrastructure | Giữ và điều chỉnh | FastAPI, Celery, Redis, Docker, Nginx |

Không cần tích hợp tất cả model/framework. Chọn một ứng viên visual embedding và một ứng viên multimodal reranker sau pilot; giữ các thành phần còn lại cố định để so sánh.

## 4. Roadmap triển khai

### Phase 1 — Establish Baseline & Evaluation

**Mục tiêu:** Có baseline tái lập được trước khi thay đổi hệ thống.

- [ ] Audit `backend`, `eval`, `research`, cấu hình embedding, retrieval, reranking và cache.
- [ ] Pin Git commit, dependency versions, model IDs, prompts và cấu hình Top-K.
- [ ] Chạy lại pipeline hiện tại trên một bộ PDF cố định.
- [ ] Kiểm tra benchmark FinMRAGBench, ViDoRe Finance, FinanceBench và điều kiện sử dụng; chọn bộ phù hợp.
- [ ] Xây bộ test tiếng Việt từ báo cáo tài chính, có answer và evidence page được kiểm tra thủ công.
- [ ] Phân nhóm câu hỏi: text, bảng, biểu đồ, tính toán, nhiều tài liệu, không đủ bằng chứng.
- [ ] Ghi lại Recall@K, nDCG@K, answer accuracy, numerical accuracy, citation accuracy, latency và cost.
- [ ] Cố định tập test; không dùng nó để điều chỉnh prompts hoặc retrieval parameters.

**Deliverables:** baseline report, benchmark runner, evaluation dataset, config snapshot.

**Điều kiện hoàn thành:** Baseline chạy lại được trên cùng dữ liệu và tạo báo cáo metrics nhất quán. Tách thời gian indexing khỏi độ trễ mỗi query.

### Phase 2 — Hybrid & Visual Retrieval

**Mục tiêu:** Tìm đúng trang PDF và bằng chứng, kể cả bảng và biểu đồ.

#### 2A. Sparse + dense retrieval

- [x] Bổ sung sparse lexical sidecar cho text, table và image chunks trong Qdrant.
- [ ] Thêm metadata filters: document ID, công ty, kỳ báo cáo, ngôn ngữ, loại báo cáo.
- [x] Kết hợp dense/sparse bằng Reciprocal Rank Fusion (RRF).
- [ ] Tune Top-K/RRF trên validation set.
- [x] So sánh với dense-only baseline trên bộ test FPT hiện có.

**E0/E1 retrieval pilot (2026-12-10):** Cùng 100 câu hỏi (`fpt_2025_qa_100_review.jsonl`), trong đó 90 câu answerable được tính metric và 10 câu unanswerable được loại khỏi retrieval metrics. Cả hai run dùng `top_k=10`, heuristic reranker và filter `company=FPT, year=2025`. Đối chiếu các chunk được trả về xác nhận cả hai run lấy kết quả từ ba document IDs `4d9aca60-40f2-4d23-bbf0-a56b6cd2dc34`, `a88364e5-38a4-4b61-a338-94eba02c0509` và `b7cdbd18-18a6-477f-8830-891626a16525`.

| Metric | E0 dense | E1 hybrid | Change |
|---|---:|---:|---:|
| Hit@5 | 0.7889 | 0.7222 | -0.0667 |
| Recall@5 | 0.7333 | 0.6833 | -0.0500 |
| Hit@10 | 0.8222 | 0.9333 | +0.1111 |
| Recall@10 | 0.7889 | 0.9167 | +0.1278 |
| MRR | 0.6329 | 0.5453 | -0.0876 |
| Page accuracy | 0.9222 | 0.9778 | +0.0556 |

Hybrid improved retrieval coverage at K=10, especially table Recall@10 (0.64 → 0.88) and text Recall@10 (0.76 → 0.92), but reduced Hit@5 and MRR. Keep dense as the default for the current top-5 answer path; expose hybrid as an opt-in mode until a held-out validation set and reranker tuning show that early ranking improves. This test covers FPT only and does not establish cross-company performance.

The running Qdrant server is v1.12.0. Adding sparse-vector configuration to its existing dense collections returned an error, so the implementation stores lexical vectors in parallel sidecar collections and leaves dense collections untouched. Qdrant documents hybrid dense/sparse search and RRF support from v1.10.0 ([Qdrant hybrid queries](https://qdrant.tech/documentation/hybrid-queries/)). Backfill command: `docker compose exec -T backend python -m eval.scripts.backfill_sparse_vectors`. It indexed 383 of 384 existing chunks; one chunk had no indexable tokens.

Reports: `eval/reports/retrieval_20261210_132440` (E0) and `eval/reports/retrieval_20261210_133816` (E1). Latency is not used to select a mode: each run hit the API's 20 requests/minute rate limit four times, and the eval client's retry waits contaminate average latency. Answer accuracy, numerical accuracy, citations and API cost were not measured in this retrieval-only pilot.

**Khóa tài liệu cho benchmark:** API nhận `doc_id` ở cả truy xuất, trả lời thường và streaming. Hai runner có cờ `--doc-id` và `--search-mode`. Ví dụ chạy lại bằng API, thay `dense` bằng `hybrid` cho lần so sánh:

```bash
docker compose exec -T backend python -m eval.scripts.run_retrieval_eval \
  --api-base http://localhost:8000/api/v1 \
  --test-set eval/test_sets/fpt_2025_qa_100_review.jsonl \
  --doc-id b7cdbd18-18a6-477f-8830-891626a16525 \
  --search-mode dense --top-k 10 --reranker heuristic
```

**Benchmark khóa một tài liệu (2026-12-10):** 90 câu có đáp án trên bản FPT gồm 44 chunks. Cả hai chế độ dùng cùng heuristic reranker và phân bổ top 10 là 3 text, 5 table, 2 image.

| Metric | Dense | Hybrid |
|---|---:|---:|
| Recall@5 | 92.78% | 90.56% |
| Recall@10 | 95.00% | 97.78% |
| MRR | 0.7270 | 0.5516 |
| Thời gian trung bình trong route handler | 605 ms | 634 ms |

Gọi trực tiếp handler `find_similar` và đổi thứ tự hai chế độ theo từng câu để đo retrieval cùng với embedding, loại phần HTTP và thời gian chờ rate limit. Mọi chunk trả về đều thuộc document ID đã chọn. Reports nằm tại `eval/reports/scoped_dense/retrieval_20261210_134922` và `eval/reports/scoped_hybrid/retrieval_20261210_134922`.

Giữ dense mặc định. Bước kế tiếp là thử rerank tập ứng viên hybrid rộng hơn trên validation có tài liệu khác, so sánh Recall@5, MRR và latency. Trên bản FPT này, nhóm chart đã đạt Recall@10 100% ở cả hai chế độ. Để đo đóng góp của visual retrieval, pilot cần thêm báo cáo có bằng chứng biểu đồ mà cách truy xuất caption hiện tại bỏ sót.

**Thử nghiệm độ rộng ứng viên trước reranking (2026-12-10):** Dùng VNDIRECT để chọn cấu hình và VCBS để kiểm tra trên báo cáo thứ hai. Mỗi lượt khóa đúng document ID. Hệ số 1× tương ứng 3 text, 5 table, 2 image trước rerank. Hệ số 2× và 3× nhân các giới hạn này, đồng thời mở rộng cửa sổ tìm kiếm dense/sparse nội bộ của RRF. Output vẫn giới hạn top 10.

| Tài liệu | Cấu hình | Recall@5 | Recall@10 | MRR |
|---|---|---:|---:|---:|
| VNDIRECT (90 câu) | Dense | 60.00% | 77.78% | 0.4581 |
| VNDIRECT | Hybrid 1× | 70.00% | 83.33% | 0.3782 |
| VNDIRECT | Hybrid 2× | 52.22% | 83.33% | 0.3168 |
| VNDIRECT | Hybrid 3× | 27.78% | 80.00% | 0.3010 |
| VCBS (91 câu) | Dense | 69.23% | 78.02% | 0.5237 |
| VCBS | Hybrid 1× | 65.93% | 84.62% | 0.3289 |
| VCBS | Hybrid 2× | 54.95% | 78.02% | 0.2352 |

Ảnh chiếm 343/450 vị trí top 5 ở VNDIRECT hybrid 2×, so với 152/450 ở 1×. Trên VCBS con số là 312/455 so với 141/455. Cả hai bộ câu hỏi chấm theo trang và loại chunk, vì `required_terms` đều trống. Một số chunk ảnh VCBS còn ở trạng thái pending, nên chỉ số có thể tính đúng trang khi chunk chưa có số liệu từ biểu đồ.

Runner `eval/scripts/run_candidate_depth_eval.py` lưu từng cấu hình dưới `eval/reports/candidate_depth/`. Latency của thử nghiệm này loại thời gian tạo embedding và HTTP, chỉ so sánh truy xuất và rerank trong mỗi lượt chạy.

**Giới hạn modality sau rerank:** Hybrid 2× lấy ứng viên rộng hơn, sau đó giữ tối đa 3 text, 5 table và 2 image theo thứ tự rerank.

| Tài liệu | Cấu hình | Recall@5 | Recall@10 | MRR | Latency trung bình |
|---|---|---:|---:|---:|---:|
| VNDIRECT | Hybrid 1× | 70.00% | 83.33% | 0.3782 | 38.33 ms |
| VNDIRECT | Hybrid 2× | 52.22% | 83.33% | 0.3168 | 46.76 ms |
| VNDIRECT | Hybrid 2× có giới hạn | 67.78% | 84.44% | 0.3612 | 46.72 ms |
| FPT | Hybrid 1× | 90.56% | 97.78% | 0.5516 | 36.99 ms |
| FPT | Hybrid 2× | 58.33% | 97.78% | 0.4572 | 45.16 ms |
| FPT | Hybrid 2× có giới hạn | 90.00% | 98.89% | 0.5100 | 42.48 ms |

Giới hạn modality phục hồi Recall@5 so với 2× không giới hạn. Cấu hình 1× vẫn có Recall@5, MRR và latency tốt hơn trong cả hai báo cáo, nên giữ 2× có giới hạn ở runner thử nghiệm. Không đổi đường truy vấn của ứng dụng.

#### 2B. Page-level visual retrieval

**Baseline cấp trang từ kết quả truy xuất chunk:** Lấy 10 chunk đã xếp hạng, khử trùng số trang theo thứ tự xuất hiện rồi đo tỷ lệ trang được gắn nhãn có mặt trong 5 trang đầu, chỉ trên nhóm image.

| Tài liệu | Câu hỏi image | Dense | Hybrid 1× |
|---|---:|---:|---:|
| VNDIRECT | 25 | 88.00% | 88.00% |
| VCBS | 15 | 61.67% | 68.33% |
| FPT | 25 | 100.00% | 100.00% |

Ưu tiên VNDIRECT cho pilot đầu tiên. Trong các câu chưa được baseline hit, hai câu tham chiếu Hình 10 ở trang 6; tiêu đề hình xuất hiện ở trang này theo text của PDF. Bộ VCBS phù hợp làm kiểm tra bổ sung sau khi review nhãn nhiều trang, ví dụ `vcbs_auto_157` gắn bốn trang cho một câu hỏi về Bảng 13. Các điểm này đo độ bao phủ trang theo nhãn hiện có.

**Kiểm tra corpus local trước visual pilot (2026-12-10):** Tài liệu VNDIRECT đang có 13 crop hình ở các trang 1, 2, 4, 5, 6, 7 và 9. Các crop bao phủ trang được gắn nhãn của 24/25 câu hỏi image; trang 8 chưa có crop. Dense baseline đạt page hit 22/25 (88%). Ba câu chưa hit là `fpt_bc_image_006` (trang 2) và `fpt_bc_image_014`, `fpt_bc_image_017` (trang 6). Crop Hình 10 trang 6 tồn tại tại `uploads/images/cfdaea35-0e10-4efb-916c-0312323b5a22/page_6_01_figure.png`, nên có thể dùng để kiểm tra xếp hạng trực tiếp theo hình. Repo hiện chưa có model vision retrieval chạy cục bộ; pilot bên dưới dùng GPT-4o qua API.

- [x] Render trang PDF thành ảnh, lưu `document_id`, `page_number`, phiên bản tài liệu và đường dẫn ảnh. Đã render đủ 14 trang ở 120 DPI; manifest và SHA-256 nguồn nằm tại `uploads/images/cfdaea35-0e10-4efb-916c-0312323b5a22/full_pages/manifest.json`.
- [x] Chạy pilot với Gemini Embedding 2; các model Qwen3-VL-Embedding, Nemotron Embed và ColPali/ColQwen chưa được benchmark trên project data.
- [x] Index visual embeddings trong Qdrant cho pilot. Nếu dùng late-interaction model, cấu hình multivector phù hợp với model.
- [x] Dùng text query truy xuất ảnh trang PDF trong eval pilot, giữ ảnh gốc làm bằng chứng. Chưa nối đường này vào API ứng dụng.
- [ ] Kết hợp text, sparse và visual rankings bằng RRF ở cấp page/evidence thống nhất; khử trùng lặp.

**GPT-4o full-page ranking pilot (2026-12-10):** Dùng một lần gọi GPT-4o để xếp hạng trực tiếp 14 ảnh trang theo từng câu trong 25 câu hỏi image. Chấm page hit@5 sau khi so với top 5 trang duy nhất từ dense baseline trên cùng bộ câu hỏi.

| Candidate set | GPT-4o visual ranking | Dense baseline | Chênh lệch |
|---|---:|---:|---:|
| 13 crop hình (24 câu có trang candidate) | 23/24 (95.83%) | 21/24 (87.50%) | +2 hit |
| 14 ảnh trang đầy đủ (25 câu) | 24/25 (96.00%) | 22/25 (88.00%) | +2 hit, +8 điểm phần trăm |

Với ảnh trang đầy đủ, visual ranking tìm được ba câu dense bỏ sót (`fpt_bc_image_006`, `fpt_bc_image_014`, `fpt_bc_image_017`) nhưng bỏ sót `fpt_bc_image_008` mà dense tìm được. Full-page set gồm trang 8 nên không loại câu hỏi nào. Đây là pilot một tài liệu và một batch model, không phải số liệu xác nhận tổng quát. GPT-4o nhận toàn bộ ảnh trang trong ngữ cảnh; đây không phải embedding retrieval, không được tích hợp vào API và không có training/fine-tuning. Đo được 18,338 token usage theo API; latency và cost chưa được benchmark. Vì vậy chưa thay dense mặc định. Kết quả theo từng câu ở `eval/reports/visual_rerank_pilot/full_page_20261210/`; ảnh trang và hash tài liệu trong manifest nêu trên.

**Chọn ứng viên cho embedding pilot:** [Gemini Embedding 2](https://ai.google.dev/gemini-api/docs/embeddings) hiện hỗ trợ ảnh và text trong cùng embedding space, vector mặc định 3072 chiều và tối đa 6 ảnh mỗi request. Đây là đường thử phù hợp với page-level retrieval, dùng được cấu hình Google API hiện có và không cần tải model lên máy. Máy local không có CUDA; hiện còn khoảng 1.8 GiB RAM khả dụng, nên chưa phù hợp để tải model vision 1B–2B tham số về chạy CPU. NVIDIA Nemotron Embed VL 1B v2 là lựa chọn model local/API khác, nhưng API reference công khai hiện mô tả input text; chưa xác minh được API này nhận ảnh trang.

Đã gửi 14 ảnh trang và 25 câu hỏi benchmark tới Gemini sau khi người dùng cho phép riêng bước này; auto-review ban đầu chặn request do nhà cung cấp khác OpenAI. Theo bảng giá Google hiện tại, dữ liệu của free tier có thể được dùng để cải thiện sản phẩm; paid tier thì không. Không cài thêm SDK; Qdrant và đường truy vấn ứng dụng chưa bị thay đổi.

**Gemini Embedding 2 page retrieval pilot (2026-12-10):** Sau khi được cho phép, embed 14 ảnh trang và 25 query vào cùng không gian vector. Tính cosine ranking trực tiếp trong eval runner; chưa ghi embedding vào Qdrant. So sánh với page ranking dense baseline trên cùng 25 câu:

| Cấu hình | Recall@1 | Recall@5 | MRR@10 |
|---|---:|---:|---:|
| Dense baseline | 18/25 (72%) | 22/25 (88%) | 0.7833 |
| Gemini image embeddings | 16/25 (64%) | 25/25 (100%) | 0.7607 |

Embedding API trả vector 3072 chiều. Hai batch API mất tổng 10.571 giây (8.926 giây cho 14 trang, 1.645 giây cho 25 query); đây là thời gian batch đo một lượt, không phải latency từng query. Chưa có chi phí billing chính xác trong response. Artifact gồm vectors và metrics tại `eval/reports/visual_embedding_pilot/gemini_embedding_2_20261210/`. Visual-only tăng Recall@5 nhưng làm thấp MRR@10, nên chưa thay dense.

**Offline page-level RRF ablation:** Kết hợp ranking trang dense hoặc hybrid với Gemini visual ranking bằng reciprocal rank fusion (`k=60`), chưa cần gọi API hay truy cập database:

| Cấu hình | Visual weight | Recall@1 | Recall@5 | MRR@10 |
|---|---:|---:|---:|---:|
| Dense | — | 18/25 | 22/25 (88%) | 0.7833 |
| Dense + visual RRF | 0.25 | 18/25 | 23/25 (92%) | 0.8070 |
| Dense + visual RRF | 0.5 | 18/25 | 23/25 (92%) | 0.8104 |
| Dense + visual RRF | 1.0 | 16/25 | 23/25 (92%) | 0.7670 |
| Hybrid 1× | — | 17/25 | 22/25 (88%) | 0.7567 |
| Hybrid 1× + visual RRF | 0.25 | 17/25 | 22/25 (88%) | 0.7798 |

Dense + visual RRF với visual weight 0.5 là cấu hình thử tốt nhất trên bộ này: thêm một hit ở Recall@5 và tăng MRR@10 lên 0.8104; Recall@1 giữ nguyên. Hybrid + visual chưa tăng Recall@5. Đây là ablation trên cùng một tài liệu dùng để thử weight, nên weight 0.5 chỉ là ứng viên cho bước kế tiếp, không phải cấu hình đã xác nhận. Bảng per-query nằm tại `eval/reports/visual_embedding_pilot/gemini_embedding_2_20261210/fusion_analysis.json`.

**Qdrant index parity pilot:** Đã thêm `eval/scripts/run_visual_index_pilot.py` để index 14 Gemini vectors vào collection tách biệt và truy vấn 25 text-query vectors đã cache. Lần chạy đầu trên Qdrant tạm khớp ranking offline 25/25; Recall@1 16/25, Recall@5 25/25, MRR@10 0.7607, p50 11.755 ms, p95 15.100 ms (Qdrant-only).

Lần tạo collection trên Qdrant app ban đầu gặp RocksDB `Too many open files` khi container có `nofile=1024`. Đã đặt `nofile` soft/hard 65,535 riêng cho service Qdrant trong `docker-compose.yml` và recreate service, giữ nguyên named volume. Sau khi khởi động lại, index vào collection riêng `visual_pages_gemini_embedding_2_pilot_main` thành công: 14 trang, 25 query, ranking khớp offline 25/25, Recall@1 16/25, Recall@5 25/25, MRR@10 0.7607, p50 6.935 ms, p95 9.081 ms. Latency chỉ đo truy vấn Qdrant, không gồm Gemini query embedding. Báo cáo mới tại `eval/reports/visual_embedding_pilot/gemini_embedding_2_20261210/qdrant_main_retry_20261210/qdrant_index_eval.json`. Các collection production không bị sửa; collection pilot chưa được nối vào API.

**Parity trên holdout VCBS:** Cùng runner đã index 11 trang và truy vấn 8 text embeddings vào collection tách biệt `visual_pages_gemini_embedding_2_vcbs_pilot_main`. Qdrant khớp ranking cosine offline 8/8; hit@1 6/8, hit@5 8/8, MRR@10 0.8167, p50 5.803 ms và p95 7.328 ms (Qdrant-only). Vector và ground-truth dùng bộ VCBS 8 câu đã review; input eval chuẩn hóa được lưu cùng report tại `eval/reports/visual_embedding_pilot/vcbs_reviewed_gemini_embedding_2_20261210/qdrant_main_20261210/`. Đây kiểm chứng lưu trữ/truy vấn trên tài liệu thứ hai, không phải bằng chứng chất lượng tổng quát hay tích hợp ứng dụng.

**Rà nhãn VCBS trước cross-validation:** So với `Docs/VCBS_4Q2025_11.pdf`, bộ image gốc có bảy câu không khớp nội dung tài liệu: các câu về Hình 2/3, Hình 7/8, Hình 11 và Hình 12/Bảng 13. Mười bốn câu còn dùng lặp lại nhãn trang `[2,5,7,8]`, dù bằng chứng nằm ở nhiều trang khác. Không dùng nguyên metric VCBS trước đó làm cross-validation. Tạo bộ reviewed riêng `eval/test_sets/vcbs_visual_qa_reviewed_8.jsonl`: 8 câu có thể đối chiếu với trang 1, 3 hoặc 5 của PDF; 7 câu không phù hợp được loại khỏi holdout. Đây là holdout nhỏ, kết quả chỉ để kiểm tra ban đầu, chưa đủ khẳng định tổng quát hóa.

Trên 8 nhãn đã review, dense và hybrid đều đạt page hit@5 8/8 (100%), nhưng page hit@1 chỉ 1/8; MRR@10 lần lượt 0.5417 và 0.5104. Đây là baseline từ các retrieval reports đã có, chấm lại bằng nhãn trang đã sửa. Report tại `eval/reports/visual_embedding_pilot/vcbs_reviewed_dense_baseline.json`.

**Gemini visual holdout trên VCBS (2026-12-10):** Sau khi người dùng cho phép riêng payload VCBS, embed 11 trang và 8 query bằng cùng model Gemini Embedding 2. Không tune lại visual RRF weight 0.5. Visual-only đạt hit@1 6/8, hit@5 8/8, MRR@10 0.8167. Dense + visual RRF weight 0.5 đạt 4/8, 8/8, MRR 0.7188; hybrid + visual đạt 4/8, 8/8, MRR 0.7500. Hai baseline đều giữ hit@5 8/8; visual retrieval không tăng Recall@5 trên bộ nhỏ này, nhưng visual-only và các fusion đều xếp hạng bằng chứng cao hơn ở MRR so với dense 0.5417 và hybrid 0.5104. Embedding batches mất 4.757 giây tổng (3.162 giây cho 11 trang, 1.595 giây cho 8 query); đây không phải latency từng query. Vectors/metrics tại `eval/reports/visual_embedding_pilot/vcbs_reviewed_gemini_embedding_2_20261210/`. Kết quả chỉ mang tính định hướng do holdout có 8 câu, trong đó bốn câu cùng truy về trang 3.

**Holdout visual FRT đã rà nhãn (2026-12-10):** Tạo `eval/test_sets/frt_visual_qa_reviewed_10.jsonl` gồm 10 câu dựa trên biểu đồ trang 5–7 của `Docs/FRT_BCCapnhat_20250610.pdf`; nhãn trang và nội dung biểu đồ đã được đối chiếu trực tiếp với PDF. Thêm `eval/scripts/run_visual_embedding_eval.py` để render trang PDF, gọi Gemini Embedding 2 theo batch và tính page Recall@1/5, MRR@10. Sau khi người dùng chấp thuận gửi tài liệu FRT, embed đủ 14 trang và 10 query ở 120 DPI, vector 3072 chiều. Visual-only đạt Recall@1 4/10, Recall@5 9/10, MRR@10 0.6111. API batch mất 7.246 giây cho trang và 1.883 giây cho query; đây không phải latency từng query.

Index 14 vectors vào collection riêng `visual_pages_gemini_embedding_2_frt_pilot_main`; Qdrant khớp ranking cosine offline 10/10, cùng Recall@1 4/10, Recall@5 9/10, MRR@10 0.6111. Qdrant-only p50 6.942 ms, p95 8.095 ms; không tính Gemini query embedding. Metrics tại `eval/reports/visual_embedding_pilot/frt_gemini_embedding_2_20261210/summary.json` và `eval/reports/visual_embedding_pilot/frt_qdrant_index_eval_20261210.json`. Collection chỉ phục vụ pilot, chưa nối vào API.

**FRT dense baseline bằng pipeline Hyena:** Sau khi người dùng chấp thuận gửi tài liệu tới LlamaParse/OpenAI, chạy pipeline hiện tại trên cùng PDF và lưu riêng vào ba collection `eval_frt_9f1aa2646e68_{text,table,image}`. Pipeline tạo 31 text, 36 table và 12 image-caption chunks (79 tổng); indexing mất 103.525 giây. Dense retrieval dùng phân bổ top 10 là 3 text, 5 table, 2 image cùng heuristic reranker. Trên cùng 10 câu, dense đạt Recall@1 6/10, Recall@5 10/10, MRR@10 0.7583. Query p50 372.482 ms, p95 527.764 ms; gồm OpenAI query embedding, Qdrant và heuristic reranking, không gồm generation. LlamaParse phát cảnh báo `extract_tables` không được dùng; parser vẫn trả nội dung để `TableProcessor` tạo 36 chunks. Qdrant client cũng cảnh báo phiên bản 1.18 so với server 1.12; các thao tác eval hoàn tất nhưng latency cần được xem là phép đo trong môi trường này.

**FRT dense + visual RRF holdout:** Ghép page ranking dense với Gemini visual bằng weighted RRF (`k=60`, visual weight 0.5 đã cố định từ pilot FPT, không tune trên FRT). Fusion đạt Recall@1 7/10, Recall@5 10/10, MRR@10 0.8167; so với dense, tăng 1 hit@1 và MRR 0.0583, Recall@5 giữ nguyên. Visual-only là 4/10, 9/10, MRR 0.6111. Đây là holdout 10 câu trên một báo cáo, kết quả định hướng, chưa đủ chứng minh lợi ích tổng quát. Báo cáo dense và fusion lần lượt tại `eval/reports/visual_embedding_pilot/frt_dense_baseline_20261210.json` và `eval/reports/visual_embedding_pilot/frt_fusion_eval_20261210.json`. Dense chunks nằm trong collection eval riêng, không ghi vào collection production; fusion hiện chỉ tính ở eval, chưa tích hợp API.

**FRT hybrid baseline và hybrid + visual:** Tạo sparse sidecar riêng cho 79 eval chunks. Hybrid dense+sparse với cùng phân bổ/reranker đạt Recall@1 8/10, Recall@5 10/10, MRR@10 0.8700; p50 518.069 ms, p95 1,208.724 ms (query embedding + dense/sparse Qdrant + heuristic, không generation). Fusion hybrid + visual RRF (`k=60`, weight 0.5 cố định) đạt 7/10, 10/10, MRR@10 0.7867: Recall@5 giữ nguyên nhưng giảm 1 hit@1 và MRR 0.0833 so với hybrid. Như vậy trên bộ FRT, visual giúp dense-only khi fusion nhưng làm giảm thứ hạng khi gắn vào hybrid. Không tích hợp nhánh hybrid + visual theo kết quả hiện tại; mẫu chỉ 10 câu, cần xác nhận trên holdout lớn hơn. Reports ở `eval/reports/visual_embedding_pilot/frt_hybrid_baseline_20261210.json` và `eval/reports/visual_embedding_pilot/frt_hybrid_visual_fusion_eval_20261210.json`.

**Tổng hợp visual RRF qua ba tài liệu (weight 0.5):** Dense + visual cải thiện MRR trên FPT (0.7833 → 0.8104), VCBS (0.5417 → 0.7188) và FRT (0.7583 → 0.8167). Recall@5 tăng 1/25 câu trên FPT; giữ nguyên 8/8 VCBS và 10/10 FRT. Với hybrid + visual ở cùng weight, MRR giảm nhẹ trên FPT (0.7567 → 0.7498) và FRT (0.8700 → 0.7867), tăng trên VCBS (0.5104 → 0.7500); Recall@5 giữ nguyên ở cả ba. Các bộ có 25, 8 và 10 câu, một số câu chia sẻ cùng trang bằng chứng. Đây là dấu hiệu ranking có thể tốt hơn khi thêm visual vào dense-only, chưa phải xác nhận tổng quát; chưa tích hợp visual RRF vào API.

**VNM dense/hybrid holdout (2026-12-11):** Tạo `eval/test_sets/vnm_annual_report_visual_qa_reviewed_10.jsonl`, gồm 10 câu đã đối chiếu với infographic/bảng ở trang PDF 15, 39 và 40 của `Docs/vinamilk-ar-eng-full-layout-interactive.pdf`. Năm câu cùng nhắm trang 15, ba câu nhắm trang 39, hai câu nhắm trang 40; vì vậy đây là 10 truy vấn nhưng chỉ có 3 trang evidence độc nhất, chưa phải holdout rộng.

Chạy ingestion và dense retrieval bằng pipeline Hyena vào các collection cô lập `eval_vnm_4313d34c5d21_{text,table,image}`. Parser tạo 145 text, 72 table và 19 image-caption chunks (236 tổng); indexing mất 640.711 giây. Dense với phân bổ 3 text/5 table/2 image và heuristic reranker đạt page Recall@1 3/10, Recall@5 7/10, MRR@10 0.4643; query p50 406.155 ms, p95 650.871 ms (OpenAI query embedding + Qdrant + reranker, không generation). Sparse sidecar index đủ 236 chunks. Hybrid dense+sparse cùng phân bổ đạt 1/10, 4/10, MRR@10 0.2177; p50 450.194 ms, p95 1,456.445 ms. Trên holdout nhỏ này hybrid kém dense; chưa có cơ sở bật thay đổi retrieval cho ứng dụng. Reports tại `eval/reports/visual_embedding_pilot/vnm_dense_baseline_20261211.json` và `eval/reports/visual_embedding_pilot/vnm_hybrid_baseline_20261211.json`.

Sau hai phản hồi `429 Too Many Requests`, runner được đổi sang embed query trước, checkpoint từng batch và nghỉ 5 giây giữa batch. Tiếp tục từ checkpoint đã có 90/97 page vectors và hoàn tất embedding cho 97 trang cùng 10 query bằng Gemini Embedding 2 (3072 chiều). Do hai lần đầu dừng trước khi xuất summary, thời gian API tổng không còn đo được; batch cuối gồm 7 trang mất 6.848 giây. Visual-only đạt page Recall@1 7/10, Recall@5 9/10, MRR@10 0.7976.

Với visual weight 0.5 cố định từ pilot FPT (`k=60`, không tune trên VNM), dense + visual RRF đạt 5/10, 8/10, MRR@10 0.6576; so với dense, tăng 2 hit@1, 1 hit@5 và MRR 0.1933. Hybrid + visual đạt 5/10, 8/10, MRR 0.6150; so với hybrid, tăng 4 hit@1, 4 hit@5 và MRR 0.3973. Hai fusion đều thấp hơn visual-only theo MRR và hit@1. Chênh lệch lớn cần được diễn giải thận trọng vì 10 query cùng trỏ về chỉ 3 trang evidence độc nhất; visual retrieval có thể đang hưởng lợi từ các đặc trưng bố cục lớn trên các trang mục tiêu.

**VNM expanded holdout (25 câu, 2026-12-11):** Mở rộng thành `eval/test_sets/vnm_annual_report_visual_qa_reviewed_25.jsonl`, giữ 10 câu ban đầu và thêm câu đã rà trên infographic ở trang 30–31, 38, 45–47. Có 9 trang evidence đích; 5/25 câu trỏ tới trang 15, các câu còn lại được phân bố giữa 8 trang khác. Bộ 25 câu này thay thế holdout 10 câu cho so sánh tiếp theo, nhưng vẫn chỉ đại diện một báo cáo và có cụm truy vấn chung evidence.

Khi review, phát hiện con số tăng doanh thu hợp nhất không thống nhất: trang PDF 2 ghi +2,2%, còn infographic kết quả Board of Directors ở trang 31 ghi +2,3%. Câu `vnm_visual_014` giới hạn rõ câu hỏi vào trang 31 và chỉ gắn page 31 làm evidence, không gộp hai nhãn mâu thuẫn.

Chạy dense và hybrid trên cùng 236 chunks/collection eval đã index, không parse lại PDF. Dense đạt Recall@1 4/25 (16%), Recall@5 13/25 (52%), MRR@10 0.3128; p50 425.950 ms, p95 635.281 ms. Hybrid đạt 1/25 (4%), 6/25 (24%), MRR@10 0.1394; p50 426.067 ms, p95 623.237 ms. Cả hai latency gồm OpenAI query embedding, Qdrant và heuristic reranker, không generation. Trên bộ mở rộng này, hybrid tiếp tục thấp hơn dense về retrieval quality.

Tái sử dụng 97 page vectors đã tạo và embed 25 text queries (3072 chiều). Visual-only đạt Recall@1 16/25 (64%), Recall@5 24/25 (96%), MRR@10 0.7790; query embedding batches mất 6.561 giây, không phải latency từng query. Page-level weighted RRF (`k=60`, visual weight 0.5 cố định từ FPT, không tune trên VNM) cho dense + visual đạt 11/25 (44%), 16/25 (64%), MRR 0.5685; so với dense là +7 hit@1, +3 hit@5, +0.2558 MRR. Hybrid + visual đạt 11/25 (44%), 15/25 (60%), MRR 0.5277; so với hybrid là +10 hit@1, +9 hit@5, +0.3883 MRR. Hai fusion cải thiện baseline tương ứng nhưng vẫn thấp hơn visual-only trên bộ này.

Đưa 97 page vectors vào collection eval riêng `visual_pages_gemini_embedding_2_vnm_pilot_main`; Qdrant khớp ranking offline 25/25 và giữ nguyên metrics. Qdrant-only p50 7.331 ms, p95 10.464 ms; không gồm Gemini query embedding. Reports cho expanded run: `vnm_dense_baseline_25_20261211.json`, `vnm_hybrid_baseline_25_20261211.json`, `vnm_annual_report_gemini_embedding_2_25_20261211/summary.json`, `vnm_dense_visual_fusion_eval_25_20261211.json`, `vnm_hybrid_visual_fusion_eval_25_20261211.json` và `vnm_qdrant_index_eval_25_20261211.json` trong `eval/reports/visual_embedding_pilot/`. Cảnh báo môi trường: LlamaParse client bỏ qua `extract_tables`; Qdrant client 1.18 lệch server 1.12. Các thao tác hoàn tất trên collection eval, không sửa collection production hay nối retrieval vào API.

**FPT Yuanta 2025-09 holdout (12 câu, 2026-12-11):** Tạo `eval/test_sets/fpt_sep_20250903_visual_qa_reviewed_12.jsonl` với evidence đã đối chiếu trên 8 trang của `Docs/20250903-FPT-update-VN.pdf`. Pipeline Hyena tạo 25 text, 19 table và 6 image-caption chunks (50 tổng); indexing mất 89.295 giây vào các collection eval theo hash `94ac82d8cc4f`. Dense đạt Recall@1 8/12, Recall@5 10/12, MRR@10 0.7361; p50/p95 query latency 386.292/514.853 ms. Hybrid đạt 3/12, 10/12, MRR 0.4653; p50/p95 455.542/941.090 ms.

Gemini visual-only trên 12 trang đạt Recall@1 6/12, Recall@5 12/12, MRR 0.6875. Dense + visual RRF (`k=60`, weight 0.5 cố định) đạt 9/12, 10/12, MRR 0.8194; so với dense là +1 hit@1, Recall@5 giữ nguyên, MRR +0.0833. Hybrid + visual đạt 5/12, 11/12, MRR 0.6306; so với hybrid tăng 2 hit@1, 1 hit@5, MRR +0.1653. Visual vectors được index vào collection tách biệt `visual_pages_gemini_embedding_2_fpt_sep_pilot_main`; Qdrant khớp cosine ranking offline 12/12. Qdrant-only p50/p95 51.388/55.589 ms khi chạy lặp, chưa gồm embedding query. Reports tại `eval/reports/visual_embedding_pilot/fpt_sep_dense_baseline_12_20261211.json`, `fpt_sep_hybrid_baseline_12_20261211.json`, `fpt_sep_gemini_embedding_2_20261211/summary.json`, `fpt_sep_dense_visual_fusion_eval_12_20261211.json`, `fpt_sep_hybrid_visual_fusion_eval_12_20261211.json` và `fpt_sep_qdrant_index_eval_12_retry_20261211.json`. Kết quả thuộc một report nhỏ, chưa tích hợp API.

**Tổng hợp page-level visual RRF qua năm PDF holdout (bốn issuer):** MRR dense + visual tăng trên FPT gốc (0.7833 → 0.8104), VCBS (0.5417 → 0.7188), FRT (0.7583 → 0.8167), VNM mở rộng (0.3128 → 0.5685) và FPT Yuanta 2025-09 (0.7361 → 0.8194). Hit@5 tăng trên FPT gốc (+1/25) và VNM (+3/25); giữ nguyên VCBS, FRT và FPT Yuanta. Với hybrid + visual, MRR giảm trên FPT gốc (0.7567 → 0.7498) và FRT (0.8700 → 0.7867), tăng trên VCBS (0.5104 → 0.7500), VNM (0.1394 → 0.5277) và FPT Yuanta (0.4653 → 0.6306). Hybrid hit@5 tăng trên VNM (+9/25) và FPT Yuanta (+1/12), các tập khác giữ nguyên. Số câu mỗi PDF là 8–25; evidence page có lặp trong một số bộ. Dense + visual có tín hiệu nhất quán về MRR trên các bộ đã thử, nhưng đây vẫn là offline evaluation nhỏ, không đại diện chắc chắn cho query distribution thực tế. Chưa tích hợp API.

**VCB Q4 2025 independent holdout (10 câu, 2026-12-11):** Tạo `eval/test_sets/vcb_2025_q4_financial_qa_reviewed_10.jsonl` với câu hỏi về bảng báo cáo tài chính trên 6 trang evidence (PDF pages 4, 5, 7, 8, 9, 10). Ground truth và đơn vị được đối chiếu trực tiếp trên ảnh trang; câu về cho vay phân biệt giá trị sau dự phòng với dư nợ gộp. Đây là issuer mới nhưng kiểm tra truy xuất bảng/số liệu trên PDF scan, không phải chart retrieval. PDF có 71 trang, 18.6 MB; 10 trang đầu không có embedded text theo PyMuPDF.

Chạy pipeline ingestion Hyena trong container trên collection eval riêng `eval_vcb_1f71919eae46_*`: 118 text, 96 table, 0 image chunks (214 tổng), indexing 296.249 giây. Sáu trang evidence đều xuất hiện trong stored table metadata với số trang PDF tương ứng. Dense đạt Recall@1/5 0/10, MRR@10 0.0000; p50/p95 440.780/1,198.933 ms. Hybrid dense+sparse đạt 1/10, 5/10, MRR 0.1933; p50/p95 554.504/2,094.064 ms. Latency gồm OpenAI query embedding, Qdrant và heuristic reranking, không có generation.

Gemini Embedding 2 visual-only trên 71 trang đạt Recall@1/5 0/10, MRR@10 0.2010. Batch API mất 73.876 giây cho trang và 2.669 giây cho query, không phải latency từng truy vấn. Dense + visual RRF (`k=60`, visual weight 0.5 cố định) đạt 0/10, 0/10, MRR 0.0493; hybrid + visual đạt 1/10, 5/10, MRR 0.2426. Qdrant index riêng `visual_pages_gemini_embedding_2_vcb_q4_2025_eval` khớp ranking offline 10/10; Qdrant-only p50/p95 13.090/31.292 ms, chưa gồm query embedding. Kết quả cho thấy sparse cải thiện dense baseline, fusion chỉ nhích MRR của hybrid; chất lượng vẫn thấp và chưa đủ để kết luận tổng quát từ 10 câu. Reports nằm trong `eval/reports/visual_embedding_pilot/vcb_2025_q4_*_20261211.json` và thư mục Gemini tương ứng. Không training/fine-tuning, không tích hợp production.

**Candidate depth trên VCB:** Bổ sung `--dense-report` cho `eval/scripts/run_candidate_depth_eval.py` để evaluator trỏ vào collection eval riêng và xác thực doc ID, tránh đọc nhầm collection production. Với table sparse weight mặc định 1×, dense 1× đạt table-evidence Recall@5/10 0/10, MRR 0.0000; hybrid 1× đạt 3/10, 5/10, MRR 0.1867; hybrid 2×/3× đạt 2/10, 2/10, MRR 0.1333. Latency retrieval-only (dùng chung query embeddings đã tính trước) trung bình 64.710, 86.670 và 105.440 ms tương ứng. Mở rộng candidate pool không giúp khi giữ weight mặc định. Các metric ở đây đối chiếu page, type `table` và số đáp án cụ thể, khác với page-level baseline phía trên. Top-10 trang của hybrid + visual fusion chứa evidence page cho 6/10 câu; bốn trường hợp thiếu candidate không thể được sửa bằng reranking nếu vẫn giữ K=10.

**Rà nguyên nhân retrieval:** Các giá trị ground truth vẫn có trong table chunks và metadata trang đúng; parser không làm mất đáp án. Một bảng 37 dòng trên trang 4 đang được lưu thành một chunk. Pilot tách mọi bảng thành nhóm 8 dòng tạo 149 chunks thay vì 96: dense đạt table-evidence Recall@5/10 2/10, hybrid đạt 3/10 và 3/10 (whole-table hybrid là 3/10 và 5/10), nên chưa đủ căn cứ đưa row chunking lên pipeline. Với câu về cho vay khách hàng, lexical-only xếp trang evidence 4 ở hạng 2, nhưng hybrid RRF top-5 table candidates bỏ trang đó trước heuristic rerank; đây là bằng chứng lỗi nằm ở candidate fusion/truncation chứ không ở OCR. Mở rộng candidate limits 2×/3× cũng chưa cải thiện output Top-10.

Heuristic từng tính ngày `31/12/2025` và năm `2025` như các số cần khớp với evidence. Thêm hàm loại ngày/năm khỏi numeric hints (và bổ sung các intent tài chính tiếng Việt) tăng MRR hybrid 1× từ 0.1867 lên 0.2033; Recall@5/10 giữ nguyên 3/10 và 5/10, một câu chuyển evidence từ hạng 3 lên hạng 2. Đây là gain nhỏ, chưa giải quyết các trang bị candidate generation bỏ sót.

**Table sparse-weight ablation:** Thêm tham số tùy chọn `table_sparse_weight` vào `MultiCollectionRetriever.retrieve`/Qdrant hybrid RRF, `--table-sparse-weight` vào candidate-depth evaluator và trường tùy chọn cùng tên vào API `QueryRequest`; mặc định hiện tại vẫn là 1.0. Trên VCB 10 câu, giữ nguyên depth 1×, tăng trọng số sparse cho riêng collection bảng lên 2.0 đạt exact table-evidence Recall@5/10 6/10, 8/10 và MRR 0.2767; weight 4.0 đạt 7/10, 8/10 và MRR 0.3450. So với weight 1.0 (3/10, 5/10, 0.2033), weight 4.0 tăng +4 hit@5 và +3 hit@10. Retrieval-only average latency gần như giữ nguyên: 24.14 ms so với 23.89 ms, không gồm query embedding. Kiểm tra không hồi quy trên FRT visual holdout 10 câu: hybrid Recall@5/10 giữ 9/10, MRR tăng 0.8000→0.8500. Hai bộ đều nhỏ nên chưa đổi mặc định production; có thể thử rõ ràng qua `/api/v1/query/similar` hoặc `/api/v1/query/` bằng `search_mode="hybrid"` và `table_sparse_weight=4.0`.

**Kiểm tra ngoài mẫu cho table sparse weight trên báo cáo VCBS về FPT (100 câu, 39 câu answerable yêu cầu table evidence):** Dùng cùng document ID đã index, cùng benchmark, cùng evaluator/depth 1×; chỉ đổi trọng số sparse cho collection bảng. Trên 39 câu table-evidence, weight 1 đạt Recall@5 26/39, Recall@10 39/39, MRR 0.2531 và latency retrieval trung bình 132.17 ms. Weight 2 đạt 20/39, 38/39, 0.2305 và 140.25 ms; weight 4 đạt 18/39, 38/39, 0.2213 và 140.56 ms. Trên toàn bộ câu answerable, weight 1 cũng nhỉnh hơn weight 2/4: Recall@5 0.5275/0.4615/0.4396, Recall@10 0.8462/0.8352/0.8352, MRR 0.2819/0.2756/0.2698. Vì vậy weight 2/4 không tổng quát hóa từ VCB/FRT sang báo cáo này; giữ mặc định 1.0 và không bật weight 4 tự động. Reports: `eval/reports/candidate_depth_vcbs_table_weight1/`, `...weight2/`, `...weight4/` (các file báo cáo đầy đủ bên trong là runtime artifacts). Holdout này là báo cáo VCBS về FPT, nên xác nhận trên nguồn tài liệu khác nhưng không phải issuer mới. Phân tích candidate cho một failure đại diện được ghi ở dưới; kết quả không ủng hộ tune trọng số sparse toàn cục cao hơn 1.

**Kiểm tra đường chạy của frontend/API:** `QueryRequest.search_mode` mặc định là `dense`; `frontend/js/api.js` chỉ gửi question, top_k và filter company/year/quarter, không gửi `search_mode` hay `table_sparse_weight`. Vì vậy giao diện hiện tại không kích hoạt hybrid retrieval hay các ablation sparse-weight vừa đo. Backend container đã chạy từ 2026-12-10 và Compose không bật auto-reload, nên process API chưa nạp các thay đổi source mới. Sau khi restart riêng backend, health trả 200 và `/api/v1/query/similar` trả 10 kết quả cho câu kiểm tra trên document ID VCBS đã index. Với hybrid weight 1, bảng trang 9 xuất hiện ở hạng 4–5; weight 4 đẩy bảng trang 9 khỏi top 8, phù hợp với xu hướng benchmark. Không đổi frontend/default vì benchmark chưa ủng hộ một weight thống nhất.

**Phân rã candidate cho `vcbs_auto_100`:** Câu hỏi “LNST dự phóng mảng Viễn thông năm 2026F là bao nhiêu?” cần bằng chứng bảng trang 9. Raw dense table retrieval xếp bảng trang 9 hạng 1; raw sparse xếp các bảng trang 9 ở hạng 6–8. RRF weight 1 đưa candidate trang 9 vào table top-5; weight 4 thay bằng các bảng ở trang 8, 2, 10, 5 và 1. Vì vậy lỗi của weight 4 xuất hiện ngay ở candidate fusion/truncation trước heuristic rerank; tăng trọng số sparse không thể sửa bằng bước rerank phía sau.

**Context cho table title và kiểm tra generation:** API default (dense, như frontend đang gửi) đã truy xuất 5 nguồn cho cùng câu hỏi nhưng model abstain, dù table chunk có giá trị `4,199`. Tên bảng “Định giá Mảng Viễn thông bằng FCFF” nằm trong metadata `table_title`, còn `ContextBuilder` chỉ đưa nội dung table vào prompt; model không có ngữ cảnh để gắn số với mảng Viễn thông. Cập nhật `ContextBuilder` để thêm table title vào context; focused test `test_build_includes_table_title` pass. Sau restart backend, chạy lại cùng `/api/v1/query/` với cache tắt và document filter: model trả “4,199 tỷ VNĐ” và trích `[Source #1]`. Trên 10 câu table QA với company filter khớp metadata `VCBS`, deterministic judge pass 8/10; answer correctness 0.80, faithfulness 0.90, citation/page accuracy 0.90, latency trung bình 4,249.76 ms. Hai câu còn sai số; câu thứ ba của lượt trước được chấp nhận sau khi bổ sung trang 8 làm evidence thay thế có cùng giá trị. Report: `eval/reports/context_title_generation_10/runs_company_filter/generation_20261211_152524/`. Đây là post-change sample, không có baseline cùng 10 câu trước sửa nên chưa kết luận mức tăng do title. Citation metric chỉ kiểm tra có citation và ít nhất một nguồn đúng trang/loại, chưa xác minh citation cụ thể có hỗ trợ con số.

**Generation eval trên bảng VCBS sau sửa parser/context (2026-12-11):** Tạo lại document trong collection eval cô lập bằng ingestion mới (`eval_vcbs_table_reconcile_4835cb88_*`; 20 text, 26 table, 12 image chunks). Sửa parser để chỉ gán lại nhãn hàng khi dãy số của Markdown khớp duy nhất một hàng native PDF; điều này khôi phục nhãn Nhật/Mỹ trên trang 8. Trên 39 câu có table evidence, hybrid 1× sau sửa đạt Recall@5 38/39, Recall@10 39/39, MRR 0.5414; lượt trước sửa đạt 37/39, 39/39, MRR 0.3639. Câu Nhật Bản chuyển target rank 4→1; `vcbs_table_012` 4→3; `vcbs_table_001` giảm 2→3. Đây là retrieval metrics trên cùng benchmark, không phải accuracy của generation.

Chạy generation deterministic trên 10 câu table QA với cùng collection, hybrid weight 1, top_k 10 và heuristic reranker. Markdown baseline pass 9/10 ở hai lượt (answer correctness 0.90, faithfulness/citation presence 1.00; latency trung bình 5.07/4.97 giây). Thêm hướng dẫn prompt về kỳ báo cáo vẫn 9/10. Prototype render mỗi hàng thành các cặp header–value tạm đạt 10/10 một lượt, nhưng audit thủ công phát hiện deterministic judge cho pass dù câu `vcbs_table_015` mở đầu với 1,065 (Q4.2025) rồi mới nêu 3,593 (lũy kế 2025). Khi chạy lại có thêm hướng dẫn prompt, kết quả về 9/10 và câu đó chỉ trả 1,065; ba lần chạy riêng câu này cho kết quả khác nhau (một câu trả cả hai số nhưng mở đầu bằng số quý sai, hai câu trả 3,593). Vì vậy 10/10 là false positive của judge cộng với biến thiên generation, chưa chứng minh thay đổi có tác dụng ổn định. Đã gỡ thử nghiệm prompt/context formatter khỏi source. Câu còn lỗi vẫn tìm được đúng hàng, hai kỳ và đúng page; vấn đề là chọn period và diễn đạt đầu ra, không phải retrieval. Reports: `eval/reports/table_reconcile_vcbs/generation/generation_20261211_154858/`, `.../generation_20261211_155118/`, `.../generation_20261211_155338/`, `.../generation_20261211_155550/`, `.../generation_20261211_155744/`. Judge hiện chỉ kiểm tra expected number xuất hiện ở đâu đó trong câu trả lời; cần human review/metric không chấp nhận câu có giá trị kỳ sai trước khi tuyên bố numerical accuracy. Thử nghiệm trích xuất cell theo row label + column header + value đã được triển khai; kết quả và giới hạn được ghi ở mục “Cập nhật thực nghiệm” cuối kế hoạch.

**Filter, image-intent và parser failure:** Tập nguồn `vcbs_2025_qa_100.jsonl` ghi company `VCB`, trong khi các chunks của document được index là `VCBS`. API `/query/similar` với cả `company=VCB` và đúng `doc_id` trả 0 kết quả; đổi company thành `VCBS` trả 10. Vì file gốc không cho ghi, tạo bản review `eval/test_sets/vcbs_2025_qa_100_metadata_reviewed.jsonl` với 100 company values sửa sang `VCBS`; câu `vcbs_table_015` được gán thêm page 8 sau khi xác nhận cùng dòng doanh thu Châu Âu có trên page 3 và 8.

Nhật ký cho câu hỏi Nhật Bản cho thấy analyzer chỉ cần text/table nhưng `_question_has_image_keywords` vẫn kích hoạt lazy image vì từ chung “thị trường”; backend mô tả 2 ảnh rồi truy vấn lại. Thu hẹp trigger về từ rõ ràng chỉ ảnh/biểu đồ và loại image candidates khỏi context trước top-K khi query không cần ảnh; 3 focused tests pass. Query chạy lại sau lọc ảnh không còn trả image sources, nhưng vẫn nhầm 8,163 với 15,452. So ảnh PDF page 8 với table chunk: PDF ghi Nhật 12,325/15,452 và Mỹ 7,751/8,163, còn chunk trích xuất làm mất nhãn hàng Nhật và gắn “Nhật” cho hàng có 7,751/8,163. Đây là lỗi chất lượng parse bảng, không phải thiếu giá trị trong PDF. Câu hỏi doanh thu tổng Q4 cũng trả nhầm 13,525 dù table page 2 có giá trị đúng 17,651 trong sources; model trích một text source khác, cho thấy còn lỗi chọn evidence/citation. Lượt đánh giá 10 câu trước thay đổi image-context có 2 sai số; hai query được kiểm tra lại sau thay đổi vẫn sai. Không thay sparse weight để xử lý lỗi parse hoặc nhầm hàng. Bước kỹ thuật kế tiếp là sửa/đánh giá table extraction và kiểm tra lại context trên PDF gốc trước khi mở rộng benchmark.

**VCB GPT-4o-mini reranker, high detail:** Trên top-10 từ hybrid + visual RRF, candidate Recall@10 là 6/10. Reranking cải thiện hit@1 từ 1/10 lên 2/10, hit@5 từ 5/10 lên 6/10, MRR@10 từ 0.2426 lên 0.3333 (+0.0907). Bốn câu thiếu evidence trong candidate set nên không thể được sửa bằng đổi thứ hạng. API p50/p95 9.646/11.886 giây mỗi query; usage 3,685,646 input và 800 output tokens; estimated cost $0.553327 tổng (~$0.0553/query). Report: `eval/reports/visual_embedding_pilot/vcb_2025_q4_gpt4o_mini_multimodal_reranker_high_10_20261211.json`. Đây là đánh giá retrieval/ranking, không phải answer accuracy/citation evaluation.

**VCB ablation image detail thấp:** Giữ nguyên query, top-10 candidate và prompt, chỉ đổi `high` thành `low`. Low-detail đạt hit@1 0/10, hit@5 4/10, MRR@10 0.1893, thấp hơn base hybrid+visual (1/10, 5/10, 0.2426) và high-detail (2/10, 6/10, 0.3333). p50/p95 6.696/16.403 giây; usage 285,446 input và 800 output tokens; estimated cost $0.043297 (~92.2% thấp hơn high-detail). p50 thấp hơn nhưng p95 cao hơn high-detail, nên không kết luận low-detail luôn nhanh hơn. Report: `eval/reports/visual_embedding_pilot/vcb_2025_q4_gpt4o_mini_multimodal_reranker_low_10_20261211.json`. Trên bộ scan này low-detail tiết kiệm token/chi phí nhưng giảm chất lượng ranking.

**Candidate recall theo K trên hybrid + visual RRF, đo local từ ranking đã lưu:** Top-5 5/10, Top-10 6/10, Top-15 7/10, Top-20 7/10, Top-30 8/10. K lớn hơn giúp bao phủ thêm evidence, nhưng chưa rerank K>10; các số này chỉ là candidate coverage, chưa chứng minh chất lượng xếp hạng hay tính hiệu quả chi phí ở K cao.

**VCB reranker K=20 high-detail:** Candidate Recall@20 tăng 6/10→7/10, nhưng reranked hit@1/5 và MRR giữ nguyên như K=10: 2/10, 6/10, 0.3333. p50/p95 tăng lên 16.036/27.208 giây; usage 7,369,946 input và 1,500 output tokens; estimated cost $1.106392. K=20 chưa biện minh được chi phí tăng gấp đôi so với K=10 trên tập này. Report: `eval/reports/visual_embedding_pilot/vcb_2025_q4_gpt4o_mini_multimodal_reranker_high_20_20261211.json`.

#### 2C. Multimodal reranking

- [x] Pilot reranker đa phương thức nhận query text và ảnh trang tài liệu trên VNM, FRT, FPT Yuanta và VCB holdout.
- [ ] Chọn Top-K evidence và context budget trên validation set.
- [x] Đo page Recall@1/5, MRR@10, API latency và ước lượng token cost trong pilot.
- [ ] Đo nDCG@10, answer/citation accuracy, index size và GPU/CPU memory trên validation set độc lập.

**GPT-4o mini page reranking pilot (2026-12-11):** Dùng top 10 trang từ dense + visual RRF làm candidate set, gửi query text cùng 10 ảnh trang cho `gpt-4o-mini` (image detail `high`), yêu cầu model chấm mức evidence cho từng page ID. Trên VNM 25 câu, Candidate Recall@10 là 25/25. Rerank đạt hit@1 17/25 (68%), hit@5 23/25 (92%), MRR@10 0.7787; base candidate order là 11/25, 16/25 và MRR 0.5685. Visual-only trên cùng 25 query đạt 16/25, 24/25, MRR 0.7790. Reranker tăng hit@1 và MRR so với base order, nhưng mất một hit@5 so với visual-only.

Để kiểm tra chuyển giao tài liệu, chạy cùng model/prompt/K/detail trên FRT 10 câu đã review. Top-10 candidate recall 10/10; base ranking đạt hit@1 7/10, hit@5 10/10, MRR 0.8167; sau rerank là 8/10, 10/10, MRR 0.8667. MRR tăng 0.05 và có thêm một hit@1; hit@5 không đổi. Độ trễ p50 6.710 giây, p95 12.901 giây; usage 3,685,674 input và 800 output tokens, chi phí ước lượng $0.5533 (~$0.0553/query). Report: `eval/reports/visual_embedding_pilot/frt_gpt4o_mini_multimodal_reranker_eval_10_20261211.json`. VNM và FRT cùng cải thiện hit@1/MRR với prompt cố định, nhưng FRT chỉ có 10 câu và hit@5 đã bão hòa trước rerank.

Trên FPT Yuanta 12 câu, top-10 candidate recall 12/12; cả base dense+visual RRF và high-detail rerank đều đạt hit@1 9/12, hit@5 10/12, MRR 0.8194 — không có gain chất lượng để bù latency/cost. p50/p95 là 6.015/7.670 giây; usage 4,422,807 input và 960 output tokens; estimated cost $0.6640 (~$0.0553/query). Report tại `eval/reports/visual_embedding_pilot/fpt_sep_gpt4o_mini_multimodal_reranker_high_12_20261211.json`.

Với VNM, độ trễ OpenAI call p50 9.961 giây, p95 12.261 giây mỗi query, gồm upload ảnh và model response. API usage report ghi 9,214,121 input tokens và 2,000 output tokens cho 25 query; theo mức giá GPT-4o mini tiêu chuẩn được kiểm tra ngày 2026-12-11, ước lượng chi phí là $1.3833 tổng (~$0.0553/query). Đây là ước lượng từ token usage, không phải billing record; một API response ở lần thử đầu bị loại vì trả page IDs sai và không nằm trong usage report, nên số thực tính có thể cao hơn một ít. Report: `eval/reports/visual_embedding_pilot/vnm_gpt4o_mini_multimodal_reranker_eval_25_20261211.json`. Model có hỗ trợ image input và structured JSON output theo [model documentation](https://developers.openai.com/api/docs/models/gpt-4o-mini); mức giá tham chiếu trong [pricing page](https://developers.openai.com/api/docs/pricing/).

**Ablation image detail thấp:** Giữ nguyên top-10 candidate và prompt, chỉ đổi ảnh từ `high` sang `low`. Trên VNM, low đạt hit@1 13/25, hit@5 25/25, MRR 0.6913; p50 6.207 giây, p95 8.042 giây, cost ước lượng $0.1082 cho 25 query. So với high, giảm 12.9× input token usage và khoảng 92% estimated cost, nhưng thấp hơn về hit@1/MRR. Trên FRT, low đạt 4/10, 10/10, MRR 0.6250; p50 6.005 giây, p95 6.703 giây, cost $0.0433/10 query. So với base FRT giảm hit@1 từ 7/10 xuống 4/10 và MRR từ 0.8167 xuống 0.6250; high trước đó tăng lên 8/10 và MRR 0.8667. Low-detail tiết kiệm chi phí nhưng chất lượng ranking khác nhau theo tài liệu; chưa chọn làm cấu hình chung. Reports: `vnm_gpt4o_mini_multimodal_reranker_low_detail_eval_25_20261211.json` và `frt_gpt4o_mini_multimodal_reranker_low_detail_eval_10_20261211.json`.

Trên FPT Yuanta, low đạt hit@1 8/12, hit@5 11/12, MRR 0.7917; high giữ nguyên base ở 9/12, 10/12, MRR 0.8194. Low-detail giảm p50/p95 từ 6.015/7.670 xuống 3.717/4.292 giây và estimated cost từ $0.6640 xuống $0.0520 cho 12 câu, nhưng MRR giảm 0.0278 và hit@1 giảm một câu. Report: `fpt_sep_gpt4o_mini_multimodal_reranker_low_detail_12_20261211.json`. Trên tập riêng này, latency/cost giảm rõ nhưng không có bằng chứng chất lượng tốt hơn high-detail.

Kết quả reranker là phép đo offline trên VNM/FRT/FPT Yuanta và VCB, không tích hợp production. Candidate K=10 bao phủ toàn bộ evidence ở VNM/FRT/FPT Yuanta nhưng chỉ 6/10 câu VCB; high-detail cải thiện VNM/FRT/VCB hit@1 hoặc MRR, không đổi FPT Yuanta. Trên VCB, K=20 tăng candidate recall thêm một câu nhưng không cải thiện reranked metrics so với K=10, đồng thời tăng gấp đôi token/cost. Low-detail giảm chi phí nhưng chất lượng thay đổi theo tài liệu; trên VCB p50 thấp hơn nhưng p95 cao hơn high-detail. p95 high-detail khoảng 7.7–27.2 giây/câu; low-detail khoảng 4.3–16.4 giây/câu. Chưa đo memory, answer accuracy hay citation quality; chưa có cơ sở chọn cấu hình reranker production.

**Rà lỗi theo câu:** Visual-only chỉ xếp một target page ra ngoài top 5 (`vnm_visual_003`, trang 15; rank 7). Dense bỏ sót cả ba câu về quy mô đàn/trang trại ở trang 38 và cả hai câu doanh thu trong nước ở trang 46; các câu mục tiêu trang 31 cũng thường nằm ngoài top 5. Dense + visual vẫn có evidence cho 25/25 câu trong top 10 nhưng chỉ 16/25 trong top 5. GPT-4o mini reranker đưa top-5 coverage lên 23/25 bằng cách sắp lại chính 10 candidates đó. Đây gợi ý lỗi chính ở thứ tự xếp hạng và khả năng đọc infographic qua caption/chunk, nhưng cần xác nhận trên holdout độc lập. Pilot gọi model có sẵn, không training/fine-tuning.

```mermaid
flowchart LR
    Q[Query] --> D[Dense search]
    Q --> S[Sparse search]
    Q --> V[Visual search]
    D --> R[RRF]
    S --> R
    V --> R
    R --> M[Multimodal reranker]
    M --> E[Top-K evidence]
```

**Deliverables:** hybrid retrieval service, visual index, reranking service và ablation report.

**Điều kiện hoàn thành:** Định lượng được đóng góp riêng của sparse, visual retrieval và reranking. Chỉ giữ cải tiến có lợi ích phù hợp với ngân sách latency/cost đã thống nhất sau Phase 1.

### Phase 3 — Document Parsing & Financial Reasoning

**Mục tiêu:** Tăng độ chính xác của bảng biểu và phép tính tài chính.

- [ ] Benchmark LlamaParse với PaddleOCR-VL và ít nhất một parser phù hợp khác trên cùng PDF tiếng Việt.
- [ ] Chấm table cell accuracy, dấu âm, dấu thập phân, đơn vị, tiêu đề cột và bảng nhiều trang.
- [ ] Lưu bảng đã chuẩn hóa vào DuckDB/PostgreSQL và giữ liên kết về ô hoặc vùng nguồn.
- [ ] Lưu metadata như công ty, kỳ báo cáo, báo cáo hợp nhất/riêng lẻ, đơn vị tiền tệ, trang, trạng thái kiểm toán/điều chỉnh nếu có.
- [ ] Tích hợp read-only SQL và calculator cho YoY, CAGR, biên lợi nhuận, tỷ trọng.
- [ ] Kiểm tra mẫu số bằng 0, dữ liệu thiếu, kỳ kế toán không tương thích và các đơn vị khác nhau trước khi tính.
- [ ] Trả về công thức, số liệu đầu vào và citations cùng kết quả.
- [ ] Không suy diễn số liệu còn thiếu; không dùng LLM tự tính thay cho công cụ nếu có thể tính xác định.

Ví dụ schema tối thiểu (thiết kế đề xuất, chưa phải schema hiện tại):

```text
financial_facts
  document_id, document_version, company_id
  fiscal_period, statement_type, metric_name
  value_decimal, currency, scale
  page_number, table_id, cell_reference, source_text
```

**Deliverables:** parser benchmark, structured data index, validated financial tools, numerical evaluation report.

**Điều kiện hoàn thành:** Chứng minh được khả năng truy xuất đúng số liệu, kiểm tra đơn vị và tính toán tái lập được. Giữ nguyên source evidence để audit.

### Phase 4 — Agentic RAG

**Mục tiêu:** Hỗ trợ câu hỏi nhiều bước, nhiều bảng và nhiều tài liệu mà single-shot RAG xử lý kém.

- [ ] Tạo planner/router phân biệt câu hỏi đơn giản và phức tạp.
- [ ] Định nghĩa tool schemas và typed outputs.
- [ ] Thêm query decomposition, multi-hop retrieval, evidence aggregation.
- [ ] Xây evidence verifier kiểm tra câu trả lời có đủ bằng chứng không.
- [ ] Giới hạn số vòng lặp, tool calls, token budget, timeout và chi phí.
- [ ] Giữ fast path cho câu hỏi đơn giản để không làm tăng latency không cần thiết.
- [ ] Ghi trace: query, retrieval results, tool inputs/outputs, evidence IDs, errors và cost; tránh log dữ liệu nhạy cảm không cần thiết.
- [ ] Thêm fallback và cơ chế trả lời không đủ bằng chứng.
- [ ] Chống prompt injection từ PDF và tool outputs; xem nội dung tài liệu là dữ liệu, không phải chỉ thị điều khiển agent.
- [ ] Kiểm tra tenant/document permissions ở từng tool, truy vấn và cache; SQL chỉ đọc, calculator giới hạn chức năng.

Agent tools dự kiến:

| Tool | Công dụng |
|---|---|
| `search_documents` | Tìm text, sparse và visual evidence |
| `read_page` | Đọc trang PDF hoặc vùng nguồn cụ thể |
| `query_financial_tables` | Truy vấn số liệu có cấu trúc theo schema cho phép |
| `calculate_metrics` | Tính toán chỉ số bằng hàm xác định |
| `verify_evidence` | Kiểm tra bằng chứng, kỳ báo cáo và đơn vị |

```mermaid
flowchart TD
    Q[Question] --> P[Planner]
    P -->|Simple| F[Single retrieval]
    P -->|Complex| T[Tool use and multi-hop retrieval]
    F --> V[Evidence check]
    T --> V
    V -->|Sufficient| A[Answer with citations]
    V -->|Insufficient and budget remains| T
    V -->|Budget exhausted| U[Partial answer or abstain]
```

**Deliverables:** bounded agent workflow, tool registry, tracing, safety tests, agent-vs-single-shot benchmark.

**Điều kiện hoàn thành:** Đánh giá được mức cải thiện trên nhóm multi-hop/numerical questions, tỷ lệ tool failure và chi phí tăng thêm. Không đưa agent lên toàn bộ query path nếu fast path hiệu quả hơn.

### Phase 5 — Interactive AI Application

**Mục tiêu:** Biến Hyena thành ứng dụng phân tích tài liệu tài chính hoàn chỉnh.

- [ ] Streaming answer và tool events.
- [ ] Render bảng và biểu đồ từ structured outputs đã kiểm chứng, không sinh số liệu giả.
- [ ] PDF viewer mở đúng trang và highlight bằng chứng khi có tọa độ đáng tin cậy.
- [ ] Dashboard theo doanh nghiệp và kỳ báo cáo.
- [ ] Export báo cáo có citations, công thức và nguồn số liệu.
- [ ] Cân nhắc AG-UI hoặc MCP Apps nếu cần chuẩn hóa tích hợp frontend/tools.
- [ ] Cải tiến semantic cache: cache key gồm company, period, document version, tenant/permissions, model/prompt version và intent khi cần; invalidate khi index hoặc nguồn thay đổi.
- [ ] Test end-to-end, permissions, cache isolation, concurrency, latency và cost.

**Deliverables:** frontend demo, API contracts, deployment documentation, final evaluation và portfolio case study.

## 5. Experimental Design

Giữ corpus, test questions, LLM generation, prompts và context budget cố định trong phạm vi có thể. Nếu một thay đổi bắt buộc phải dùng generator đa phương thức khác, báo cáo riêng tác động của việc đổi generator. Dùng cùng tập câu hỏi và cùng cách chấm cho mọi experiment.

| ID | Configuration | Mục đích |
|---|---|---|
| E0 | Hyena hiện tại | Baseline |
| E1 | E0 + Sparse retrieval + RRF | Đo lợi ích hybrid text search |
| E2 | E1 + Visual retrieval | Đo lợi ích trực tiếp từ ảnh PDF |
| E3 | E2 + Multimodal reranking | Đo lợi ích reranker đa phương thức |
| E4 | E3 + SQL/calculation tools | Đo lợi ích structured financial reasoning |
| E5 | E4 + Bounded agentic retrieval | Đo lợi ích multi-step retrieval và verification |

Thí nghiệm bổ sung nếu đủ nguồn lực:

- Visual-only vs text-only vs text + visual.
- Single-vector vs late-interaction visual retrieval, cùng ngân sách lưu trữ/latency hoặc báo cáo chênh lệch.
- Parser A/B trên tập bảng có ground truth; không đổi parser giữa E0–E5 nếu muốn cô lập ảnh hưởng retrieval.
- Agent on/off theo nhóm câu hỏi, cùng tools khả dụng.
- Cache on/off để đánh giá latency riêng, tránh cache làm sai lệch benchmark chất lượng.

### Metrics

| Metric | Ý nghĩa |
|---|---|
| Recall@K | Tỷ lệ bằng chứng đúng được truy xuất trong Top K |
| nDCG@K | Chất lượng xếp hạng bằng chứng |
| MRR | Thứ hạng của bằng chứng liên quan đầu tiên |
| Answer accuracy | Độ đúng của câu trả lời theo ground truth/rubric |
| Numerical accuracy | Độ đúng số liệu, đơn vị và kết quả tính toán |
| Citation accuracy | Citation có thật sự hỗ trợ claim tương ứng không |
| Citation completeness | Các claim cần nguồn có được trích dẫn đầy đủ không |
| Faithfulness | Mức độ câu trả lời bám sát bằng chứng |
| Abstention accuracy | Khả năng từ chối kết luận khi thiếu dữ liệu |
| P50/P95 latency | Độ trễ phản hồi điển hình và tail latency |
| Cost per query | Chi phí trung bình mỗi câu hỏi |
| Indexing cost & size | Chi phí xử lý tài liệu, kích thước index |
| Agent tool failure rate | Tỷ lệ lỗi khi gọi công cụ |

Báo cáo metrics tổng thể và theo từng nhóm câu hỏi, kèm số mẫu. Dùng human review cho một tập con để kiểm tra độ tin cậy của LLM-as-judge. Nếu đủ mẫu, báo cáo confidence intervals hoặc paired bootstrap cho chênh lệch chất lượng. Không đặt mục tiêu phần trăm cải thiện khi chưa có baseline thực nghiệm.

### Bảng kết quả thực nghiệm (điền sau khi chạy)

| Exp | Recall@5 | nDCG@10 | Answer Acc. | Numerical Acc. | Citation Acc. | P95 latency | Cost/query |
|---|---|---|---|---|---|---|---|
| E0 | — | — | — | — | — | — | — |
| E1 | — | — | — | — | — | — | — |
| E2 | — | — | — | — | — | — | — |
| E3 | — | — | — | — | — | — | — |
| E4 | — | — | — | — | — | — | — |
| E5 | — | — | — | — | — | — | — |

## 6. Benchmarks và bộ dữ liệu

| Benchmark | Mục đích | Link tham khảo |
|---|---|---|
| FinMRAGBench | Multimodal financial document QA | [Repository](https://github.com/sqyangit/FinMRAGBench) |
| ViDoRe V3 Finance | Page-level visual retrieval | [Dataset](https://huggingface.co/datasets/vidore/vidore_v3_finance_en) |
| FinanceBench | Financial document QA | [Repository](https://github.com/patronus-ai/financebench) |
| FinQA | Numerical reasoning | [Repository](https://github.com/czyssrs/FinQA) |
| Hyena Vietnamese Eval | Báo cáo tài chính tiếng Việt | Tự xây dựng và kiểm tra ground truth |

Bộ test tiếng Việt nên có câu hỏi về text, bảng, biểu đồ, so sánh theo năm, so sánh doanh nghiệp, tính toán và câu hỏi không có đáp án. Mỗi mẫu lưu ít nhất `question`, `expected_answer`, `evidence_document_id`, `evidence_pages`, `question_type`; bổ sung unit, phép tính và evidence span/cell khi cần.

Các benchmark tiếng Anh chỉ giúp đo khả năng chung; không thay thế đánh giá trên báo cáo tiếng Việt.

## 7. Thứ tự ưu tiên

| Priority | Task | Lý do |
|---|---|---|
| P0 | Code audit + baseline + evaluation | Điều kiện để xác định cải tiến có hiệu quả |
| P0 | Hybrid text retrieval | Tận dụng Qdrant, thay đổi tương đối nhỏ |
| P0 | Visual retrieval | Nâng cấp trực tiếp điểm yếu image-to-text summary |
| P1 | Multimodal reranking | Cải thiện xếp hạng bằng chứng đa phương thức |
| P1 | Structured tables + calculation tools | Quan trọng với độ chính xác tài chính |
| P1 | Bounded Agentic RAG | Hỗ trợ multi-hop và kiểm chứng |
| P2 | Generative UI + dashboard | Nâng trải nghiệm và giá trị demo |
| P2 | Parser replacement | Chỉ thay nếu benchmark chứng minh có lợi |

### Chưa nên làm

- GraphRAG trên toàn bộ corpus khi chưa có bằng chứng hybrid retrieval không đủ.
- Multi-agent orchestration nếu một agent với tools giải quyết được nhiệm vụ.
- Fine-tune LLM trước khi tối ưu dữ liệu, retrieval và evidence grounding.
- Thay Qdrant hoặc LlamaParse chỉ vì có công nghệ mới.
- Tăng context window thay cho việc đo và sửa lỗi retrieval.

## 8. Tài liệu và công nghệ tham khảo

Các đường dẫn dưới đây kế thừa từ đề xuất trước, phục vụ việc đọc tài liệu và lựa chọn ứng viên. Cần kiểm tra phiên bản, ngày phát hành, license, model availability, API compatibility và kết quả trên tiếng Việt trước khi chọn chính thức.

### Retrieval và document parsing

- [Qwen3-VL-Embedding / Reranker](https://github.com/QwenLM/Qwen3-VL-Embedding)
- [NVIDIA Nemotron 3.5 Embed 1B](https://build.nvidia.com/nvidia/nemotron-3_5-embed-1b/modelcard)
- [NVIDIA Nemotron 3.5 Rerank 1B](https://build.nvidia.com/nvidia/nemotron-3_5-rerank-1b/modelcard)
- [Qdrant — Hybrid Search with Reranking](https://qdrant.tech/documentation/tutorials-basics/reranking-hybrid-search/)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [Docling](https://github.com/docling-project/docling)
- [MinerU](https://github.com/opendatalab/MinerU)

### Agentic RAG và application

- [A-RAG](https://arxiv.org/abs/2602.03442)
- [AgenticRAG](https://arxiv.org/abs/2605.05538)
- [Retrieval-Augmented Generation in the Agentic Era](https://arxiv.org/abs/2611.30181)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [DuckDB](https://duckdb.org/)
- [Model Context Protocol](https://modelcontextprotocol.io/)
- [MCP Apps](https://github.com/modelcontextprotocol/ext-apps)
- [AG-UI](https://github.com/ag-ui-protocol/ag-ui)

## 9. Kết quả kỳ vọng

- Hyena có khả năng tìm kiếm trực tiếp trên văn bản, bảng và hình ảnh tài liệu.
- Trả lời câu hỏi số liệu với công thức, đơn vị và nguồn kiểm chứng được.
- Xử lý câu hỏi phức tạp bằng agent có giới hạn và khả năng abstain.
- Có benchmark và ablation study chứng minh rõ tác động của từng cải tiến.
- Có ứng dụng demo với biểu đồ, bảng và PDF citations, phù hợp trình bày portfolio.

## 10. Bước thực hiện đầu tiên

1. Audit repo và xác định chính xác pipeline Hyena hiện tại.
2. Chọn corpus cố định và xây evaluation set nhỏ có evidence labels.
3. Chạy E0 và lưu metrics.
4. Implement E1 (sparse + dense + RRF) rồi đo lại.
5. Thử visual retrieval bằng một model ứng viên, chạy E2; chỉ sau đó quyết định model và kiến trúc chính thức.

**Phạm vi và giả định:** Đây là roadmap kỹ thuật, không phải kết quả code audit hay benchmark đã chạy. Kiến trúc baseline dựa trên review README trước đó; chưa xác minh từng file mã nguồn trong `backend`, `eval` và `research`. Các lựa chọn model/framework, schema, thứ tự thí nghiệm và tiêu chí đánh giá là đề xuất, chưa phải quyết định cố định. Không tái kiểm chứng các đường dẫn hoặc thông tin phát hành trong lần xuất file này. Chưa có ngân sách, quy mô corpus, hardware target hoặc deadline cụ thể nên không đặt lịch hay ngưỡng latency/cost tuyệt đối.

## Cập nhật thực nghiệm — 2026-12-11

**Query-aware table-cell resolution:** Thêm resolver chỉ chọn cell khi match được kỳ trong header, metric trong row label, cùng market/business segment nếu query có nêu. Resolver ghép header nhiều tầng “Quý IV / Lũy kế từ đầu năm” với subheader “Năm nay / Năm trước”, dùng `document_year` để ánh xạ “Năm nay”, lấy row label ở các cột mô tả thay vì cột mã dòng, và dừng nếu nhiều cell cùng mức phù hợp. Với cell được chọn, `ContextBuilder` thêm row, column, value và Source ID vào context; query thường và streaming dùng chung logic.

Trên 10 câu table QA VCBS, hybrid weight 1, top_k 10, heuristic reranker và strict metric/segment matching: pass 10/10, answer correctness 1.00, faithfulness 1.00, citation-presence score 1.00, latency trung bình 4,270.49 ms. Đã rà 10 câu trả lời và source index: câu theo quý lấy cột Q4; câu theo năm lấy cột lũy kế; Châu Âu trả 3,593 từ table page 3, doanh thu tổng Q4 lấy 17,651 từ table page 2. Report xác nhận cuối: eval/reports/table_reconcile_vcbs/generation/generation_20261211_164010/; lượt 162700 đạt cùng pass rate nhưng dùng resolver trước khi siết metric aliases. Markdown baseline trên cùng 10 câu pass 9/10, nhưng deterministic judge chỉ kiểm tra expected number có xuất hiện; manual review vẫn cần thiết.

**Kiểm tra holdout VCB dạng scan:** Chạy generation trên 10 câu financial-statement QA đã review. Với resolver ban đầu pass 3/10; sau khi siết metric matching, xử lý `đ`, multi-row headers và bỏ qua row không khớp đủ điều kiện, kết quả vẫn 3/10 (answer correctness 0.60; 4 lỗi answer term, 3 lỗi source page; trung bình 5,066.12 ms). Trên saved top-10 candidates, resolver match cell đủ điều kiện ở 4/10 câu; các câu khác thiếu evidence đúng hoặc thông tin hợp nhất trong candidate/context nên resolver không chèn cell. Điều này cho thấy giới hạn retrieval/candidate coverage trên scan holdout, không chứng minh độ chính xác tổng quát. Strict report: `eval/reports/table_value_resolver_vcb/generation_20261211_163424/`; lượt trước: `.../generation_20261211_163031/`. Giữ resolver ở trạng thái fail-closed; chưa khẳng định hỗ trợ mọi financial table. Bước kế tiếp: tách retrieval coverage khỏi cell resolution trên nhiều PDF, bổ sung alias/format đã review và kiểm tra citation/answer thủ công trên holdout độc lập.

## Cập nhật đối chiếu resolver trên hai holdout — 2026-12-12

Đã phân tích offline các table candidates đã lưu trong báo cáo generation của hai PDF, đối chiếu giá trị với test-set gold và chạy lại cell resolver trên candidates. Phân tích này không gọi LLM, không ghi vào collection production và không tạo thêm kết quả generation.

| Holdout | Gold value có trong saved generation sources | Resolver chọn cell | Cell đã chọn đúng | Trang khớp nhãn gold | Generation pass |
|---|---:|---:|---:|---:|---:|
| VCB scanned financial statement (10 câu) | 6/10 | 4/10 | 4/4 | 3/4 | 3/10 |
| VCBS FPT broker report (10 câu) | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |

Các mẫu lỗi VCB đã xem: bốn câu không có gold value trong table candidates Top-10; một câu có đúng số nhưng row label bị rơi khỏi bảng parse nên resolver không thể gắn số với metric; một câu có số trong bảng phân rã theo khu vực nhưng chưa đủ bằng chứng để khẳng định đó là giá trị hợp nhất mà câu hỏi yêu cầu. Ở câu VCB về EPS, cell đúng nằm tại source page 50 trong khi test-set gold ghi page 8; cần kiểm tra mapping giữa số trang PDF và số trang in trước khi coi đây là lỗi trích dẫn.

Đã kiểm tra thêm PDF gốc `Docs/VCB_Baocaotaichinh_Q4_2025_Hopnhat.pdf`: đây là PDF scan 71 trang, PyMuPDF không trích được text trên các trang đầu đã kiểm tra; render trực tiếp xác nhận gold values của VCB001/002 ở PDF page 4, VCB004 ở page 5, VCB005 ở page 7. Truy vấn read-only vào Qdrant sau đó xác nhận table payload chứa đủ các gold values này (metadata `page_num` lần lượt 4, 5, 7), nên không phải dữ liệu đã mất khỏi index. Saved generation report với `table_sparse_weight=1.0` không đưa một số payload đúng vào source bundle; candidate-depth report cho thấy các point đúng có thể được truy xuất khi tăng trọng số bảng. Nhận định trước về “retrieval misses” chỉ đúng với bundle generation đã lưu, không đồng nghĩa thiếu dữ liệu trong index.

**Đo table sparse weight trên cùng holdout VCB (10 câu):** Giữ `top_k=10`, candidate limits text/table/image = 3/5/2, hybrid search, heuristic reranker và test set cố định; chỉ đổi `table_sparse_weight` từ 2 lên 4. Hit@5 tăng 0.60 → 0.70, MRR tăng 0.2767 → 0.3450; Hit@10 giữ 0.80, page accuracy giữ 0.80, latency truy xuất trung bình 23.84 → 24.14 ms. Trên weight 4, VCB001/002/004/005 có gold table payload lần lượt ở rank 5/2/6/4. Đây là cải thiện retrieval/ranking quan sát được trên holdout nhỏ. Generation với weight 4 được đo riêng ở đoạn dưới. Candidate-depth run có hai lỗi: VCB003 không khớp được evidence do row label thiếu; VCB008 không khớp trang gold 8 dù Qdrant có một point chứa EPS ở page 50, nên cần xác minh nhãn trang/nguồn hỗ trợ.

**Generation VCB với table weight 4:** Chạy cùng 10 câu qua `RAGEngine` với các collection eval được bind rõ ràng, `use_cache=False`, hybrid search, heuristic reranker và query-aware resolver. Kết quả deterministic judge: pass 7/10, answer correctness 0.80, faithfulness 0.80, citation accuracy 0.80, latency trung bình 4,959.72 ms. Báo cáo weight 1 đã lưu: pass 3/10, correctness 0.60, faithfulness/citation 0.30, latency 5,066.12 ms. Trên holdout này, weight 4 đi cùng mức tăng +4 câu pass; chưa thể quy toàn bộ mức tăng cho retrieval weight vì chưa có repeated runs hoặc confidence interval. Ba lỗi weight 4 đã xem: VCB002 lấy dư nợ gộp 1.673.525.675 thay vì số sau dự phòng 1.648.557.141; VCB003 trả đúng số nhưng citation không khớp trang gold; VCB004 không lấy được tổng nợ phải trả 2.214.393.069 từ context cuối. Chưa thay default app (vẫn `table_sparse_weight=1.0`). Reports: `eval/reports/table_value_resolver_vcb/generation_20261211_163424/` và `eval/reports/table_value_resolver_vcb_weight4_isolated/generation_20261211_171310/`.

Kết quả 10/10 của VCBS cho thấy flow hoạt động tốt trên holdout này, không chứng minh mức tổng quát tương tự cho các PDF khác. Hai holdout nhỏ và khác thể loại tài liệu nên không dùng để so sánh chất lượng parser hoặc retrieval trực tiếp. Kết quả 6/10 của VCB chỉ chứng minh gold value không xuất hiện trong các table candidates đã lưu ở bốn câu; nguyên nhân có thể nằm ở parsing, chunking/indexing hoặc retrieval/ranking và cần phân tích từng tầng trước khi kết luận.

Artifacts: `eval/reports/table_value_resolution_analysis_multidoc_20261212.json`; VCB generation report `eval/reports/table_value_resolver_vcb/generation_20261211_163424/`; VCBS generation report `eval/reports/table_reconcile_vcbs/generation/generation_20261211_164010/`.

**Bước tiếp theo:** Sửa/siết chọn row cho cặp “cho vay khách hàng” gross/net để resolver không trả nhầm trước dự phòng; sau đó điều tra vì sao table page 5 chứa tổng nợ phải trả nhưng không vào context cuối cho VCB004. Kiểm tra metadata page/source của VCB003 với PDF gốc. Giữ guard hợp nhất cho VCB006 đến khi bảng nguồn xác nhận semantics; không nới guard chỉ để tăng coverage. Chạy lại cùng holdout sau mỗi sửa đổi và báo riêng retrieval, resolver, answer và citation/page metrics. Chỉ đổi default weight sau khi kết quả lặp được trên holdout bổ sung.

## Cập nhật debug và regression — 2026-12-12

**VCB002, cùng nhãn cho dòng tổng và dòng chi tiết:** Thêm quy tắc tổng quát cho resolver: nếu hai dòng trùng metric/kỳ và một dòng mang mã cấp chính dạng La Mã, còn dòng kia là hàng con đánh số, ưu tiên dòng cấp chính khi các tín hiệu khác bằng nhau. Regression test dùng bảng tổng quát với số giả lập; trước sửa test fail do resolver trả `None`, sau sửa resolver tests pass. Quy tắc này chưa chứng minh đã sửa VCB002 ở index hiện tại: payload VCB trang 4 có `table_title=Untitled Table`, trong khi câu hỏi yêu cầu báo cáo hợp nhất và resolver giữ guard khi không có xác nhận tiêu đề.

**Title cho bảng scan:** Sửa `_infer_title` để tìm heading báo cáo gần bảng thay vì luôn lấy dòng gần nhất, vốn có thể là boilerplate pháp lý. Parse hai trang PDF VCB trong bộ nhớ bằng LlamaParse đã cho ra title “Báo cáo tình hình tài chính hợp nhất” ở một lượt, phù hợp heading trên trang nguồn; một lượt parse khác không giữ các giá trị mục tiêu trong table chunks. `target_pages` cũng không trả page metadata gốc, vì vậy không upsert hoặc dùng lần parse này làm generation benchmark. Đây là sửa parser heuristic có regression test; chưa chứng minh ingest lại sẽ sửa payload đang có.

**VCB004, table page 5 rớt khỏi context:** Retrieval-only trên đúng eval collection xếp table chứa tổng nợ phải trả ở hạng 11 khi dùng đường chạy wide, nên bị loại khỏi context 10 nguồn. Thử phân bổ rõ 3 text / 5 table / 2 image với weight 4 đưa đúng dòng vào context và câu trả lời tổng nợ phải trả trở thành đúng. Trên 10 câu VCB, tổng pass vẫn 7/10 (answer correctness 0.90; faithfulness/citation 0.80); hai lỗi còn lại là VCB002 chọn số gộp trước dự phòng và các citation/page mismatch của VCB003, VCB008. Vì phân bổ này được thử trên holdout nhỏ, không đổi mặc định API.

**Kiểm tra chéo phân bổ:** Trên VCBS eval collection, phân bổ 3/5/2 đạt 10/10 ở hybrid và 9/10 ở dense. Legacy-wide dense cùng collection bị ngắt do Qdrant disconnect sau câu đầu nên không có baseline ghép cặp hợp lệ. Không coi kết quả này là chứng minh phân bổ 3/5/2 tốt hơn, và không đổi default. Thay đổi `/query`/streaming để áp dụng phân bổ mặc định đã được gỡ lại; API vẫn chỉ dùng allocation khi caller truyền rõ modality limits.

**Regression checks:** `PYTHONPATH=. .venv/bin/pytest backend/tests/test_query.py::TestQuerySimilarConfig backend/tests/test_table_value_resolver.py backend/tests/test_table_processor.py -q` — 17 passed. `git diff --check` sạch. Chưa chạy full backend suite, chưa re-ingest VCB vào collection eval mới, chưa sửa nhãn evidence của holdout.

**Bước tiếp theo:** Trước tiên khắc phục metadata/title cho bảng từ pipeline ingestion và tái tạo VCB trong collection eval cô lập; sau đó xác nhận resolver tự chọn số sau dự phòng và table page 5 được giữ trong context. Giữ default retrieval như hiện tại cho tới khi có baseline dense ghép cặp trên cùng collection và thêm holdout độc lập.
