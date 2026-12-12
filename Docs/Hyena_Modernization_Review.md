# Hyena — Đề xuất nâng cấp hệ thống hỏi đáp báo cáo tài chính

Ngày khảo sát 12/12/2026 · HEAD `72f5cc9` và các thay đổi cục bộ chưa commit. Tài liệu bổ sung cho [kế hoạch V2](Hyena_V2_Upgrade_Plan.md). Các số liệu bên dưới lấy từ báo cáo sẵn có trong workspace. Nhiều báo cáo chỉ có ở máy này. Chưa chạy lại dịch vụ, gọi model hay đo benchmark mới.

**Đích của bản nâng cấp đầu tiên** là người dùng chọn đúng PDF, hỏi một chỉ tiêu, nhận đúng con số và mở được trang chứa hàng, cột tương ứng. Ưu tiên xử lý đồng thời hai việc có hạn thời gian và dễ đo được là thay các model sắp ngừng hỗ trợ và sửa đường đi của trích dẫn. Tiếp đó mới thay parser và thử tìm trên ảnh toàn trang.

Giữ FastAPI, Celery, Redis, Qdrant và giao diện hiện có. Giả định mục tiêu gần nhất là bản demo tiếng Việt có thể kiểm tra từng câu trả lời. Chưa có ngân sách, cấu hình GPU, tải mục tiêu hoặc yêu cầu xử lý hoàn toàn nội bộ. Vì vậy các lựa chọn model là ứng viên cần đo.

## 1. Việc cần làm trước khi thay kiến trúc

### 1.1. Chuyển model trước mốc 14/01/2027

[Cấu hình mặc định](../backend/app/config.py#L15) dùng `gpt-4o-mini` cho phân tích và trả lời, `gpt-4o` cho mô tả ảnh, `text-embedding-3-small` cho vector. [Lịch OpenAI](https://developers.openai.com/api/docs/deprecations) ghi ngày ngừng phục vụ 14/01/2027 cho các bản GPT-4o 2024-08-06, 2024-11-20 và GPT-4o mini 2024-07-18, đề xuất [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna). Repo dùng tên rút gọn. Cần ghi model ID thực trả về ở từng môi trường khi chạy thử để xác định phạm vi ảnh hưởng.

1. Lưu đầu vào và kết quả chuẩn cho từng tác vụ. Phát lại cùng câu hỏi và context để đo sinh câu trả lời, cùng ảnh crop để đo mô tả, cùng câu hỏi để đo bộ lọc. Thử `gpt-6-luna` từng tác vụ, kiểm tra tham số giới hạn token, chế độ suy luận, ảnh đầu vào, xử lý lỗi và streaming. Giữ nguyên vector văn bản để tránh phải lập lại toàn bộ chỉ mục. Chỉ tạo lại embedding cho mô tả ảnh thực sự thay đổi.
2. Dùng [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) với schema Pydantic cho [QueryAnalyzer](../backend/app/core/generation/query_analyzer.py#L44) và [mô tả ảnh](../backend/app/core/ingestion/image_processor.py#L288). Phân biệt ảnh không phải biểu đồ với lỗi gọi API, từ chối hoặc JSON thiếu. Hiện ngoại lệ khi tạo caption trả về `non_chart`, làm ảnh bị bỏ qua. Đo tỷ lệ ảnh bị bỏ và lưu trạng thái để xử lý lại. Schema không kiểm chứng được số liệu.
3. Giữ hợp đồng SSE của frontend. Có thể đổi model trước trên Chat Completions nếu tương thích, sau đó thử [Responses API](https://developers.openai.com/api/docs/guides/migrate-to-responses) cho đọc ảnh và gọi công cụ. Tách hai thay đổi để truy lỗi. Kiểm tra cả [trả lời thường](../backend/app/core/generation/rag_engine.py#L473) và [streaming](../backend/app/core/generation/rag_engine.py#L625). Ghi token thật, thời gian tới token đầu và chi phí từng tác vụ. [Bảng giá trong code](../backend/app/core/observability/costs.py) trả 0 cho model lạ, còn stream hiện chưa cộng usage. Đánh dấu thiếu dữ liệu thay vì báo miễn phí.

### 1.2. Sửa phạm vi tài liệu và trích dẫn

| Phát hiện trong code | Thay đổi nhỏ nhất | Điều kiện nghiệm thu đề xuất |
|---|---|---|
| [Chọn PDF](../frontend/js/upload.js#L218) chỉ điền công ty và năm. [Client](../frontend/js/api.js#L49) chưa gửi `doc_id` dù [API](../backend/app/api/v1/query.py#L13) hỗ trợ. [Lượt FPT](Hyena_V2_Upgrade_Plan.md#L148) theo công ty và năm đã trả về ba mã tài liệu. | Hiển thị tên file đang chọn, gửi `doc_id` cho cả hai đường hỏi, cho phép bỏ chọn khi muốn so sánh. | Hai PDF cùng công ty, năm nhưng khác số liệu. Mọi nguồn phải nằm trong PDF đã chọn, kể cả khi stream lỗi và chuyển sang trả lời thường. |
| [Chat](../frontend/js/chat.js#L185) tra nguồn theo biến chung `pendingSources`. [SourceDocument](../backend/app/models/query.py#L22) chưa có mã PDF. | Gắn nguồn riêng cho từng tin, trả thêm `doc_id`, tên file, trang, mã khối và mã bảng hoặc vùng ảnh nếu có. Dùng API đọc file theo quyền để mở đúng trang. | Hỏi hai tài liệu liên tiếp rồi bấm lại nguồn số 1 của câu đầu. Mở đúng tài liệu đầu. |
| [Reranker](../backend/app/core/retrieval/reranker.py#L294) cộng điểm ảnh theo số trang, nên trang 4 của báo cáo A có thể ảnh hưởng ảnh trang 4 của B. | Dùng cặp `(doc_id, page)` khi cộng điểm và khi gộp kết quả theo trang. | Không cộng điểm chéo ở hai trang trùng số thuộc hai PDF. |
| [Cache](../backend/app/core/cache/semantic_cache.py#L77) dựa trên câu hỏi. [Query thường](../backend/app/core/generation/rag_engine.py#L114) bỏ qua cache khi có bộ lọc tường minh, còn [stream](../backend/app/core/generation/rag_engine.py#L499) chưa tra cache. | Tắt cache khi đánh giá. Chỉ tái dùng kết quả trong cùng phạm vi truy cập, phiên bản dữ liệu và cấu hình. Tạm giới hạn câu hỏi số liệu ở khớp chính xác, vô hiệu hóa kết quả cũ khi cập nhật PDF. | Đổi kỳ, đổi file hoặc thay phiên bản báo cáo không dùng lại số liệu cũ. |

### 1.3. Chuẩn hóa phép đo

[Bộ chấm hiện tại](../eval/scripts/run_generation_eval.py#L231) cho phép danh sách nguồn có nội dung thay cho ký hiệu trích dẫn. Trang đúng và loại nguồn đúng có thể nằm ở hai phần tử khác nhau. Ví dụ câu trả lời ghi `[Source #2]` nhưng chỉ nguồn 1 chứa số cần tìm vẫn có thể qua. Tách chỉ số cũ khỏi chỉ số mới và chấm lại các câu trả lời đã lưu trước khi so sánh model.

- Kiểm tra mỗi mã nguồn được trích có tồn tại và cùng một bằng chứng khớp tài liệu, trang, loại và số liệu. Với bảng, kiểm tra cả chỉ tiêu, kỳ, đơn vị, dấu, phạm vi hợp nhất và giá trị. Chấm riêng khả năng từ chối khi thiếu dữ liệu.
- Đo lần lượt có bằng chứng trong chỉ mục, tìm thấy trong top K, lọt vào context, chọn đúng ô, trả lời đúng và dẫn đúng nguồn. Ví dụ [VCB002](../eval/test_sets/vcb_2025_q4_financial_qa_reviewed_10.jsonl#L2) có hai số cùng trang cho dư nợ gộp và sau dự phòng. Chỉ đúng trang vẫn có thể sai số.
- Cố định mã nguồn, bản PDF theo SHA-256, phiên bản parser, model, prompt, ID bộ câu hỏi, cách chia dữ liệu và cấu hình retrieval. So sánh trên cùng tài liệu, tách theo báo cáo và kiểu bố cục. Những bộ đã dùng để chỉnh tham số chỉ dùng kiểm tra hồi quy. Giữ riêng PDF mới tới khi chọn xong cấu hình.

## 2. Đọc PDF và trích xuất bảng, hình

**Ưu tiên chuyển SDK LlamaParse.** [Pipeline](../backend/app/core/ingestion/pipeline.py#L39) gọi `llama_parse.LlamaParse.aload_data()`. [PyPI của llama-parse](https://pypi.org/project/llama-parse/) công bố mốc kết thúc bảo trì 01/05/2026 và khuyến nghị `llama-cloud>=1.0`. Mốc này chỉ nói về bảo trì SDK. [Cấu hình local](../pyproject.toml#L11) ghim `llama-parse==0.5.0` và `llama-index-core==0.11.0`, trong khi [Dockerfile](../backend/Dockerfile#L9) cài [requirements](../backend/requirements.txt#L12) với `>=0.5.0` và `==0.12.0` tương ứng. Cần thống nhất phiên bản được kiểm chứng giữa hai môi trường khi chuyển SDK.

**Rủi ro lớn nhất khi đổi SDK là mất bảng mà tác vụ vẫn báo thành công.** [TableProcessor](../backend/app/core/ingestion/table_processor.py#L159) nhận bảng có dấu `|`, còn [Parse v2](https://developers.llamaindex.ai/llamaparse/parse/features/tables/) có thể trả HTML để giữ ô gộp. [Nhật ký FRT](Hyena_V2_Upgrade_Plan.md#L288) cũng ghi nhận cảnh báo bỏ qua `extract_tables`. Nên chia việc chuyển đổi làm hai bước để xác định nguyên nhân khi chất lượng thay đổi.

1. Yêu cầu [Markdown và items theo trang](https://developers.llamaindex.ai/llamaparse/parse/guides/response-format/) với `expand=["markdown", "items"]`. Bật `output_options.markdown.tables.output_tables_as_markdown` để tương thích trước. Ánh xạ `page_number` về metadata mà [TextProcessor](../backend/app/core/ingestion/text_processor.py#L46) và TableProcessor đang đọc. Ghi nhận trang lỗi và đối chiếu số bảng trong `items` với số bảng đã lưu theo trang.
2. Thử đọc trực tiếp `table.rows`, giữ HTML cho tiêu đề gộp và Markdown cho truy xuất. Lưu quan hệ giữa hàng, kỳ, đơn vị, giá trị và trang gốc để kiểm tra trích dẫn. Giữ nguyên [nhánh YOLO và mô tả ảnh](../backend/app/core/ingestion/image_processor.py#L77) khi so sánh hai bước.

**Thử Docling ở môi trường đánh giá riêng** nếu cần xử lý PDF nội bộ hoặc cải thiện bảng scan. [Docling hỗ trợ OCR và phục dựng hàng, cột](https://docling-project.github.io/docling/reference/pipeline_options/), có [tùy chọn ghép ô](https://docling-project.github.io/docling/usage/advanced_options/) khi các cột dính nhau. Dùng cùng PDF và giữ nguyên truy xuất, so sánh parser cũ, Parse v2 và Docling trên [VCBS trang 8 từng lệch nhãn Nhật/Mỹ, đã có bước đối chiếu](Hyena_V2_Upgrade_Plan.md#L342), [VCB bản scan](Hyena_V2_Upgrade_Plan.md#L320) và một báo cáo mới chưa dùng để chỉnh cấu hình. Chấm tỷ lệ đúng đồng thời hàng, kỳ, giá trị, đơn vị và trang, số trang lỗi, giây/trang, RAM và chi phí/trang. Chỉ thay parser mặc định khi giữ được các trường hợp đã sửa và có lợi trên báo cáo mới. Dùng parser cục bộ vẫn còn các lệnh gọi OpenAI cho ảnh và [embedding](../backend/app/core/retrieval/embedder.py).

Đối với bảng, giữ cả chuỗi gốc lẫn giá trị chuẩn hóa và tách riêng kỳ, tiền tệ, hệ số đơn vị, nhãn dòng cha/con, phạm vi hợp nhất, trang và mã bảng. Dùng lại [resolver](../backend/app/core/generation/table_value_resolver.py#L152) và [ContextBuilder](../backend/app/core/generation/context_builder.py#L40). Khi hai ô còn mâu thuẫn, giữ trạng thái chưa đủ bằng chứng tới lúc sinh câu trả lời. Khi cần so sánh hai kỳ, kiểm tra cùng chỉ tiêu, phạm vi và đơn vị rồi tính bằng Python `Decimal`, ghi công thức và nguồn từng toán hạng. Chỉ cần kho SQL riêng khi xuất hiện nhu cầu tổng hợp qua nhiều bảng.

## 3. Chọn cách tìm kiếm theo bằng chứng đã đo

### 3.1. Những gì có thể kết luận từ các lần chạy cũ

| Bộ câu hỏi và chỉ số | Kết quả đã lưu | Quyết định đề xuất |
|---|---|---|
| [FPT cùng một PDF, 90 câu có đáp án](Hyena_V2_Upgrade_Plan.md#L175) | Dense → hybrid tăng Recall@10 từ 95,00% lên 97,78%, nhưng Recall@5 giảm từ 92,78% xuống 90,56% và MRR giảm từ 0,7270 xuống 0,5516. | Giữ dense làm mốc so sánh. Đo đúng số nguồn mà giao diện dùng. |
| [VNM, 25 câu về hình](../eval/reports/visual_embedding_pilot/vnm_dense_visual_fusion_eval_25_20261211.json) | Trong 5 trang đầu, dense tìm đúng trang 13/25, kết hợp dense và ảnh 16/25, [Gemini Embedding 2 trên ảnh trang](../eval/reports/visual_embedding_pilot/vnm_annual_report_gemini_embedding_2_25_20261211/summary.json) 24/25. | Thử truy xuất trang trực tiếp cho infographic. Dense khử trùng trang từ 10 khối, visual xếp hạng cả 97 trang. Hai cách có phạm vi ứng viên khác nhau. |
| [FRT, 10 câu về hình](../eval/reports/visual_embedding_pilot/frt_hybrid_visual_fusion_eval_20261210.json) | Hybrid xếp đúng trang đầu 8/10, ghép thêm visual còn 7/10. Cả hai đều đạt 10/10 trong 5 trang đầu. | Đánh giá từng loại báo cáo. Thử dùng hình khi câu hỏi cần hoặc khi nhánh chính thiếu bằng chứng. |
| VCB, 10 câu bảng scan, xếp hạng lại [10 trang](../eval/reports/visual_embedding_pilot/vcb_2025_q4_gpt4o_mini_multimodal_reranker_high_10_20261211.json) và [20 trang](../eval/reports/visual_embedding_pilot/vcb_2025_q4_gpt4o_mini_multimodal_reranker_high_20_20261211.json) | Đúng trang trong top 5 cùng đạt 6/10, thời gian p95 riêng bước gọi model tăng từ 11,89 lên 27,21 giây. | Chưa nên gửi hàng loạt ảnh ở mỗi truy vấn. |
| [VCB, sinh câu trả lời với trọng số bảng 4 và phân bổ 3/5/2](../eval/reports/table_value_resolver_vcb_weight4_alloc_3_5_2/generation_20261211_172406/summary.json) | Qua bộ chấm cũ 7/10, một lỗi khớp đáp án và hai lỗi khớp trang. [Nhật ký phân tích](Hyena_V2_Upgrade_Plan.md#L647) còn ghi nhận nhầm trước và sau dự phòng. | Kiểm tra nhãn trang và ô nguồn trước khi tinh chỉnh trọng số. |

Các chỉ số theo trang đo khả năng tìm ít nhất một trang đúng. Chỉ số này chưa cho biết mô hình có đọc và trích đúng giá trị. Mỗi hàng trên là một thí nghiệm riêng. Cỡ mẫu nhỏ và nhiều câu dùng chung trang.

### 3.2. Thử nghiệm có giá trị nhất cho hình ảnh

[Ứng dụng](../backend/app/core/ingestion/pipeline.py#L84) tạo vector từ chuỗi mô tả ảnh. [Runner visual](../eval/scripts/run_visual_embedding_eval.py#L122) đã tạo vector riêng cho từng ảnh trang và câu hỏi bằng [Gemini Embedding 2](https://ai.google.dev/gemini-api/docs/embeddings). [Script lập chỉ mục](../eval/scripts/run_visual_index_pilot.py) đã có cách lưu riêng trong Qdrant. Đề xuất tái dùng các phần này.

1. Đo mốc hiện tại, visual độc lập và nhánh chọn theo câu hỏi trên cùng bộ tài liệu. Bổ sung câu hỏi cần ảnh nhưng không chứa từ “biểu đồ”, câu chỉ cần bảng và câu không có đáp án. [Bộ chọn context](../backend/app/core/generation/rag_engine.py#L277) hiện loại ảnh khi không phát hiện ý định liên quan.
2. Lưu chỉ mục trang riêng theo model, chiều vector, bản PDF và cấu hình render. Dùng cùng model visual để mã hóa truy vấn nhánh này. Áp dụng cùng phạm vi tài liệu trước khi xếp hạng. Khi gộp, dùng thứ hạng theo tài liệu và trang. Bổ sung cập nhật, xóa và vô hiệu hóa cache theo vòng đời tài liệu.
3. Gửi tối đa 1–2 trang ứng viên đầu cho model đọc ảnh cùng câu hỏi. Trả về trang, vùng, nhãn và số đọc được. Kiểm tra số in trực tiếp, tránh suy ra từ chiều cao cột. Khi không đủ căn cứ, trả lời rõ phần còn thiếu. So sánh với caption theo tỷ lệ đúng đáp án kèm đúng nguồn, p95 và chi phí mỗi câu. Mức 1–2 trang là giới hạn thử ban đầu.

## 4. Hạ tầng và thứ tự triển khai

### Qdrant và hybrid search

[API](../backend/app/models/query.py#L4) mặc định dense, heuristic và 5 nguồn. [Retriever](../backend/app/core/retrieval/retriever.py#L55) đã hỗ trợ hybrid. [Sparse encoder](../backend/app/core/retrieval/sparse_vector.py#L11) đếm từ và băm ID. [Qdrant wrapper](../backend/app/core/retrieval/qdrant_client.py#L25) duy trì ba collection chính và ba collection từ khóa, gộp thứ hạng trong Python. [Reranker](../backend/app/core/retrieval/reranker.py#L265) dùng điểm đó để cộng điểm theo quy tắc. Vì vậy cần đo cả thứ tự cuối sau khi thay công thức.

- Tách việc nâng phiên bản khỏi đổi xếp hạng. [Compose](../docker-compose.yml#L3) dùng server 1.12.0, [lần chạy FRT](Hyena_V2_Upgrade_Plan.md#L288) từng cảnh báo client 1.18. Khóa cặp phiên bản tương thích. Tạo bản sao dữ liệu và kiểm tra khôi phục. Nếu nâng tại chỗ, [Qdrant yêu cầu đi qua từng phiên bản minor trung gian](https://qdrant.tech/documentation/upgrades/). Nếu có dữ liệu nguồn đầy đủ, ưu tiên dựng instance mới và lập lại chỉ mục riêng, giữ instance cũ để quay lại.
- Thử [named vectors](https://qdrant.tech/course/beginners/module-3/hybrid-search-in-qdrant/) để một điểm lưu cả dense và sparse. Giữ phân loại text, table, image. So sánh số lượt gọi, bộ nhớ, p95, độ đồng bộ khi sửa hoặc xóa. [RRF có trọng số](https://qdrant.tech/documentation/search/hybrid-queries/) có từ 1.17, tham số k tùy chỉnh từ 1.16. Qdrant mặc định k bằng 2, thứ hạng bắt đầu từ 0. [Code hiện tại](../backend/app/core/retrieval/qdrant_client.py#L238) dùng trọng số chia cho 60 cộng hạng bắt đầu từ 1, rồi chuẩn hóa. So sánh danh sách ID và điểm trên cùng tập ứng viên trước khi bỏ code cũ.

### Độ tin cậy và triển khai

- [Worker](../backend/app/workers/tasks.py#L62) đánh dấu thất bại trước khi thử lại. [Pipeline](../backend/app/core/ingestion/pipeline.py#L110) ghi lần lượt từng nhóm với [ID khối ngẫu nhiên](../backend/app/core/ingestion/table_processor.py#L58). Nếu lỗi giữa chừng, lần chạy sau có thể tạo bản trùng. Dùng ID ổn định theo tài liệu, phiên bản, trang, loại và thứ tự khối. Chỉ cho tìm trên phiên bản đã ghi đủ, giữ phiên bản trước trong lúc xử lý. Phân biệt đang thử lại và thất bại cuối cùng.
- [Luồng stream](../backend/app/core/generation/rag_engine.py#L515) gọi client đồng bộ trong hàm async. Tách phần chuẩn bị bằng chứng dùng chung giữa hai API, thử client bất đồng bộ cho I/O. Đo khi có truy vấn đồng thời và kiểm tra việc hủy stream. Xử lý lỗi SSE rõ ràng ở [client](../frontend/js/api.js#L101).
- Nếu phục vụ nhiều người, ưu tiên quyền truy cập tài liệu trước khi mở dịch vụ. [Danh sách tài liệu](../backend/app/api/v1/documents.py#L25) dùng chung Redis, [Compose](../docker-compose.yml#L80) gắn thư mục eval vào web và [monitor](../backend/app/api/v1/observability.py) trả dữ liệu truy vấn. Tách dữ liệu demo khỏi triển khai, giới hạn quyền đọc monitor, áp dụng quyền tài liệu ở API, truy xuất, cache và mở PDF. `doc_id` chỉ là bộ lọc.

### Thứ tự các thay đổi có thể triển khai độc lập

| Đợt | Phạm vi | Điều kiện chuyển tiếp |
|---|---|---|
| P0 ngay | Chốt phiên bản môi trường và dữ liệu đối chứng. Sửa chọn PDF, nguồn theo tin nhắn và bộ chấm. Bắt đầu thử model thay thế ngay trên dữ liệu đã lưu. | Không trộn tài liệu trong bộ kiểm tra, bắt được trích dẫn sai, đo được chi phí thật của cả hai API. |
| P0 trước hạn model | Chuyển phân tích, mô tả ảnh và sinh câu trả lời theo từng lượt. | Đúng số kèm đúng nguồn không giảm trên bộ đối chứng, không mất ảnh âm thầm, streaming và từ chối khi thiếu dữ liệu hoạt động. Chọn phương án dự phòng còn được hỗ trợ trước hạn. |
| P1 | Chuyển SDK parser, đọc bảng có cấu trúc, xử lý retry, lập lại chỉ mục VCB và VCBS trong môi trường riêng. | Đối chiếu đủ ô, trang, đơn vị và tiêu đề. Thử lại sau lỗi không tạo khối trùng. Giữ chỉ mục cũ đến khi đối chiếu xong. |
| P2 | Thử tìm trang bằng ảnh và đọc lại vùng nguồn. Thử thay đổi Qdrant trên bản sao ở lượt riêng. | Chỉ bật khi tăng tỷ lệ đúng đáp án kèm đúng nguồn trên báo cáo mới, trong ngân sách độ trễ và chi phí đã thống nhất. |
| Sau đó | Thêm phép tính, so sánh nhiều kỳ và một lượt tìm bổ sung nếu thiếu bằng chứng. | Trình bày được nguồn từng toán hạng và công thức. Chỉ cân nhắc framework agent khi có bộ câu hỏi nhiều bước chứng minh nhu cầu. |

**Cách đánh giá lại.** Dùng [runner retrieval](../eval/scripts/run_retrieval_eval.py) để đo xếp hạng và [runner generation](../eval/scripts/run_generation_eval.py#L465) để đo câu trả lời với cache tắt. Ghi rõ `--doc-id`, `--search-mode`, `--reranker`, `--top-k` và giới hạn từng loại. Đo riêng mặc định người dùng và cấu hình 3/5/2 đã thử. [API similar](../backend/app/api/v1/query.py#L21) và [đường sinh câu trả lời](../backend/app/core/generation/rag_engine.py#L312) có cách lấy ứng viên khác nhau khi bỏ trống giới hạn. Lưu các câu cải thiện và các câu bị giảm chất lượng, p50/p95, chi phí mỗi câu và chi phí nạp mỗi trang. Kiểm tra streaming trực tiếp trên giao diện vì runner generation chỉ đo đường trả lời thường.
