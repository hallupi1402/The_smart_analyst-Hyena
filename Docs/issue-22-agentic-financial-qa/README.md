# Issue #22 — Agentic Financial QA

Kế hoạch triển khai trên nhánh `v2/agentic-financial-qa`, xuất phát từ commit `81fc8f0` của nhánh `baseline`. Mục tiêu là trả lời câu hỏi tài chính tiếng Việt cần nhiều bằng chứng, có thể kiểm tra nguồn của từng số liệu và đo được lợi ích của agent. [GitHub issue #22](https://github.com/hallupi1402/The_smart_analyst-Hyena/issues/22) · [Roadmap Hyena V2](../Hyena_V2_Upgrade_Plan.md)

## 1. Đầu ra mong đợi

| Người xem | Đầu ra | Điều kiện nghiệm thu |
|---|---|---|
| Người dùng API | Câu trả lời, danh sách nguồn và chi tiết phép tính khi có | Truy được từng giá trị đầu vào về đúng tài liệu, trang, kỳ và đơn vị. Nếu thiếu hoặc mâu thuẫn bằng chứng thì nêu rõ phần thiếu hoặc mâu thuẫn. |
| Người phát triển | Ba chế độ `direct`, `agent`, `adaptive` và trace theo request | Ép chạy được từng chế độ để so sánh. Trace cho thấy đã tìm gì, vì sao tìm tiếp hoặc dừng, số lượt, latency và usage. |
| Người đánh giá | Bộ câu hỏi đã review và báo cáo thực nghiệm có manifest, kết quả từng câu và bảng tổng hợp | Có mẫu số, phiên bản nhãn, cấu hình và chênh lệch cho từng phép so sánh. Có thể truy từ điểm tổng về các câu thay đổi kết quả. |
| Người đọc portfolio | Bullet tiếng Anh cho những đóng góp đã đo | Mỗi bullet dẫn được về một hàng trong báo cáo, có baseline đối chứng và số mẫu. |

## 2. Mốc so sánh và dữ liệu

E0 lịch sử nằm trong `issue_5_scoring_bundle/runs/baseline_20261213_112715_036837/`, chạy revision `9c11ee2d…`, dense retrieval, heuristic reranker và cache tắt. Commit `81fc8f0` là mốc code của nhánh triển khai. Hai revision phục vụ hai mục đích khác nhau. [Mô tả bundle](../../issue_5_scoring_bundle/README.md)

| Profile mặc định | FPT dev | VCBS holdout |
|---|---:|---:|
| Recall@10 | 95,00% trên 90 câu có đáp án | 82,42% trên 91 câu có đáp án |
| Recall@5 | 88,89% | 75,82% |
| Generation pass theo scorer cũ | 72/100 | 66/100 |
| P95 generation | 5,74 s | 5,30 s |

Giữ snapshot E0 và đầu vào gốc để truy vết. Bắt đầu bằng một nhóm nhỏ câu nhiều phần, hai kỳ và câu thiếu bằng chứng trên FPT để phát triển luồng. Dùng VCBS để xác nhận sau khi chốt cấu hình. Dữ liệu hiện có chủ yếu gắn nhãn theo modality. Chỉ báo cáo complex QA trên nhóm đã review với tiêu chí rõ: có nhiều thông tin bắt buộc, nhiều nguồn cần kết hợp hoặc cần phép tính từ ít nhất hai giá trị có nguồn. Câu cross-document cần có nhãn nguồn cho từng tài liệu và chỉ tính khi có đủ mẫu phù hợp.

Mỗi case review ghi ID, câu hỏi, đáp án hoặc lý do thiếu bằng chứng, các ý bắt buộc, tài liệu/trang/modality, hàng và cột nếu xác định được, kỳ, đơn vị và dung sai nếu câu hỏi yêu cầu làm tròn. Sửa nhãn có bằng chứng trực tiếp từ PDF trong phiên bản riêng. Với `vcbs_auto_155`, ghi nhận trang 1 có mục “Diễn biến giá” và xác minh vùng hỗ trợ so sánh FPT với VNindex trước khi chốt nhãn. Tái chấm output E0 đã lưu khi artifact có đủ thông tin. Với câu mới hoặc output thiếu dữ liệu để chấm, chạy `direct` trên cùng câu và ghi revision thực tế trong manifest.

## 3. Luồng xử lý

```mermaid
flowchart TD
    Q[Câu hỏi và filter] --> R{Chế độ chạy}
    R -->|direct hoặc adaptive với câu đơn giản| D[Direct RAG hiện có]
    R -->|agent hoặc adaptive với câu phức tạp| P[Xác định bằng chứng cần tìm]
    P --> T[Truy xuất text, bảng hoặc caption ảnh]
    T --> V{Bằng chứng đủ và nhất quán?}
    V -->|Thiếu và còn lượt| T
    V -->|Thiếu, xung đột hoặc hết ngân sách| A[Nêu phần thiếu hoặc mâu thuẫn]
    V -->|Đủ| C[Tính nếu cần và gắn citation]
    C --> B[Trả lời từ bằng chứng đã đối chiếu]
```

### Bước 1 — Agent truy xuất có giới hạn

- Tích hợp ở `RAGEngine`, tái sử dụng `QueryAnalyzer`, `MultiCollectionRetriever` và `ContextBuilder`. Thử trước qua API trả JSON. Bổ sung mode qua request, dùng `direct` làm mặc định ban đầu để giữ hành vi cho client hiện có. Streaming cần hành vi và phép kiểm tra riêng nếu mở mode agent qua endpoint đó.
- Lập danh sách bằng chứng cần tìm theo chỉ tiêu, kỳ, phạm vi báo cáo và modality. Giữ filter người dùng trong mọi truy vấn con. Gộp kết quả theo ID bằng chứng và lưu quan hệ giữa mỗi kết quả với câu hỏi con.
- Đề xuất ngân sách MVP tối đa **2 vòng và 4 lời gọi retrieval mỗi request**. Vòng hai chỉ tìm phần còn thiếu, với modality hoặc từ khóa phù hợp. Dừng khi đủ bằng chứng, kết quả lặp, hết lượt hoặc chạm timeout. Ghi riêng lỗi tool và quyết định thiếu bằng chứng. Các ngưỡng này được chốt trên dev trước khi đo holdout.
- **Đầu ra kiểm tra được:** một case cho thấy vòng hai tìm đúng bằng chứng còn thiếu, một case dừng ngay sau vòng đầu, một case hết ngân sách và trả lý do. Trace thể hiện đúng filter và số lượt thực tế.

### Bước 2 — Tính toán và xác minh nguồn

- Dùng table resolver hiện có để tìm ô theo chỉ tiêu và kỳ. Đầu vào calculator gồm giá trị, kiểu đơn vị, công ty, kỳ, phạm vi và ID bằng chứng. Dùng `Decimal`, chuẩn hóa đơn vị trước khi tính và làm tròn ở bước hiển thị. Khi cách đọc dấu phân cách hoặc đơn vị còn mơ hồ, coi giá trị đó là chưa xác minh.
- Hỗ trợ tra giá trị, chênh lệch tuyệt đối và YoY trong MVP. YoY dùng `(kỳ hiện tại − kỳ trước) / kỳ trước × 100`, yêu cầu hai kỳ tương đương và mẫu số khác 0. Xử lý trường hợp số âm theo định nghĩa chốt cùng nhãn benchmark. Thiếu định nghĩa cho trường hợp mơ hồ thì trả lý do. Phân biệt phần trăm với điểm phần trăm và quý với lũy kế.
- Xác minh từng giá trị cùng nguồn trước khi sinh câu trả lời. Với kết quả tính, trích nguồn cho cả hai đầu vào. Cho phép trả lời phần đã có bằng chứng và nêu rõ phần chưa thể kết luận. Nếu hai nguồn cùng phạm vi cho giá trị khác nhau mà chưa giải thích được, đưa ra trạng thái mâu thuẫn.
- **Đầu ra kiểm tra được:** response mẫu gồm `answer`, `sources` và chi tiết phép tính có công thức, đầu vào, kỳ, đơn vị, trang và kết quả. Kiểm tra ít nhất các trường hợp nhầm quý với lũy kế, khác đơn vị, mẫu số 0, nguồn mâu thuẫn và thiếu nguồn.

### Bước 3 — Đo retrieval rồi quyết định thêm visual

- So dense với dense+sparse/RRF hiện có trên FPT dev và giữ cùng filter, danh sách câu hỏi, reranker và giới hạn kết quả. Kiểm tra riêng nhóm text, table và image để thấy nhóm nào được lợi hoặc giảm điểm.
- Nếu pilot trên dev cho thấy bằng chứng trong ảnh gốc có thể bù điểm yếu của caption, thử thêm ranking từ ảnh trang. So sánh dense, dense+sparse, rồi dense+sparse+visual ở **cùng cấp trang**, khử trùng theo tài liệu và trang trước khi tính Recall@5. Nếu thử multimodal reranker, đo thêm một cấu hình với cùng tập ứng viên đầu vào. Điểm cấp trang được báo riêng với điểm cấp chunk của E0.
- **Đầu ra kiểm tra được:** bảng có Recall@5, MRR, P95, số câu và delta theo nhóm. Ghi rõ `caption retrieval`, `visual pilot` hay `visual tích hợp API` theo trạng thái thực tế. Nếu visual dừng ở pilot, giao kết quả pilot và quyết định tích hợp dựa trên số liệu.

### Bước 4 — Adaptive routing và chi phí

- Route câu tra cứu đơn giản sang `direct`. Route câu nhiều kỳ, nhiều phần hoặc cần phép tính sang `agent`. Chốt quy tắc trên dev, sau đó dùng nguyên cấu hình cho holdout. Giữ chế độ ép `agent` để làm đối chứng.
- Dùng `RAGTrace` ghi mode, lý do route, số tool calls, lý do dừng, latency toàn request và usage theo bước. Cộng chi phí ước tính từ các lời gọi model trong phạm vi đo, gồm phân tích/định tuyến, embedding, vision và generation khi được gọi. Ghi tỷ lệ request có usage đầy đủ và trạng thái `unknown` nếu thiếu.
- **Đầu ra kiểm tra được:** bảng `adaptive` và `always-agentic` trên cùng tập câu hỏi có cả câu đơn giản lẫn phức tạp, gồm accuracy, latency trung bình/P95, token và chi phí ước tính. Chốt mức giảm chất lượng chấp nhận được trên dev trước khi chạy holdout. Báo số câu đổi từ đúng sang sai và ngược lại.

## 4. Báo cáo thực nghiệm và số liệu cho hồ sơ

| Đóng góp | Đối chứng | Số cần báo |
|---|---|---|
| Agent cho câu phức tạp | `direct` → `agent`, cùng retrieval và scorer | Số câu đúng và đủ evidence trên tổng N, tỷ lệ từng mode, chênh lệch điểm phần trăm và số tool calls |
| Hybrid retrieval | Dense → dense+sparse → thêm visual nếu đã thử | Recall@5 theo evidence, MRR, P95, mẫu số theo nhóm và cấp đánh giá |
| Công cụ tài chính và xác minh | Agent trước → sau calculator/verifier, cùng câu và cấu hình | Số lỗi giá trị/kỳ/đơn vị, tỷ lệ claim có citation hỗ trợ qua review, tỷ lệ phản hồi đúng khi thiếu evidence |
| Adaptive routing | Always-agentic → adaptive, cùng agent và cache tắt | Accuracy, latency trung bình/P95, tokens và cost/query cùng tỷ lệ thu thập usage |

Recall@5 là tỷ lệ các đơn vị evidence chuẩn được tìm trong top 5, lấy trung bình theo câu có đáp án. Complex QA pass yêu cầu đúng mọi ý bắt buộc và có đủ evidence. Review citation theo claim, kiểm tra rằng nguồn được trích thực sự hỗ trợ claim. Báo delta accuracy và recall bằng **điểm phần trăm**. Báo giảm lỗi, latency và cost bằng `(giá trị trước − giá trị sau) / giá trị trước × 100%` khi mẫu số dương và dữ liệu so sánh đủ.

Mỗi lượt chạy lưu manifest (revision, hash dữ liệu, phiên bản scorer, model/prompt, mode, cache, cấu hình), kết quả theo câu và summary tổng hợp. Đặt artifacts dưới `issue_5_scoring_bundle/runs/`; báo cáo trong thư mục tài liệu chỉ cần bảng tổng hợp và đường dẫn run. Dùng FPT cho thử nghiệm nhanh và chạy holdout sau khi chốt thay đổi để giảm số lượt đo. Các phép so sánh dùng cùng case ID, nhãn, scorer và model. Nếu so latency hoặc cost, giữ cùng điều kiện chạy và nêu số lượt đo.

## 5. Checklist bàn giao

- [ ] Chạy được `direct`, `agent` và `adaptive` qua API JSON với bộ câu hỏi mẫu.
- [ ] Xác nhận vòng truy xuất bổ sung, giới hạn lượt, giữ filter và hành vi khi tool lỗi.
- [ ] Trình diễn một phép tính có nguồn cho từng đầu vào và một câu thiếu bằng chứng được xử lý đúng.
- [ ] Lưu trace, manifest, kết quả theo câu và bảng tổng hợp cho các cấu hình đã chạy.
- [ ] Viết bullet hồ sơ có số đo đã xác nhận. Ghi rõ phạm vi corpus, mẫu số và tình trạng pilot nếu có.

**Lát cắt triển khai đầu tiên** là hoàn thành luồng `agent` qua API JSON cho một câu hỏi FPT cần hai bằng chứng, có trace chứng minh vòng hai bổ sung phần thiếu và một case dừng khi hết ngân sách. Đây là mốc đầu tiên có thể demo trước khi mở rộng sang calculator, visual và routing.
