import fitz

from backend.app.core.ingestion.table_processor import TableProcessor


def test_native_pdf_rows_correct_shifted_markdown_labels():
    document = fitz.open()
    page = document.new_page(width=600, height=300)
    page.insert_text((24, 100), "Japan")
    page.insert_text((110, 100), "12,325")
    page.insert_text((164, 100), "15,452")
    page.insert_text((210, 100), "+25.4%")
    page.insert_text((24, 122), "United States")
    page.insert_text((110, 122), "7,751")
    page.insert_text((164, 122), "8,163")
    page.insert_text((210, 122), "+5.3%")

    processor = TableProcessor()
    native_rows = processor._extract_native_rows(page)
    markdown = """| Region | 2024 | 2025 | YOY |
| --- | --- | --- | --- |
| Technology growth | 12,325 | 15,452 | +25.4% |
| Japan | 7,751 | 8,163 | +5.3% |"""

    corrected = processor._align_row_labels(markdown, native_rows)

    assert "| Japan | 12,325 | 15,452 | +25.4% |" in corrected
    assert "| United States | 7,751 | 8,163 | +5.3% |" in corrected
    document.close()


def test_table_extraction_keeps_last_row_without_trailing_newline():
    markdown = """| Region | Revenue |
| --- | --- |
| Japan | 15,452 |"""

    tables = TableProcessor()._extract_tables_from_markdown(markdown)

    assert len(tables) == 1
    assert "| Japan | 15,452 |" in tables[0]


def test_infer_title_prefers_report_heading_over_nearby_legal_boilerplate():
    table = """| Chỉ tiêu | 2025 |
| --- | --- |
| Tổng tài sản | 2.441.928.945 |"""
    full_text = (
        "Báo cáo tình hình tài chính hợp nhất\n"
        "Mẫu B02a/TCTD-HN\n"
        "(Ban hành theo Thông tư 49/2014/TT-NHNN của Ngân hàng Nhà nước)\n"
        f"{table}"
    )

    title = TableProcessor()._infer_title(table, full_text)

    assert title == "Báo cáo tình hình tài chính hợp nhất"
