from backend.app.core.generation.table_value_resolver import resolve_table_value


TABLE = """| Tiêu chí | Q4.2024 | Q4.2025 | % YOY | Lũy kế 2024 | Lũy kế 2025 |
| --- | --- | --- | --- | --- | --- |
| Doanh thu QT | 11,146 | 13,525 | +21.3% | 30,952 | 35,382 |
| - Châu Âu | 702 | 1,065 | +52% | 2,636 | 3,593 |"""


def test_resolves_annual_cell_instead_of_quarter_cell():
    result = resolve_table_value(
        "Doanh thu mảng Công nghệ tại thị trường Châu Âu trong năm 2025 là bao nhiêu?",
        TABLE,
        table_title="Tóm tắt biến động kinh doanh mảng Công nghệ tại thị trường Quốc tế",
    )

    assert result is not None
    assert result["row_label"] == "Doanh thu QT Châu Âu"
    assert result["column"] == "Lũy kế 2025"
    assert result["value"] == "3,593"


def test_resolves_quarter_cell_when_quarter_is_asked():
    result = resolve_table_value(
        "Doanh thu mảng Công nghệ tại thị trường Châu Âu trong Q4/2025 là bao nhiêu?",
        TABLE,
        table_title="Tóm tắt biến động kinh doanh mảng Công nghệ tại thị trường Quốc tế",
    )

    assert result is not None
    assert result["column"] == "Q4.2025"
    assert result["value"] == "1,065"


def test_resolves_annual_pretax_margin_alias():
    table = """| Tiêu chí | Q4.2025 | Lũy kế 2025 |
| --- | --- | --- |
| Biên LNTT | 14.2% | 15.4% |"""

    result = resolve_table_value(
        "Biên lợi nhuận trước thuế của FPT trong năm 2025 là bao nhiêu?",
        table,
        document_year=2025,
    )

    assert result is not None
    assert result["column"] == "Lũy kế 2025"
    assert result["value"] == "15.4%"


def test_returns_none_when_table_does_not_have_requested_period():
    assert resolve_table_value("Doanh thu trong năm 2026 là bao nhiêu?", TABLE) is None


def test_uses_table_title_to_match_requested_business_segment():
    table = """| Chỉ tiêu | 2026F |
| --- | --- |
| LNST | 4,199 |"""

    assert resolve_table_value(
        "LNST dự phóng mảng Viễn thông năm 2026F là bao nhiêu?",
        table,
        table_title="Dự phóng KQKD mảng Viễn thông",
    )["value"] == "4,199"
    assert resolve_table_value(
        "LNST dự phóng mảng Viễn thông năm 2026F là bao nhiêu?",
        table,
        table_title="Dự phóng KQKD toàn tập đoàn",
    ) is None


def test_resolves_current_year_column_in_a_multilevel_financial_table():
    table = """| | | Thuyết minh | Quý IV | | Lũy kế từ đầu năm | |
| --- | --- | --- | --- | --- | --- | --- |
| | | | Năm nay<br/>Triệu VND | Năm trước<br/>Triệu VND | Năm nay<br/>Triệu VND | Năm trước<br/>Triệu VND |
| 1 | Thu nhập lãi thuần | 1 | 16.000 | 13.000 | 58.674.375 | 52.100.000 |"""

    result = resolve_table_value(
        "Lũy kế cả năm 2025, thu nhập lãi thuần là bao nhiêu?",
        table,
        document_year=2025,
    )

    assert result is not None
    assert "Lũy kế từ đầu năm Năm nay" in result["column"]
    assert result["row_label"] == "Thu nhập lãi thuần"
    assert result["value"] == "58.674.375"


def test_normalizes_vietnamese_d_stroke_in_metric_labels():
    table = """| | Chỉ tiêu | Năm kết thúc 31/12/2025 |
| --- | --- | --- |
| I | Tiền thuần từ hoạt động kinh doanh | 115.341.217 |"""

    result = resolve_table_value(
        "Năm 2025, tiền thuần từ hoạt động kinh doanh là bao nhiêu?",
        table,
        document_year=2025,
    )

    assert result is not None
    assert result["row_label"] == "Tiền thuần từ hoạt động kinh doanh"
    assert result["value"] == "115.341.217"


def test_ignores_roman_row_number_before_metric_label():
    table = """| | Chỉ tiêu | Năm kết thúc 31/12/2025 |
| --- | --- | --- |
| VI | Tiền và các khoản tương đương tiền tại thời điểm cuối kỳ | 540.799.468 |"""

    result = resolve_table_value(
        "Số dư tiền và các khoản tương đương tiền tại cuối năm 2025 là bao nhiêu?",
        table,
        document_year=2025,
    )

    assert result is not None
    assert result["value"] == "540.799.468"


def test_prefers_primary_statement_row_over_same_label_detail_row():
    table = """| | Chỉ tiêu | Thuyết minh | 31/12/2025 Triệu VND |
| --- | --- | --- | --- |
| VI | Cho vay khách hàng | | 1.648.557.141 |
| 1 | Cho vay khách hàng | 8 | 1.673.525.675 |
| 2 | Dự phòng rủi ro cho vay khách hàng | 9 | (24.968.534) |"""

    result = resolve_table_value(
        "Giá trị cho vay khách hàng trên bảng cân đối kế toán hợp nhất tại ngày 31/12/2025 là bao nhiêu?",
        table,
        table_title="Bảng cân đối kế toán hợp nhất",
        document_year=2025,
    )

    assert result is not None
    assert result["value"] == "1.648.557.141"
    assert result["row_label"] == "Cho vay khách hàng"
