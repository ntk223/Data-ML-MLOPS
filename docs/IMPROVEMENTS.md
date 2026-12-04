# Pipeline và evaluation sau cải thiện

```bash
pip install -r requirements-dev.txt
pip install -e . --no-deps
python -m learnguard.pipeline --data-dir data/oulad/archive --artifacts-dir artifacts --run-id demo-unique-id
```

Mặc định train Logistic; chọn `--model xgboost` để dùng XGBoost. Workflow chạy ingestion → snapshot cutoff 27 → leakage → quality/data gate → preprocessing/train/ML gate → validation scoring → kiểm tra manifest. Artifact nằm trong `artifacts/pipeline-runs/<run-id>`. Run-id đã tồn tại bị từ chối để không ghi đè. Khi stage lỗi, pipeline dừng, ghi pipeline-report.json và CLI trả exit 1. Mỗi stage tiếp theo chỉ chạy sau khi stage trước thành công. Chạy lại dùng ID mới; đây chưa phải resumable scheduler.

Scoring demo chỉ validation, dùng threshold top-20% tính trên validation, không ghi PostgreSQL và không công bố production release. Muốn promote/ghi DB phải theo governance/release runbook hiện có; workflow demo không thay thế cơ chế đó. Quality/leakage kiểm tra toàn snapshot nhưng không dùng holdout để lựa chọn model hoặc threshold.

Evaluation: canonical citation được đọc từ raw_feature_name nếu có, hoặc feature_name; allowed evidence gồm top_signals và raw features thực sự cấp cho LLM. Feature không có trong evidence vẫn fail. Toàn bộ check skipped không còn là pass; evaluate CLI trả 2 khi một subject không được thực thi. Drift/baseline skip vẫn cần được ghi rõ, và promotion phải xác nhận required checks thay vì chỉ xem exit code.

CI dùng schema DB riêng và fixture synthetic; không có raw OULAD trong Git. Bộ test PostgreSQL reader tắt judge bằng judge_sample=0 để không gọi provider bên ngoài. Artifact benchmark/holdout đã có vẫn phải được mô tả đúng lịch sử sử dụng, không coi validation benchmark mới là test độc lập.

Fairness gate đo theo gender/disability/region/module/presentation ở cả ngưỡng 0,5 và top-20% validation, báo WARN theo chênh lệch FNR lớn nhất trong các slice đủ mẫu. Điều này không phải kết luận nguyên nhân hoặc phân biệt đối xử; cần người phân tích xem thêm case mix.

## Suy luận lại một hồ sơ theo yêu cầu

Đã bổ sung worker `learnguard.ml.rescore`: nhận khóa giả danh và ngưỡng hiện
hành từ backend, đọc dữ liệu phục vụ ngày 27, xác minh model/preprocessor bằng
snapshot huấn luyện gốc rồi dự đoán và giải thích một dòng. Không train lại,
không fit lại bộ xử lý, không ghi DB hay gọi LLM. Đầu ra giữ sáu thống kê học
tập được phép xuất và tối đa năm tín hiệu theo cùng cách với batch scoring.

Ba kiểm thử local với artifact XGBoost đã đạt: kết quả xác định, loại mốc ngày
sai/hồ sơ không có/ngưỡng không hợp lệ, và nhận đặc trưng phục vụ cập nhật trong
khi giữ nguyên model. Xem `tests/test_rescore.py` và hợp đồng bổ sung M5. Việc
lưu sau xác nhận thuộc backend, với lịch sử và khóa giao dịch trong bảng riêng.
