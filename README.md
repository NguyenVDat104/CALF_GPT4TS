---
title: CALF Studio
sdk: docker
app_port: 7860
---

# CALF Studio

Dự báo chuỗi thời gian bằng GPT4TS/CALF. Dashboard FastAPI đọc các tệp CSV có sẵn và các lần chạy trong `checkpoints/`. Naive giữ nguyên giá trị cuối của lịch sử và là mốc đối chiếu có sẵn trong dự án.

![Dashboard CALF](assets/calf-studio.png)

## Trình diễn BTC/USDT và ETH/USDT

Chọn một trong năm nút thị trường phía trên biểu đồ. Giao diện tự chọn cột `close`, nạp đúng mô hình và cập nhật độ dài lịch sử, thời gian dự báo và báo cáo. Mỗi mô hình có trọng số và bộ chuẩn hóa riêng. Bảng dưới dùng MAE tính bằng USDT trên các cửa sổ test không chồng lấn của từng khung.

| Cặp và khung nến | Số nến | Lịch sử → dự báo | Cửa sổ test | MAE CALF | MAE Naive |
|---|---:|---:|---:|---:|---:|
| BTC/USDT 15 phút | 70.177 | 96 → 96 | 146 | 1.054,22 | 982,15 |
| BTC/USDT 1 giờ | 17.544 | 96 → 24 | 146 | 1.419,25 | 1.022,94 |
| BTC/USDT 4 giờ | 4.386 | 42 → 6 | 146 | 1.465,52 | 1.114,04 |
| BTC/USDT 1 ngày | 731 | 28 → 7 | 20 | 3.883,53 | 3.034,62 |
| ETH/USDT 1 giờ | 17.544 | 96 → 24 | 146 | 87,62 | 58,82 |

Các tệp mới trong `datasets/demo/` dùng nến đủ kỳ từ đầu 2024 đến hết 2025 theo UTC. Ba khung BTC gộp từ nến 15 phút, bỏ nến lẻ lúc 00:00 ngày 01/01/2026. ETH dùng [kho nến Spot của Binance](https://data.binance.vision/?prefix=data/spot/monthly/klines/ETHUSDT/1h/). Naive có MAE thấp hơn CALF ở cả năm cấu hình. Các khung trong ngày dự báo 24 giờ, khung ngày dự báo 7 ngày.

### Ví dụ với BTC/USDT 15 phút

**Nhận biết chế độ.** Nhãn **ONNX Runtime** hoặc **PyTorch** cho biết máy chủ có thể chạy CALF trực tiếp. Khi không có trọng số, **CALF · Kết quả đã lưu** cho phép xem hai lần chạy thật đã xuất bằng `python record_demo.py`. Khi đó chọn **Xem kết quả đã lưu** thay cho **Chạy dự báo**. API dự báo CALF vẫn trả HTTP 409 nếu thiếu mô hình. Naive chạy trực tiếp ở cả hai chế độ.

1. Mở [CALF Studio trên Render](https://calf-gpt4ts.onrender.com/) hoặc bản chạy trên máy. Nhấn **Đặt lại** để chọn lại cột `close`, 96 nến lịch sử và 96 nến dự báo. Kiểm tra tên mô hình và bộ suy luận dưới ô **Mô hình**.
2. Ở **Kiểm thử lịch sử**, so sánh dự báo CALF với giá đóng cửa thật và đường Naive. Bật thêm Teacher hoặc dải sai số 95% ở chú thích biểu đồ. Cửa sổ cuối có MAE khoảng 419,39 USDT với CALF.
3. Mở **Đánh giá** để xem 146 cửa sổ test. Chỉ số ở đây tổng hợp nhiều giai đoạn nên khác chỉ số của riêng cửa sổ cuối. Naive có MAE thấp hơn trên tập test này.
4. Chọn **Dự báo tương lai** và **Chạy dự báo**. CSV lưu nến 15 phút từ [Binance Spot](https://github.com/binance/binance-public-data) tới 00:00 UTC ngày 01/01/2026. Dự báo bao phủ 00:15 ngày 01/01 đến 00:00 ngày 02/01/2026 UTC. Đây là 24 giờ sau mốc cuối tệp, không phải giá trực tuyến.
5. Chọn **Xuất CSV** để lưu bảng đang xem. CSV tải lên máy chủ có thể được người khác xem. Chỉ dùng dữ liệu công khai. Biến hoặc tệp chưa có mô hình phù hợp chỉ dùng được Naive.

## Chạy tại máy

Chạy từ thư mục chứa `run.py` với Python 3.11. Web dùng ONNX Runtime trên CPU khi có gói demo. Nếu có checkpoint PyTorch cục bộ cùng cấu hình, máy chủ ưu tiên checkpoint đó. Để dùng checkpoint gốc hoặc huấn luyện, cài `requirements-train.txt` và tải tệp PCA qua Git LFS.

```powershell
python -m pip install -r requirements.txt
python -m uvicorn server:app --host 127.0.0.1 --port 8017
```

Mở [CALF Studio](http://127.0.0.1:8017) hoặc [tài liệu API](http://127.0.0.1:8017/docs). Giao diện tự kiểm thử cửa sổ cuối khi có checkpoint tương thích. Đổi biến hoặc chế độ rồi nhấn **Chạy dự báo**. Tab **Đánh giá** hiển thị báo cáo trên nhiều cửa sổ. Có thể xuất từng bảng ra CSV.

## Tái lập lần chạy BTCUSDT

```powershell
python -m pip install -r requirements-train.txt
git lfs pull --include="wte_pca_500.pt"
python -u run.py --task_name long_term_forecast --is_training 1 --model_id BTC15_ori --model GPT4TS --data custom --root_path datasets/custom --data_path BTCUSDT_15m_calf.csv --target close --features S --freq 15min --seq_len 96 --pred_len 96 --label_len 0 --backbone dinov3 --dinov3_pretrained 0 --dinov3_layers 1 --encoder pca --distill_loss cosine --batch_size 16 --window_stride 96 --num_workers 0 --train_epochs 3 --log_fine_name results_btc.txt
python forecasting.py
```

Lệnh đầu huấn luyện lại khi chưa có checkpoint. Dùng `--is_training 0` để nạp bản tốt nhất và kiểm tra lại, hoặc thêm `--resume` và tăng tổng số epoch khi có `last.pth`. Đặt model_id khác cho thí nghiệm khác để tránh trùng thư mục. Lệnh thứ hai tính báo cáo cho các lần chạy custom tương thích trong thư mục mặc định.

- `checkpoint.pth` chứa tham số có MSE validation thấp nhất. `last.pth` lưu trạng thái cuối, optimizer, scheduler và RNG của PyTorch.
- `config.json` lưu cấu hình, thứ tự biến, scaler và SHA-256 của CSV. Khi so sánh, cả LF và CRLF được chấp nhận. Nếu giá trị trong CSV thay đổi, checkpoint này không còn được chọn tự động.
- `history.json` lưu loss train và MSE validation. `metrics.json` dùng thang chuẩn hóa. `evaluation.json` dùng đơn vị gốc.
- Chỉ dùng checkpoint và embedding cục bộ đáng tin cậy. Git bỏ qua thư mục `checkpoints/`.

## Tái lập bốn mô hình bổ sung

Sau khi cài thư viện huấn luyện và tải PCA, chạy các lệnh dưới đây. Bước đầu chỉ cần khi muốn dựng lại CSV, cần Internet để tải ETH và kiểm tra SHA-256 của từng tệp tháng. Dữ liệu và trọng số ONNX đã có trong repo, web không cần chạy lại ba lệnh này.

```powershell
python prepare_markets.py
python train_markets.py
python export_demo.py --markets
```

Bốn mô hình dùng CustomDINOv3ViT với chiều ẩn 192 và cross-attention nhận đủ 768 chiều PCA. Từng mô hình học 3 epoch trên CPU với seed 2021, chọn checkpoint theo MSE validation, rồi xuất ra thư mục riêng dưới `demo/`. Cấu hình nằm trong `markets.py`. Lệnh xuất so sánh cả hai đầu ra với PyTorch trước khi lưu. Khi gọi `POST /api/forecast`, chỉ cần gửi ví dụ `{"dataset":"ETHUSDT_1h_calf.csv","mode":"future"}`. Nếu chỉ định độ dài khác cấu hình, API từ chối dùng sai checkpoint.

## Gói suy luận cho Render

Chạy `python export_demo.py` sau khi huấn luyện để xuất hai đầu ra CALF và Teacher. Script kiểm tra mô hình ONNX với PyTorch trên 146 cửa sổ test, cửa sổ cuối và cửa sổ sau mốc cuối. Sau đó script tính lại báo cáo cho bản ONNX. Gói gồm `model.onnx`, `config.json` và `evaluation.json` trong `demo/BTC15_ori/`. Đặt `CALF_DEMO_DIR` để dùng thư mục khác chứa cả ba tệp. Không lưu trọng số trong `frontend/`.

Render chạy một tiến trình Uvicorn theo `render.yaml` hoặc dùng Dockerfile. Kiểm tra `GET /api/series` có mô hình với `runtime=onnx`, sau đó gửi `POST /api/forecast` với JSON `{"backbone":"dinov3"}`. Kết quả phải có 96 điểm và `checkpoint=BTC15_ori`. Chỉ kiểm tra `/health` chưa đủ để xác nhận suy luận hoạt động.

Repo và Docker image phân phối công khai bản ONNX của BTC15_ori. Không cần tải checkpoint PyTorch khi chạy demo. Để dùng mô hình riêng, gắn thư mục chứa ba tệp tại đường dẫn riêng trên máy chủ và đặt `CALF_DEMO_DIR` bằng đường dẫn đó. Tệp `demo/btc-report.json` chỉ chứa kết quả và thông tin đánh giá.

## Kết quả đo trên CPU

Dữ liệu gốc `datasets/custom/BTCUSDT_15m_calf.csv` có 70.177 dòng. Dùng cột close, 96 bước lịch sử và 96 bước dự báo. Chia theo thời gian 70% train, khoảng 10% validation và 20% test. Scaler chỉ fit trên train. Cửa sổ dịch 96 bước, seed 2021, 3 epoch, batch 16. Không dùng nhãn tương lai để tạo dự báo.

| Phương pháp | MAE (USDT) | RMSE (USDT) | MAPE |
|---|---:|---:|---:|
| CALF, CustomDINOv3ViT + PCA | 1.054,22 | 1.563,83 | 1,015% |
| Naive | 982,15 | 1.421,01 | 0,945% |

Trên 146 cửa sổ test không chồng lấn, Naive có sai số thấp hơn. Độ chính xác hướng đi của CALF là 49,73%, tính theo dấu biến thiên giữa các bước trong từng cửa sổ. MAPE bỏ qua giá trị thật bằng 0. Dải sai số dùng phân vị 95% của sai số tuyệt đối trên 73 cửa sổ validation, chung cho các bước. Độ phủ test là 93,96%. Validation cũng dùng chọn checkpoint, nên đây là dải thực nghiệm.

## Kiến trúc và phạm vi

- `models/GPT4TS.py` chuẩn hóa từng cửa sổ, chiếu lịch sử từng biến thành token và dùng cross-attention với `wte_pca_500.pt`. Hai nhánh dùng cùng loại backbone. Loss kết hợp sai số dự báo, đầu ra hai nhánh và đặc trưng trung gian.
- Cấu hình trên dùng một block mỗi nhánh của CustomDINOv3ViT khởi tạo ngẫu nhiên trong repo. Cả hai nhánh cùng học. Đường Teacher là đầu ra nhánh căn chỉnh. Thí nghiệm này chưa đánh giá DINO pretrained của Meta hay GPT-2.
- `--backbone gpt2` dùng GPT-2 ở cả hai nhánh. `--lora` bật LoRA cho nhánh thời gian. Cần trọng số GPT-2 và thư viện phù hợp. `--dinov3_pretrained 1` yêu cầu backbone chấp nhận inputs_embeds, báo lỗi nếu không tương thích. Web hiện hỗ trợ checkpoint custom của GPT-2 và DINO tự train.
- `/api/series` cung cấp tối đa 4.096 điểm cuối để vẽ. `/api/forecast` chạy backtest trên cửa sổ cuối hoặc future sau mốc cuối CSV. Future không có ground truth và chỉ số. CSV tải lên tối đa 16 MiB, ít nhất 16 dòng, cột date tăng dần và các cột còn lại là số hữu hạn. Không ghi đè tên cũ.

## Kiểm thử và Docker

```powershell
python -m pip install pytest httpx
python -m pytest tests test_server.py -q
docker build -t calf-studio .
docker run --rm -p 127.0.0.1:7860:7860 calf-studio
```

Docker mặc định chỉ dùng ONNX Runtime. Nếu cần chạy checkpoint DINO gốc, build với `--build-arg WITH_CALF=1`, bảo đảm đã tải tệp PCA và gắn thư mục `checkpoints` tại `/app/checkpoints` ở chế độ chỉ đọc.


## References

If this repository or the DINO-V3 distillation extension assists your research or commercial application, please cite:

```bibtex
@article{liu2024taming,
  title={Taming Pre-trained LLMs for Generalised Time Series Forecasting via Cross-modal Knowledge Distillation}, 
  author={Liu, Peiyuan and Guo, Hang and Dai, Tao and Li, Naiqi and Bao, Jigang and Ren, Xudong and Jiang, Yong and Xia, Shu-Tao},
  journal={arXiv preprint arXiv:2403.07300},
  year={2024}
}

@article{oquab2023dinov2,
  title={DINOv2: Learning Robust Visual Features without Supervision},
  author={Oquab, Maxime and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and Vo, Huy and Szafraniec, Marc and Khalidov, Vasil and Fernandez, Pierre and Haziza, Daniel and Massa, Francisco and El-Nouby, Alaaeldin and others},
  journal={arXiv preprint arXiv:2304.07193},
  year={2023}
}
```

### 9.3 Acknowledgements
- **Meta AI Research**: Pretrained foundation models [DINO-V2 / DINO-V3](https://github.com/facebookresearch/dinov2).
- **CALF & GPT4TS Authors**: Seminal cross-modal distillation methodology for time series.
- **Autoformer & PatchTST**: Baseline architectures [Autoformer](https://github.com/thuml/Autoformer) and [PatchTST](https://github.com/yuqinie98/PatchTST).
- **Hugging Face**: Transformer model hub and model abstractions.

---
<p align="center">
  <b>CALF Studio &bull; Multimodal Time-Series AI Engine</b><br>
  Developed & Maintained by <a href="https://github.com/NguyenVDat104">Dat Nguyen</a> &bull; Licensed under MIT
</p>
