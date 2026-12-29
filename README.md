---
title: CALF Studio
sdk: docker
app_port: 7860
---

# CALF Studio

Dự báo chuỗi thời gian bằng GPT4TS/CALF. Dashboard FastAPI đọc các tệp CSV có sẵn và các lần chạy trong `checkpoints/`. Naive giữ nguyên giá trị cuối của lịch sử và là mốc đối chiếu có sẵn trong dự án.

![Dashboard CALF](assets/calf-studio.png)

## Chạy tại máy

Chạy từ thư mục chứa `run.py` với Python 3.10 trở lên. Dùng môi trường riêng cho huấn luyện. Web chỉ cần `requirements.txt` nếu xem dữ liệu và dùng Naive. Phần suy luận CustomDINOv3ViT cần thêm PyTorch. Giữ nguyên tệp PCA tin cậy của repo.

```powershell
python -m pip install -r requirements-train.txt
python -m uvicorn server:app --host 127.0.0.1 --port 8017
```

Mở [CALF Studio](http://127.0.0.1:8017) hoặc [tài liệu API](http://127.0.0.1:8017/docs). Giao diện tự kiểm thử cửa sổ cuối khi có checkpoint tương thích. Đổi biến hoặc chế độ rồi nhấn **Chạy dự báo**. Tab **Đánh giá** hiển thị báo cáo trên nhiều cửa sổ. Có thể xuất từng bảng ra CSV.

## Tái lập lần chạy BTCUSDT

```powershell
python -u run.py --task_name long_term_forecast --is_training 1 --model_id BTC15_ori --model GPT4TS --data custom --root_path datasets/custom --data_path BTCUSDT_15m_calf.csv --target close --features S --freq 15min --seq_len 96 --pred_len 96 --label_len 0 --backbone dinov3 --dinov3_pretrained 0 --dinov3_layers 1 --encoder pca --distill_loss cosine --batch_size 16 --window_stride 96 --num_workers 0 --train_epochs 3 --log_fine_name results_btc.txt
python forecasting.py
```

Lệnh đầu huấn luyện lại khi chưa có checkpoint. Dùng `--is_training 0` để nạp bản tốt nhất và kiểm tra lại, hoặc thêm `--resume` và tăng tổng số epoch khi có `last.pth`. Đặt model_id khác cho thí nghiệm khác để tránh trùng thư mục. Lệnh thứ hai tính báo cáo cho các lần chạy custom tương thích trong thư mục mặc định.

- `checkpoint.pth` chứa tham số có MSE validation thấp nhất. `last.pth` lưu trạng thái cuối, optimizer, scheduler và RNG của PyTorch.
- `config.json` lưu cấu hình, thứ tự biến, scaler và SHA-256 của CSV. Web chỉ nhận đúng tệp, biến và độ dài đã train. Nếu CSV thay đổi, checkpoint này không còn được chọn tự động.
- `history.json` lưu loss train và MSE validation. `metrics.json` dùng thang chuẩn hóa. `evaluation.json` dùng đơn vị gốc.
- Chỉ dùng checkpoint và embedding cục bộ đáng tin cậy. Git bỏ qua thư mục trọng số. Máy khác cần tự train hoặc nhận thư mục chạy tương ứng.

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
docker run --rm -p 7860:7860 -v "${PWD}/checkpoints:/app/checkpoints:ro" calf-studio
```

Bài kiểm tra rò rỉ trên mô hình thật cần checkpoint BTC nói trên và sẽ bỏ qua nếu thiếu. Docker cài PyTorch CPU, không đóng gói checkpoint. Render sử dụng cấu hình web nhẹ nếu chưa gắn trọng số và cài PyTorch. Các báo cáo và ảnh cũ trong repo có thể phản ánh phiên bản mô phỏng trước đây.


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
