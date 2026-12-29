# SigLIP 2 Search Service (`siglip-search`)

Microservice tìm kiếm sản phẩm đa phương thức (**Text-to-Image** & **Image-to-Image**) sử dụng **SigLIP 2 (`google/siglip2-so400m-patch14-224`) + LoRA fine-tuned (`best_seed43.pt`)** kết hợp **FAISS `IndexFlatIP`** (Cosine Similarity trên vector chuẩn hóa L2).

## Cấu trúc thư mục

```text
search-service/siglip-search/
├── app/
│   ├── main.py                  # FastAPI entrypoint + lifespan
│   ├── config.py                # Cấu hình Pydantic Settings (.env)
│   ├── api/
│   │   └── routes.py            # REST API endpoints
│   ├── schemas/
│   │   └── search.py            # Pydantic request/response models
│   └── services/
│       ├── model_loader.py      # Nạp SigLIP 2 + LoRA & encode text/image
│       └── search_engine.py     # FAISS IndexFlatIP engine (thread-safe)
├── scripts/
│   └── build_faiss_db.py        # CLI đóng gói dữ liệu sản phẩm thành FAISS DB
├── tests/
│   └── test_api.py              # Unit & API tests (pytest)
├── model/                       # Checkpoint LoRA (best_seed43.pt - gitignored)
├── faiss_db/                    # FAISS index & metadata (gitignored trừ config.json)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Chạy cục bộ (Local)

```bash
cd search-service/siglip-search
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Tạo .env (tùy chọn)
copy .env.example .env

# Chạy FastAPI server (mặc định cổng 8088)
uvicorn app.main:app --host 0.0.0.0 --port 8088
```

Truy cập Swagger UI tại: `http://localhost:8088/docs`

## Chạy bằng Docker

```bash
cd search-service/siglip-search
docker compose up --build
```

## Danh sách API Endpoints

| Method | Endpoint | Mô tả |
| --- | --- | --- |
| `GET` | `/health` | Kiểm tra trạng thái sống & sẵn sàng của service |
| `GET` | `/api/v1/index/info` | Thông tin FAISS index, model, checkpoint, thiết bị |
| `POST` | `/api/v1/search/text` | Tìm kiếm sản phẩm bằng mô tả/từ khóa (hỗ trợ lọc `min_score`, `category`, `store`) |
| `POST` | `/api/v1/search/image` | Tìm kiếm sản phẩm tương đồng bằng upload file ảnh (`multipart/form-data`) |
| `POST` | `/api/v1/search/image-url` | Tìm kiếm sản phẩm tương đồng bằng URL ảnh |
| `POST` | `/api/v1/embeddings/text` | Trích xuất vector embedding (1152 chiều, L2-normalized) từ văn bản |
| `POST` | `/api/v1/embeddings/image` | Trích xuất vector embedding (1152 chiều, L2-normalized) từ ảnh |
| `POST` | `/api/v1/index/add` | Thêm sản phẩm mới (ảnh + metadata) vào FAISS index (hỗ trợ `persist=true`) |
| `POST` | `/api/v1/index/reload` | Nạp lại FAISS index & metadata từ đĩa mà không cần reload model |

### Ví dụ gọi API

**Text-to-Image Search:**
```bash
curl -X POST http://localhost:8088/api/v1/search/text \
  -H "Content-Type: application/json" \
  -d '{"query": "ổ cứng di động western digital 320gb", "top_k": 5}'
```

**Image-to-Image Search:**
```bash
curl -X POST http://localhost:8088/api/v1/search/image \
  -F "file=@sample.jpg" \
  -F "top_k=5"
```

## Đóng gói lại FAISS Database

```bash
python scripts/build_faiss_db.py \
  --csv_path "D:/work-space/Granduatee/Project Siglip2/data/products_vi_with_tags.csv" \
  --img_dir "D:/work-space/Granduatee/Project Siglip2/data/img" \
  --checkpoint model/best_seed43.pt \
  --output_dir faiss_db \
  --batch_size 32
```

## Chạy kiểm thử (Tests)

```bash
pytest -v
```

