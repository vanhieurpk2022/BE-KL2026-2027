# Tài liệu API — SigLIP 2 Search Service (`siglip-search`)

Tài liệu đặc tả REST API cho microservice tìm kiếm sản phẩm đa phương thức (**Text-to-Image** & **Image-to-Image**) sử dụng **SigLIP 2 (`google/siglip2-so400m-patch14-224`) + LoRA fine-tuned** và **FAISS `IndexFlatIP`** (Cosine Similarity trên vector chuẩn hóa L2, 1152 chiều).

---

## 1. Thông tin chung

| Thuộc tính | Giá trị |
| --- | --- |
| **Base URL (Local)** | `http://localhost:8088` |
| **Swagger UI** | `http://localhost:8088/docs` |
| **ReDoc** | `http://localhost:8088/redoc` |
| **OpenAPI Schema** | `http://localhost:8088/openapi.json` |
| **Định dạng dữ liệu** | `application/json`, `multipart/form-data` (cho upload ảnh) |
| **Độ đo tương đồng** | Cosine Similarity (`[-1.0, 1.0]`, càng gần `1.0` càng giống) |

---

## 2. Danh sách Endpoints

| Nhóm | Method | Endpoint | Mô tả |
| --- | --- | --- | --- |
| **System** | `GET` | `/health` | Kiểm tra trạng thái sống & sẵn sàng của service |
| **Index** | `GET` | `/api/v1/index/info` | Thông tin chi tiết FAISS index, model, checkpoint, thiết bị |
| **Search** | `POST` | `/api/v1/search/text` | Tìm kiếm sản phẩm bằng mô tả / từ khóa văn bản |
| **Search** | `POST` | `/api/v1/search/image` | Tìm kiếm sản phẩm tương đồng bằng file ảnh tải lên |
| **Search** | `POST` | `/api/v1/search/image-url` | Tìm kiếm sản phẩm tương đồng bằng URL ảnh |
| **Embeddings** | `POST` | `/api/v1/embeddings/text` | Trích xuất vector embedding (1152-d) từ văn bản |
| **Embeddings** | `POST` | `/api/v1/embeddings/image` | Trích xuất vector embedding (1152-d) từ ảnh |
| **Index** | `POST` | `/api/v1/index/add` | Thêm sản phẩm mới (ảnh + metadata) vào FAISS index |
| **Index** | `POST` | `/api/v1/index/reload` | Nạp lại FAISS index & metadata từ đĩa (không reload model) |

---

## 3. Chi tiết từng Endpoint

### 3.1. Kiểm tra trạng thái hệ thống

#### `GET /health`

Kiểm tra service đã khởi động và nạp xong model + FAISS index hay chưa (phù hợp cho Docker/K8s healthcheck & API Gateway).

**Response `200 OK`:**
```json
{
  "status": "ok",
  "ready": true,
  "device": "cpu",
  "total_items": 4851,
  "embedding_dim": 1152
}
```

---

### 3.2. Thông tin FAISS Index & Model

#### `GET /api/v1/index/info`

Trả về cấu hình model, trạng thái LoRA checkpoint và thông số FAISS database hiện tại.

**Response `200 OK`:**
```json
{
  "ready": true,
  "total_items": 4851,
  "embedding_dim": 1152,
  "metric": "inner_product (cosine_similarity)",
  "device": "cpu",
  "base_model": "google/siglip2-so400m-patch14-224",
  "checkpoint_loaded": true,
  "db_config": {
    "embedding_dim": 1152,
    "total_items": 4851,
    "metric": "inner_product (cosine_similarity)",
    "base_model": "google/siglip2-so400m-patch14-224",
    "checkpoint_path": "model/best_seed43.pt",
    "index_type": "IndexFlatIP"
  }
}
```

---

### 3.3. Tìm kiếm bằng văn bản (Text-to-Image)

#### `POST /api/v1/search/text`

Mã hóa chuỗi truy vấn (tiếng Việt hoặc tiếng Anh) bằng SigLIP 2 Text Encoder và tìm các sản phẩm có ảnh tương đồng nhất trong FAISS.

**Request Body (`application/json`):**

| Trường | Kiểu | Bắt buộc | Mặc định | Mô tả |
| --- | --- | --- | --- | --- |
| `query` | `string` | Có | — | Từ khóa / mô tả sản phẩm (tối thiểu 1 ký tự) |
| `top_k` | `integer` | Không | `10` | Số lượng kết quả trả về (`1` – `100`) |
| `min_score` | `float \| null` | Không | `null` | Ngưỡng Cosine Similarity tối thiểu (`-1.0` – `1.0`) |
| `category` | `string \| null` | Không | `null` | Lọc theo `main_category` (khớp chuỗi con, không phân biệt hoa thường) |
| `store` | `string \| null` | Không | `null` | Lọc theo `store` (khớp chuỗi con, không phân biệt hoa thường) |

**Ví dụ Request:**
```json
{
  "query": "ổ cứng di động western digital 320gb",
  "top_k": 5,
  "min_score": 0.15,
  "category": "Máy tính",
  "store": "Western Digital"
}
```

**Response `200 OK`:**
```json
{
  "query_type": "text",
  "total": 1,
  "took_ms": 48.25,
  "results": [
    {
      "rank": 1,
      "score": 0.412835,
      "index_id": 0,
      "parent_asin": "B007U1YGOS",
      "title": "Ổ cứng di động WD Scorpio Blue 320GB SATA",
      "main_category": "Máy tính",
      "store": "Western Digital",
      "tags": "ổ cứng di động, western digital, wd scorpio blue, 320gb, sata",
      "main_image": "https://m.media-amazon.com/images/I/51D45be++dL._AC_.jpg",
      "categories": "Điện tử, Máy tính & Phụ kiện, Linh kiện máy tính, Linh kiện nội vi",
      "description": "Ổ cứng SATA 2.5 inch mỏng 7 mm WD Scorpio Blue...",
      "features": "Thiết kế mỏng nhẹ để vừa với laptop và máy tính bảng mỏng..."
    }
  ]
}
```

**Ví dụ cURL / PowerShell:**
```powershell
Invoke-RestMethod -Uri "http://localhost:8088/api/v1/search/text" `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body '{"query": "ổ cứng di động western digital", "top_k": 5}'
```

---

### 3.4. Tìm kiếm bằng file ảnh tải lên (Image-to-Image)

#### `POST /api/v1/search/image`

Mã hóa ảnh tải lên bằng SigLIP 2 Vision Encoder và trả về danh sách sản phẩm tương đồng nhất.

**Request (`multipart/form-data`):**

| Trường | Kiểu | Bắt buộc | Mặc định | Mô tả |
| --- | --- | --- | --- | --- |
| `file` | `file` | Có | — | File ảnh đầu vào (`JPEG`, `PNG`, `WebP`, ...) |
| `top_k` | `integer` | Không | `10` | Số lượng kết quả (`1` – `100`) |
| `min_score` | `float` | Không | `null` | Ngưỡng Cosine Similarity tối thiểu (`-1.0` – `1.0`) |
| `category` | `string` | Không | `null` | Lọc theo `main_category` |
| `store` | `string` | Không | `null` | Lọc theo `store` |

**Response `200 OK`:** Cùng cấu trúc `SearchResponse` như mục 3.3 với `"query_type": "image"`.

**Ví dụ cURL:**
```bash
curl -X POST "http://localhost:8088/api/v1/search/image" \
  -F "file=@sample.jpg" \
  -F "top_k=5"
```

---

### 3.5. Tìm kiếm bằng URL ảnh (Image-to-Image via URL)

#### `POST /api/v1/search/image-url`

Service tự tải ảnh từ URL công khai (timeout mặc định `15s`), mã hóa bằng SigLIP 2 và truy vấn FAISS.

**Request Body (`application/json`):**

| Trường | Kiểu | Bắt buộc | Mặc định | Mô tả |
| --- | --- | --- | --- | --- |
| `image_url` | `HttpUrl` | Có | — | URL ảnh hợp lệ (`http://` hoặc `https://`) |
| `top_k` | `integer` | Không | `10` | Số lượng kết quả (`1` – `100`) |
| `min_score` | `float \| null` | Không | `null` | Ngưỡng Cosine Similarity tối thiểu (`-1.0` – `1.0`) |
| `category` | `string \| null` | Không | `null` | Lọc theo `main_category` |
| `store` | `string \| null` | Không | `null` | Lọc theo `store` |

**Ví dụ Request:**
```json
{
  "image_url": "https://m.media-amazon.com/images/I/51D45be++dL._AC_.jpg",
  "top_k": 5
}
```

**Response `200 OK`:** Cùng cấu trúc `SearchResponse` với `"query_type": "image_url"`.

---

### 3.6. Trích xuất vector Embedding từ văn bản

#### `POST /api/v1/embeddings/text`

Trả về vector embedding đã chuẩn hóa L2 (1152 chiều) cho chuỗi văn bản đầu vào (hữu ích khi service khác cần lưu hoặc so khớp vector).

**Request Body (`application/json`):**
```json
{
  "text": "tai nghe chụp tai chống ồn sony"
}
```

**Response `200 OK`:**
```json
{
  "dimension": 1152,
  "embedding": [0.01234, -0.04567, "..."],
  "took_ms": 35.12
}
```

---

### 3.7. Trích xuất vector Embedding từ ảnh

#### `POST /api/v1/embeddings/image`

**Request (`multipart/form-data`):**
- `file` *(file, bắt buộc)*: File ảnh cần trích xuất vector.

**Response `200 OK`:** Cùng cấu trúc `EmbeddingResponse` như mục 3.6.

---

### 3.8. Thêm sản phẩm mới vào FAISS Index

#### `POST /api/v1/index/add`

Mã hóa ảnh sản phẩm mới và thêm trực tiếp vào FAISS index đang chạy (có tùy chọn ghi xuống đĩa).

**Request (`multipart/form-data`):**

| Trường | Kiểu | Bắt buộc | Mặc định | Mô tả |
| --- | --- | --- | --- | --- |
| `file` | `file` | Có | — | Ảnh đại diện của sản phẩm |
| `parent_asin` | `string` | Có | — | Mã định danh sản phẩm |
| `title` | `string` | Có | — | Tên sản phẩm |
| `main_category` | `string` | Không | `null` | Danh mục chính |
| `store` | `string` | Không | `null` | Thương hiệu / Cửa hàng |
| `tags` | `string` | Không | `null` | Thẻ mô tả sản phẩm |
| `main_image` | `string` | Không | `null` | URL ảnh sản phẩm |
| `categories` | `string` | Không | `null` | Chuỗi danh mục đầy đủ |
| `description` | `string` | Không | `null` | Mô tả chi tiết |
| `features` | `string` | Không | `null` | Tính năng nổi bật |
| `persist` | `boolean` | Không | `false` | `true` để ghi cập nhật `product_siglip2.index`, `metadata.csv`, `config.json` xuống đĩa |

**Response `200 OK`:**
```json
{
  "status": "added",
  "index_id": 4851,
  "parent_asin": "B0NEWPROD1",
  "total_items": 4852,
  "persisted": true
}
```

---

### 3.9. Nạp lại FAISS Index từ đĩa

#### `POST /api/v1/index/reload`

Đọc lại `product_siglip2.index`, `metadata.csv` và `config.json` từ thư mục `FAISS_DB_DIR` sau khi chạy lại script `scripts/build_faiss_db.py`, không cần khởi động lại service hay nạp lại model SigLIP 2.

**Response `200 OK`:**
```json
{
  "status": "reloaded",
  "total_items": 4851,
  "embedding_dim": 1152,
  "took_ms": 142.8
}
```

---

## 4. Mã lỗi HTTP

| Mã HTTP | Nguyên nhân thường gặp |
| --- | --- |
| `400 Bad Request` | File ảnh rỗng, ảnh bị hỏng/không đúng định dạng, hoặc không tải được ảnh từ `image_url` |
| `404 Not Found` | Không tìm thấy file FAISS index hoặc `metadata.csv` khi gọi `/api/v1/index/reload` |
| `422 Unprocessable Entity` | Thiếu trường bắt buộc hoặc giá trị vượt ngưỡng kiểm tra (`top_k` ngoài `1..100`, `min_score` ngoài `-1..1`, URL sai định dạng) |
| `503 Service Unavailable` | Engine chưa khởi tạo xong (model hoặc FAISS DB chưa sẵn sàng) |

---

## 5. Biến môi trường cấu hình (`.env`)

Xem chi tiết mẫu tại [`search-service/siglip-search/.env.example`](../search-service/siglip-search/.env.example):

| Biến | Mặc định | Mô tả |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Địa chỉ lắng nghe |
| `PORT` | `8088` | Cổng HTTP của service |
| `DEVICE` | `auto` | `auto` (tự chọn `cuda` nếu có GPU, ngược lại `cpu`), `cuda`, hoặc `cpu` |
| `BASE_MODEL_NAME` | `google/siglip2-so400m-patch14-224` | ID mô hình nền HuggingFace |
| `CHECKPOINT_PATH` | `model/best_seed43.pt` | Đường dẫn trọng số LoRA fine-tuned |
| `FAISS_DB_DIR` | `faiss_db` | Thư mục chứa FAISS index & metadata |
| `IMAGE_DOWNLOAD_TIMEOUT` | `15.0` | Thời gian chờ (giây) khi tải ảnh từ `image_url` |
| `CORS_ORIGINS` | `["*"]` | Danh sách origin cho phép CORS |

