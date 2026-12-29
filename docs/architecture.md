# Kiến trúc hệ thống Microservices

![Sơ đồ kiến trúc hệ thống](./images/architecture.jpg)

## Tổng quan các thành phần

- **Frontend:** React.js
- **API Gateway:** Spring Cloud Gateway (định tuyến request và xác thực qua Identity Service)
- **Message Broker:** Apache Kafka (giao tiếp bất đồng bộ giữa các service)

## Danh sách Microservices

| Service | Cơ sở dữ liệu / Công nghệ | Vai trò chính |
| --- | --- | --- |
| **Identity Service** | MySQL | Xác thực và phân quyền (Authentication) |
| **Profile Service** | Neo4j | Quản lý hồ sơ người dùng, đẩy sự kiện lên Kafka |
| **Post Service** | MongoDB | Quản lý bài viết, đẩy sự kiện lên Kafka |
| **File Service** | MongoDB | Quản lý lưu trữ tệp tin |
| **Order Service** | PostgreSQL | Quản lý đơn hàng, trao đổi sự kiện qua Kafka |
| **Notification Service** | MongoDB | Gửi và lưu trữ thông báo (nhận sự kiện từ Kafka) |
| **Product Service** | MongoDB | Quản lý sản phẩm (nhận sự kiện từ Kafka) |
| **Payment Service** | - | Xử lý thanh toán (nhận sự kiện từ Kafka) |
| **Chatbot Service** | MongoDB, Redis | Trợ lý chatbot / hỗ trợ tương tác người dùng |
| **Search Service** | Elasticsearch, AI Search (Vector Database) | Tìm kiếm toàn văn và tìm kiếm AI (text - image) — xem [Tài liệu API SigLIP 2](./siglip-search-api.md) |

