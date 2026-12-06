# vi-toxic-mlops
# MLOps Pipeline for Vietnamese Toxic Comment Moderation with Fine-tuned LLMs

## A. Mục tiêu tổng thể

Xây dựng hệ thống vận hành học máy trọn vòng đời cho bài toán kiểm duyệt bình luận độc hại tiếng Việt.

- **Đầu vào:** một bình luận.
- **Đầu ra:** một trong ba nhãn `CLEAN` / `OFFENSIVE` / `HATE`.

Trọng tâm là **quy trình vận hành**, không phải chạy đua chỉ số mô hình:

- Huấn luyện tái lập được bằng một lệnh.
- Kiểm thử và đóng gói Docker tự động qua CI.
- Triển khai API suy luận độ trễ thấp.
- Giám sát hệ thống và trôi dữ liệu.
- Tự động huấn luyện lại khi ngôn ngữ mạng (từ lóng, teencode) thay đổi; chỉ triển khai bản mới nếu tốt hơn bản đang chạy.

```mermaid
flowchart LR
    A[("📦 Dữ liệu<br/>DVC")] --> B["🧠 Huấn luyện LoRA"]
    B --> C{"📊 Tốt hơn<br/>bản đang chạy?"}
    C -- "Có" --> D["🚀 Triển khai<br/>vLLM + FastAPI"]
    C -- "Không" --> K["Giữ bản cũ"]
    D --> E["📈 Giám sát"]
    E --> F{"🔍 Trôi dữ liệu?"}
    F -- "Có" --> G[("🆕 Dữ liệu mới")]
    G --> A
    F -- "Không" --> E

    classDef data fill:#E3F2FD,stroke:#1565C0,color:#0D47A1
    classDef train fill:#F3E5F5,stroke:#6A1B9A,color:#4A148C
    classDef serve fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20
    classDef monitor fill:#FFF3E0,stroke:#E65100,color:#BF360C
    classDef decision fill:#FFFDE7,stroke:#F9A825,color:#5D4037
    class A,G data
    class B train
    class D serve
    class E monitor
    class C,F decision
```

## B. Framework và cách tích hợp

Framework chính: **Hugging Face Transformers + PEFT** (huấn luyện) và **vLLM** (phục vụ).

- **Transformers:** nạp mô hình tiền huấn luyện và tokenizer từ Hugging Face Hub; dùng `Trainer` cho vòng huấn luyện.
- **PEFT (LoRA):** chỉ huấn luyện bộ trọng số LoRA nhỏ (vài chục MB), dễ lưu trữ và quản lý phiên bản.
- **vLLM:** nạp mô hình gốc kèm bộ LoRA, cung cấp API suy luận hiệu năng cao; bọc thêm một lớp FastAPI.

Quy trình xung quanh dùng thêm:
- **Cấu hình và tái lập:** Hydra, Docker.
- **Kiểm thử và CI:** pytest, GitHub Actions.
- **Quản lý dữ liệu và thí nghiệm:** DVC, Weights & Biases.
- **Giám sát:** Prometheus, Grafana, Evidently.

## C. Dữ liệu

**ViHSD** – Vietnamese Hate Speech Detection Dataset (UIT): https://huggingface.co/datasets/sonlam1102/vihsd

- **Quy mô:** khoảng 33.400 bình luận Facebook và YouTube, chia sẵn 24.048 huấn luyện / 2.672 kiểm định / 6.680 kiểm tra.
- **Nhãn:** `CLEAN`, `OFFENSIVE`, `HATE`. Dữ liệu mất cân bằng nên chỉ số chính là **macro-F1**.
- **Mô phỏng dữ liệu mới:** tách một phần tập huấn luyện thành các đợt dữ liệu đến dần. Có thể chèn nhiễu teencode để tạo trôi dữ liệu, phục vụ kiểm chứng vòng huấn luyện lại.

*Dữ liệu có thể thay đổi trong quá trình thực hiện.*

## D. Mô hình dự kiến

| Mô hình | Vai trò |
|---|---|
| TF-IDF + Logistic Regression | Mốc so sánh, chạy nhanh trên CPU, dùng trong CI |
| Qwen2.5-1.5B-Instruct (chưa tinh chỉnh) | Mốc so sánh: chỉ dùng câu chỉ dẫn |
| **Qwen2.5-1.5B-Instruct + LoRA** | **Mô hình chính**, tinh chỉnh trên ViHSD, phục vụ bằng vLLM |
| Qwen2.5-3B-Instruct + LoRA | Mở rộng nếu còn thời gian, so sánh đánh đổi độ chính xác – độ trễ |

## E. Cách chạy

Yêu cầu: máy Linux có GPU NVIDIA (đã thử trên 2× RTX 4090), Docker + NVIDIA Container Toolkit, [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env          # điền HF_TOKEN (bấm "Agree" tại huggingface.co/datasets/uitnlp/vihsd), WANDB_API_KEY (tuỳ chọn)
make help                     # liệt kê lệnh
make e2e                      # chạy toàn bộ kịch bản end-to-end (scripts/e2e.sh)
```

Từng bước:

| Lệnh | Việc làm |
|---|---|
| `make setup` | Cài môi trường Python trên host (không cần torch), cấu hình DVC remote cục bộ |
| `make data` | Tải ViHSD, chia `train_base` (70%) + 3 đợt dữ liệu đến dần (teencode 0% / 40% / 80%) + `test_teencode` |
| `make baseline` | TF-IDF + LogReg (mốc so sánh, đồng thời là mô hình dự phòng của API) |
| `make build && make serve` | vLLM (GPU1) + FastAPI + Prometheus + Grafana |
| `make eval-zeroshot` | Đánh giá Qwen gốc chỉ dùng câu chỉ dẫn |
| `make train ARGS="train.run_id=v1"` | Huấn luyện LoRA trên GPU0 (Hydra override được mọi tham số, vd. `model=qwen2.5-3b`) |
| `make promote RUN=v1` | Đánh giá lại candidate và production trên cùng tập, chỉ triển khai nếu tốt hơn `min_delta` |
| `make simulate SOURCE=batch_3` | Bắn lưu lượng vào API |
| `make drift` | Kiểm tra trôi dữ liệu trên log API (KS test + báo cáo Evidently HTML) |
| `make retrain UPTO=3` | Vòng tự động: drift? → gộp dữ liệu mới → train → so sánh → triển khai |
| `make repro` | Tái lập `prepare → baseline → train` bằng DVC |
| `make test` | pytest (CI chạy thêm ruff + build Docker) |

### UI demo: BK Review

Mạng xã hội thu nhỏ (Next.js) dùng dịch vụ kiểm duyệt như một khách hàng thật: `make web` rồi mở `http://<host>:3001`.

- **Bảng tin:** các bài review chủ đề Bách Khoa. Mỗi bình luận được gửi tới `/predict` trước khi hiển thị: *Bình thường* thì hiện, *Thô tục* thì làm mờ, *Thù ghét* thì ẩn nội dung (không gửi về trình duyệt). Người dùng bấm **⚑ Báo nhãn sai** để sửa nhãn.
- **Admin (`/admin`):** mô hình production, tình trạng dịch vụ, độ trễ p50/p95, phân phối nhãn, kiểm tra drift trên bình luận thật, nút bơm bình luận ViHSD (thường / teencode), danh sách nhãn người dùng sửa, hàng đợi kiểm duyệt, đăng bài mới.
- **Human-in-the-loop:** nhãn người dùng sửa đi vào `logs/feedback.jsonl` (metric `vitoxic_feedback_total`). `make retrain` gộp chúng vào tập huấn luyện (`data.use_feedback=true`, `python -m vitoxic.data.feedback`).
- **Kịch bản drift trực tiếp:** bơm 100 bình luận thường rồi kiểm tra drift → *ổn định*. Bơm 100 bình luận teencode rồi kiểm tra lại → *phát hiện trôi* (từ không dấu, teencode, OOV).
- `make web-reset` xoá dữ liệu demo trước mỗi buổi trình bày. Đặt `ADMIN_TOKEN` trong `.env` để bảo vệ endpoint quản trị của API. Trang `/admin` hiện chưa có đăng nhập, nên đừng public nó khi chưa thêm xác thực.

Dịch vụ: API `:8000` (`/predict`, `/predict/batch`, `/feedback`, `/drift`, `/health`, `/model`, `/metrics`), vLLM `:8001`, Prometheus `:9090`, Grafana `:3000` (dashboard *vi-toxic moderation*).

### Triển khai Kubernetes + ArgoCD (GitOps)

Môi trường production chạy trên **k3s** (Kubernetes một node) trên máy GPU. **ArgoCD** đồng bộ cluster theo trạng thái trong Git.

```mermaid
flowchart LR
    Dev["git push main"] --> CI["GitHub Actions<br/>test · build · push GHCR"]
    CI -->|"cập nhật tag image<br/>deploy/k8s/overlays/gpu-lab"| Git[("GitHub repo")]
    Git -->|"theo dõi"| Argo["ArgoCD<br/>(app-of-apps)"]
    Argo --> K8s["k3s: vllm · api · web<br/>prometheus · grafana"]
    Argo --> DP["NVIDIA device plugin<br/>(Helm)"]
    Retrain["make retrain"] -->|"Kubernetes Job<br/>nvidia.com/gpu: 1"| K8s
```

- `deploy/k8s/base`: Deployment và Service cho vLLM (GPU qua `runtimeClassName: nvidia` + `nvidia.com/gpu: 1`), API, web, Prometheus, Grafana. Cấu hình Hydra, Prometheus và dashboard Grafana được sinh thành ConfigMap trực tiếp từ `configs/` và `monitoring/`. Đổi cấu hình rồi push là ArgoCD tự rollout.
- `deploy/k8s/overlays/gpu-lab`: tag image. CI tự commit tag mới sau mỗi lần build trên `main`.
- `deploy/argocd`: cài ArgoCD (cố định v3.6.4), app `root` (app-of-apps) quản lý `vitoxic` và `nvidia-device-plugin`.
- Huấn luyện chạy bằng **Kubernetes Job** (`src/vitoxic/pipeline/k8s_train.py`) với image `vitoxic-train` do CI push, cùng tag commit với `vitoxic-api` đang chạy. Scheduler tự cấp một GPU còn trống, không tranh chấp với vLLM.

Cài đặt một lần trên máy GPU (đã có driver NVIDIA + nvidia-container-toolkit):

```bash
curl -sfL https://get.k3s.io | INSTALL_K3S_EXEC="--write-kubeconfig-mode=644 --disable=traefik" sh -
echo 'service-node-port-range: "3000-32767"' | sudo tee /etc/rancher/k3s/config.yaml && sudo systemctl restart k3s
make k8s-bootstrap            # Secret từ .env + ArgoCD + app-of-apps
make argocd-password          # mật khẩu admin ArgoCD (UI: https://<host>:8443)
make k8s-status
make retrain UPTO=3           # vòng retrain, train bằng Kubernetes Job (RUNNER=docker để dùng compose)
```

Các cổng giữ nguyên như bản docker compose: API `:8000`, vLLM `:8001`, web `:3001`, Grafana `:3000`, Prometheus `:9090`, ArgoCD `:8443`.

### Kiến trúc mã nguồn

```
configs/                 Hydra: config.yaml + model/{qwen2.5-1.5b,qwen2.5-3b}.yaml
src/vitoxic/
  labels.py              Nhãn, prompt, parse đầu ra (dùng chung train/eval/serve)
  data/prepare.py        Tải + chuẩn hoá + chia đợt dữ liệu; data/teencode.py: sinh nhiễu teencode
  baseline.py            TF-IDF + LogReg
  train_lora.py          Transformers Trainer + PEFT LoRA, chỉ tính loss trên phần nhãn
  evaluate.py            Đánh giá mô hình đang phục vụ trên vLLM (macro-F1, độ trễ, throughput)
  promote.py, registry.py  Cổng triển khai + registry dạng file (models/registry/production.json)
  serving/app.py         FastAPI: tự nạp LoRA production vào vLLM lúc chạy, log yêu cầu, metric, dự phòng TF-IDF
  monitoring/drift.py    Đặc trưng văn bản + KS test + Evidently
  pipeline/retrain.py    Vòng huấn luyện lại tự động
  data/feedback.py       Human-in-the-loop: nhãn người dùng sửa -> dữ liệu huấn luyện
  pipeline/k8s_train.py  Huấn luyện bằng Kubernetes Job (GPU do scheduler cấp)
deploy/k8s/, deploy/argocd/  Manifest Kustomize + ArgoCD app-of-apps (GitOps)
web/                     UI demo Next.js (bảng tin + Admin), SQLite, gọi API kiểm duyệt
docker/, docker-compose.yml, monitoring/ (Prometheus, Grafana), dvc.yaml, .github/workflows/ci.yml
```
