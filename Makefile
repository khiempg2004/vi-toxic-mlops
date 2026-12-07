SHELL := /bin/bash
-include .env
export

UV      ?= uv
PY      := $(UV) run python
COMPOSE := docker compose
export UID := $(shell id -u)
export GID := $(shell id -g)

.PHONY: k8s-secrets k8s-train-image k8s-bootstrap k8s-train k8s-status argocd-password web web-reset help setup data baseline build serve wait down logs train eval-zeroshot evaluate promote \
        simulate drift retrain e2e test lint repro

help:  ## Liệt kê các lệnh
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n",$$1,$$2}'

setup:  ## Cài môi trường Python (host, không cần torch) + DVC remote cục bộ
	$(UV) sync --extra api --extra monitor --group dev
	@mkdir -p data models logs reports $${HF_CACHE_DIR:-$$HOME/.cache/huggingface}
	@$(UV) run dvc remote add -f -d --local storage $$HOME/dvc-storage >/dev/null && echo "DVC remote: ~/dvc-storage"

data:  ## Tải + chuẩn bị dữ liệu ViHSD, chia các đợt dữ liệu đến dần
	$(PY) -m vitoxic.data.prepare

baseline:  ## Train TF-IDF + LogReg (mốc so sánh & mô hình dự phòng)
	$(PY) -m vitoxic.baseline

repro:  ## Tái lập data -> baseline -> train bằng DVC
	$(UV) run dvc repro

build:  ## Build image API và image huấn luyện
	$(COMPOSE) build api
	$(COMPOSE) --profile train build train

serve:  ## Khởi động vLLM + API + Prometheus + Grafana
	$(COMPOSE) up -d vllm api prometheus grafana
	@$(MAKE) --no-print-directory wait

wait:
	@echo -n "Chờ API sẵn sàng"; for i in $$(seq 1 120); do \
	  curl -sf localhost:8000/health | grep -q '"vllm":true' && echo " OK" && exit 0; echo -n "."; sleep 5; done; \
	  echo " TIMEOUT"; exit 1

down:  ## Dừng toàn bộ dịch vụ
	$(COMPOSE) --profile train down

logs:
	$(COMPOSE) logs -f --tail=100

train:  ## Huấn luyện LoRA trên GPU (ARGS="train.run_id=v1 data.batches_upto=0")
	$(COMPOSE) --profile train run --rm train python -m vitoxic.train_lora $(ARGS)

eval-zeroshot:  ## Đánh giá Qwen gốc (chỉ dùng câu chỉ dẫn)
	$(PY) -m vitoxic.evaluate --model base

evaluate:  ## Đánh giá LoRA: make evaluate RUN=<run_id>
	$(PY) -m vitoxic.evaluate --run-id $(RUN)

promote:  ## So sánh với production & triển khai nếu tốt hơn: make promote RUN=<run_id>
	$(PY) -m vitoxic.promote --run-id $(RUN)

simulate:  ## Bắn lưu lượng vào API: make simulate SOURCE=batch_3 N=2000
	$(PY) -m vitoxic.simulate --source $(or $(SOURCE),batch_1) --n $(or $(N),2000)

drift:  ## Kiểm tra trôi dữ liệu trên log API gần nhất
	$(PY) -m vitoxic.monitoring.drift

retrain:  ## Vòng huấn luyện lại: make retrain UPTO=3 [FORCE=1] [RUNNER=k8s|docker]
	$(PY) -m vitoxic.pipeline.retrain --batches-upto $(or $(UPTO),3) --runner $(or $(RUNNER),k8s) $(if $(FORCE),--force,)

# ---------------------------------------------------------------- Kubernetes (k3s) + ArgoCD
NS := vitoxic

k8s-secrets:  ## Tạo/cập nhật Secret vitoxic-secrets từ .env (không đưa secret vào git)
	kubectl create namespace $(NS) --dry-run=client -o yaml | kubectl apply -f -
	@kubectl -n $(NS) create secret generic vitoxic-secrets \
	  --from-literal=HF_TOKEN="$(HF_TOKEN)" --from-literal=WANDB_API_KEY="$(WANDB_API_KEY)" \
	  --from-literal=GRAFANA_PASSWORD="$(or $(GRAFANA_PASSWORD),admin)" --from-literal=ADMIN_TOKEN="$(ADMIN_TOKEN)" \
	  --dry-run=client -o yaml | kubectl apply -f -

k8s-train-image:  ## (Tuỳ chọn) build image train tại chỗ + import vào k3s; mặc định Job dùng image CI push lên GHCR
	docker build -f docker/train.Dockerfile -t vitoxic-train:latest .
	docker save vitoxic-train:latest | sudo k3s ctr images import -

k8s-bootstrap: k8s-secrets  ## Cài ArgoCD + app-of-apps (chạy một lần)
	kubectl apply --server-side --force-conflicts -k deploy/argocd/install
	kubectl -n argocd rollout status deploy/argocd-server --timeout=5m
	kubectl -n argocd rollout status deploy/argocd-repo-server --timeout=5m
	kubectl apply -f deploy/argocd/root.yaml

k8s-train:  ## Huấn luyện LoRA bằng Kubernetes Job: make k8s-train RUN=v2 ARGS="data.batches_upto=3"
	$(PY) -m vitoxic.pipeline.k8s_train --run-id $(or $(RUN),$(shell date +qwen1.5b-%Y%m%d-%H%M%S)) $(ARGS)

k8s-status:  ## Trạng thái ArgoCD apps + pod
	kubectl -n argocd get applications
	kubectl -n $(NS) get pods,svc -o wide

argocd-password:  ## Mật khẩu admin ban đầu của ArgoCD
	@kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath='{.data.password}' | base64 -d; echo

web:  ## (docker compose) Build + chạy UI demo BK Review tại chỗ; trên k8s web do ArgoCD triển khai
	$(COMPOSE) build web
	$(COMPOSE) up -d --no-deps web

web-reset:  ## Xoá dữ liệu demo (bình luận, log yêu cầu, feedback) trước buổi demo (k8s)
	rm -f web-data/bkreview.db*
	: > logs/requests.jsonl; : > logs/feedback.jsonl; rm -f reports/drift_latest.json
	# Xoá pod (không đổi spec) để không lệch trạng thái Git mà ArgoCD theo dõi.
	kubectl -n $(NS) delete pod -l 'app in (web,api)' --wait=false
	kubectl -n $(NS) rollout status deploy/web --timeout=3m
	kubectl -n $(NS) rollout status deploy/api --timeout=3m

e2e:  ## Chạy toàn bộ kịch bản end-to-end
	bash scripts/e2e.sh

test:  ## pytest
	$(UV) run pytest -q

lint:
	$(UV) run ruff check src tests
