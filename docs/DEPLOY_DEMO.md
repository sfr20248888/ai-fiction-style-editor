# 在线演示版部署与排查

演示版和本地完整版共用同一套代码，通过 `DEMO_MODE=1` 切换。演示版使用独立的数据库、Docker 卷和端口，不挂载本地 `data/`、`core_assets/`。

## 1. 准备

- 一台可运行 Docker 与 Docker Compose v2 的 Linux 云服务器（建议 2 核 4G 以上）。
- 一个已解析到服务器的域名，以及 Nginx 或 Caddy（用于 HTTPS）。
- 不需要在服务器上配置 DeepSeek Key：演示版使用访客在页面填写的 Key。

## 2. 配置

```bash
cp .env.demo.example .env.demo
```

至少修改：

- `NOVEL_DB_PASSWORD`：换成随机强密码；
- 可选 `DEMO_ACCESS_CODE`：设置后访客需要在页面填写访问码；
- 可选 `DEMO_DAILY_LIMIT` / `DEMO_MAX_CHARS` / `DEMO_MAX_PARAGRAPHS` / `DEMO_CONCURRENCY`：调整限额；
- 反向代理设置 `X-Forwarded-For` 时，把 `DEMO_TRUST_PROXY=1`。

## 3. 启动

```bash
docker compose --env-file .env.demo -f docker-compose.demo.yml up -d --build
```

默认只监听宿主机 `127.0.0.1:8001`，不会直接暴露到公网。

首次启动会下载 BGE 向量模型（缓存在独立卷 `novel-polisher-demo_hf_cache_demo`），并自动向演示库写入公版风格与只读演示作品；等待健康检查通过即可。

## 4. 本机验证

```bash
curl http://127.0.0.1:8001/api/health
curl http://127.0.0.1:8001/api/demo/config
```

预期：

- `/api/health` 返回 `"status": "ok"`、`"demo_mode": true`、`"style_count": 4`；
- `/api/demo/config` 返回 4 个公版风格、演示文字、只读演示作品和限额信息；
- 访问 `/api/memory/list`、`/api/library/overview`、`/api/v1/runs` 返回 403；
- 访问 `/docs`、`/openapi.json`、`/static/debug.html` 返回 404。

## 5. 反向代理 HTTPS（Nginx 示例）

```nginx
server {
    listen 80;
    server_name demo.example.com;
    return 301 https://$host$request_uri;
}

server {
    listen 443 ssl http2;
    server_name demo.example.com;
    ssl_certificate     /etc/letsencrypt/live/demo.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/demo.example.com/privkey.pem;

    client_max_body_size 1m;

    location / {
        proxy_pass http://127.0.0.1:8001;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 120s;
    }
}
```

Caddy 示例：

```caddy
demo.example.com {
    reverse_proxy 127.0.0.1:8001
}
```

Caddy 默认会传递 `X-Forwarded-For`，此时在 `.env.demo` 中设置 `DEMO_TRUST_PROXY=1`。

## 6. 验收清单

- [ ] 打开演示页，页面带 `noindex,nofollow`，`/robots.txt` 为 `Disallow: /`；
- [ ] 不填 Key 点润色，提示「请先填写你自己的 DeepSeek API Key」；
- [ ] 填自己的 Key、选风格、点润色，能看到逐段结果、RAG 参考片段、质量门禁、重试次数和 Token 用量；
- [ ] 超过 500 字或 10 段有中文提示；
- [ ] 管理接口返回 403，接口文档与调试页返回 404；
- [ ] 演示数据库的 `llm_usage_logs` 为 0，容器日志中不出现访客 Key；
- [ ] 本地完整版（`http://127.0.0.1:8000`）功能不受影响。

## 7. 常见问题

**首次启动很慢**：首次需要下载依赖和 BGE 向量模型，模型会缓存在 Docker 卷里，后续启动会快很多。网络受限时确认 `HF_ENDPOINT=https://hf-mirror.com` 可用。

**提示缺少数据库密码**：启动命令需要带 `--env-file .env.demo`，并确认 `.env.demo` 中已设置 `NOVEL_DB_PASSWORD`。

**限额没有按真实 IP 计算**：反向代理设置了 `X-Forwarded-For` 时，需要在 `.env.demo` 设置 `DEMO_TRUST_PROXY=1` 并重启 api 容器。

**想重置演示数据**：

```bash
docker compose --env-file .env.demo -f docker-compose.demo.yml down -v
docker compose --env-file .env.demo -f docker-compose.demo.yml up -d --build
```

`down -v` 会删除演示库和模型缓存卷，不会影响本地完整版的数据卷。

**想临时关闭演示**：

```bash
docker compose --env-file .env.demo -f docker-compose.demo.yml down
```
