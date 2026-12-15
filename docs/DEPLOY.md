# GitHub Pages 与 Cloudflare Pages 部署说明

静态页面在 `docs/`，Cloudflare Pages Functions 在 `functions/`。两边共用同一套前端代码，区别只在构建时生成的 `docs/release-meta.json`。

服务端和前端都不调用 `api.github.com`，不需要配置 GitHub Token，也不会触发匿名限流。

构建时 `scripts/build-pages.sh` 直接从 GitHub 拉取最新 Release 的 `update.json` 和各资产的 `Content-Length`，写入 `docs/release-meta.json`（版本号、zip 名、`sha256`、发布时间、文件大小、是否启用中转）。前端只读这个静态文件，打开页面不发 `/releases/*` 请求，只有点击下载时才走一次 Workers。Cloudflare Pages 构建时传入 `CF_PROXY=1`，前端据此显示「CF 中转」。

- Cloudflare Pages：下载走同源 `/releases/*` 中转（支持 `Range` 断点续传）。
- GitHub Pages / 普通静态托管：下载直连 `github.com/x500x/Snap2Excel-PP/releases/latest/download/...`。

## 1. GitHub Pages（Actions）

1. 打开仓库 **Settings → Pages**。
2. **Build and deployment → Source** 选择 **GitHub Actions**。
3. 推送到 `main` 后，`.github/workflows/pages.yml` 会运行 `sh scripts/build-pages.sh`（同步 `assets/` 截图、`resources/app.ico` 和版本元数据）并发布 `docs/`。

如果直接用 **Deploy from a branch (`main` / `/docs`)**，本地图片缺失时前端会自动回退到 `raw.githubusercontent.com`。

## 2. Cloudflare Pages（含 Releases 下载中转）

`.github/workflows/cloudflare-pages.yml` 仅在发布 Release（`release: published`）或手动 `workflow_dispatch` 时运行，普通推送到 `main` 不触发。构建脚本跑完后会用 `wrangler pages deploy docs` 发布到项目 `snap2excel-pp`。

仓库 Secrets 只需配置一项：

| Secret | 说明 |
| --- | --- |
| `CLOUDFLARE_API_TOKEN` | 在 **My Profile → API Tokens → Create Token** 创建，选 **Edit Cloudflare Workers** 模板，或自定义 `Account → Cloudflare Pages → Edit` 权限 |

Account ID（`5d7a2bed9260511d5301ed81d018aa6f`）写在 workflow 里。

不用 Actions 也可以在 Cloudflare Dashboard 里用 **Connect to Git** 部署（Build command 填 `CF_PROXY=1 sh scripts/build-pages.sh`，Build output directory 填 `docs`，Root directory 留空），两者二选一即可。漏写 `CF_PROXY=1` 只会让下载默认走 GitHub 直连。

### Functions 路由与限制

| 路由 | 用途 | 限制 |
| --- | --- | --- |
| `GET/HEAD /releases/latest/download/<asset>` | 中转最新 Release 资产 | 仅限 `x500x/Snap2Excel-PP`，支持 `Range` 流式转发 |
| `GET/HEAD /releases/download/<tag>/<asset>` | 中转指定版本资产 | 校验 `tag` / `asset` 白名单，拒绝路径穿越与任意 URL 代理 |

重定向由代码手动跟随并校验域名，只放行 `github.com/x500x/Snap2Excel-PP/releases/...`、`objects.githubusercontent.com`、`release-assets.githubusercontent.com`、`github-releases.githubusercontent.com`，其余返回 `403` 或 `405`。

## 3. 本地调试

```bash
sh scripts/build-pages.sh
npx wrangler pages dev docs
```
