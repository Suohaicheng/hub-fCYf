import { defineConfig } from 'vite';

export default defineConfig({
  // 开发环境中由 Vite 转发 API 请求，页面无需硬编码后端地址；生产构建由 FastAPI 提供页面。
  server: { proxy: { '/api': 'http://127.0.0.1:8023' } },
});
