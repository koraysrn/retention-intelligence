import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const rootDir = new URL("..", import.meta.url).pathname;
  const env = loadEnv(mode, rootDir, "");
  const apiKey = env.API_KEY || "dev-admin-key";
  const target = env.API_PROXY_TARGET || "http://127.0.0.1:8010";

  // Dev proxy injects the API key server-side so it never enters the browser bundle.
  const proxy = {
    "/api": {
      target,
      changeOrigin: true,
      headers: { "X-API-Key": apiKey },
    },
    "/predict": {
      target,
      changeOrigin: true,
      headers: { "X-API-Key": apiKey },
    },
  };

  return {
    plugins: [react()],
    base: "/static/",
    server: { proxy },
    build: {
      outDir: "dist",
      emptyOutDir: true,
    },
  };
});
