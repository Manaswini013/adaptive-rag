import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

function localPort() {
  const data = process.env.RAG_DATA_DIR ||
    (process.platform === "win32" ? "D:/adaptive-rag/backend/data" :
      fileURLToPath(new URL("../backend/data/", import.meta.url)));
  try {
    const port = Number(readFileSync(join(data, ".server-port"), "ascii").trim());
    if (Number.isInteger(port) && port > 0 && port <= 65535) return port;
    throw new Error("Invalid backend port. Restart the backend before starting Vite.");
  } catch (error) {
    if (error.code === "ENOENT") return 8000; // Manual uvicorn development server
    throw error;
  }
}

// The built UI always uses its own origin. Only the Vite dev server needs a proxy.
export default defineConfig(({ command }) => ({
  plugins: [react()],
  server: command === "serve" ? {
    port: 5173,
    proxy: { "/api": { target: `http://127.0.0.1:${localPort()}`, changeOrigin: true } },
  } : undefined,
}));
