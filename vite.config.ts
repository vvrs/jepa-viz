import { defineConfig } from "vite";

export default defineConfig({
  server: { port: 5273, strictPort: false },
  build: { target: "es2022", chunkSizeWarningLimit: 900 },
});
