import { fileURLToPath, URL } from 'node:url'
import { defineConfig, loadEnv } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')

  return {
    plugins: [vue()],
    resolve: {
      alias: {
        '@': fileURLToPath(new URL('./src', import.meta.url)),
      },
    },
    server: {
      host: '0.0.0.0',
      port: 5173,
      proxy: {
        '/api': {
          target: env.VITE_API_PROXY_TARGET || 'http://127.0.0.1:8000',
          changeOrigin: true,
        },
      },
    },
    build: {
      chunkSizeWarningLimit: 700,
      rollupOptions: {
        output: {
          manualChunks(id) {
            if (!id.includes('node_modules')) return undefined
            if (id.includes('ant-design-vue') || id.includes('@ant-design/icons-vue')) return 'vendor-antd'
            if (id.includes('/vue/') || id.includes('vue-router')) return 'vendor-vue'
            if (id.includes('html2canvas') || id.includes('jspdf') || id.includes('dompurify')) return 'vendor-export'
            if (id.includes('@amap/amap-jsapi-loader')) return 'vendor-map'
            if (id.includes('axios')) return 'vendor-http'
            return undefined
          },
        },
      },
    },
  }
})
