<script setup lang="ts">
import { CompassOutlined } from '@ant-design/icons-vue'

withDefaults(
  defineProps<{
    transparent?: boolean
    compact?: boolean
  }>(),
  { transparent: false, compact: false },
)
</script>

<template>
  <header class="app-header" :class="{ 'is-transparent': transparent, 'is-compact': compact }">
    <router-link class="brand" to="/" aria-label="返回寻迹首页">
      <span class="brand-mark"><CompassOutlined /></span>
      <span class="brand-copy">
        <strong>寻迹</strong>
        <small>TRACE YOUR JOURNEY</small>
      </span>
    </router-link>
    <div class="header-slot">
      <slot />
    </div>
  </header>
</template>

<style scoped>
.app-header {
  width: min(1440px, calc(100% - 56px));
  min-height: 76px;
  margin: 0 auto;
  display: flex;
  align-items: center;
  justify-content: space-between;
  position: relative;
  z-index: 20;
}

.app-header.is-compact { min-height: 66px; }
.brand { display: inline-flex; align-items: center; gap: 12px; color: inherit; }
.brand:hover { color: inherit; }
.brand-mark {
  width: 42px;
  height: 42px;
  display: grid;
  place-items: center;
  border-radius: 14px;
  color: #fff;
  background: #d96845;
  box-shadow: 0 10px 24px rgba(217, 104, 69, 0.28);
  font-size: 21px;
}
.brand-copy { display: flex; flex-direction: column; line-height: 1; gap: 5px; }
.brand-copy strong {
  font-family: 'Noto Serif SC', 'Songti SC', serif;
  font-size: 22px;
  letter-spacing: 0.16em;
  color: #193d36;
}
.brand-copy small { font-size: 8px; letter-spacing: 0.16em; color: #73827e; }
.header-slot { display: flex; align-items: center; gap: 12px; }

@media (max-width: 720px) {
  .app-header { width: calc(100% - 32px); min-height: 64px; }
  .brand-mark { width: 38px; height: 38px; }
  .brand-copy strong { font-size: 19px; }
}
</style>
