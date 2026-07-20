<script setup lang="ts">
import AMapLoader from '@amap/amap-jsapi-loader'
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { EnvironmentOutlined } from '@ant-design/icons-vue'
import type { DayPlan } from '@/types/trip'

type DayFilter = number | 'all'
type AMapInstance = Record<string, any>

const props = defineProps<{
  days: DayPlan[]
  selectedDay: DayFilter
  colors: string[]
}>()

const emit = defineEmits<{ change: [value: DayFilter] }>()

const mapElement = ref<HTMLDivElement | null>(null)
const loading = ref(true)
const errorMessage = ref('')
let AMap: AMapInstance | null = null
let map: any = null
let overlays: any[] = []
let infoWindow: any = null

const visibleDays = computed(() =>
  props.selectedDay === 'all'
    ? props.days
    : props.days.filter((day) => day.day_index === props.selectedDay),
)

function escapeHtml(value: unknown): string {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;')
}

function clearOverlays(): void {
  if (map && overlays.length) map.remove(overlays)
  overlays = []
  infoWindow?.close()
}

function renderRoute(): void {
  if (!map || !AMap) return
  errorMessage.value = ''
  clearOverlays()

  for (const day of visibleDays.value) {
    const color = props.colors[day.day_index % props.colors.length]
    const path = day.attractions
      .filter((item) => Number.isFinite(item.location?.longitude) && Number.isFinite(item.location?.latitude))
      .map((item) => [item.location.longitude, item.location.latitude])

    day.attractions.forEach((attraction, attractionIndex) => {
      if (!Number.isFinite(attraction.location?.longitude) || !Number.isFinite(attraction.location?.latitude)) return
      const position = [attraction.location.longitude, attraction.location.latitude]
      const marker = new AMap!.Marker({
        position,
        anchor: 'bottom-center',
        zIndex: 120 - day.day_index,
        content: `<button class="trip-map-marker" style="--marker-color:${color}" aria-label="第${day.day_index + 1}天第${attractionIndex + 1}站 ${escapeHtml(attraction.name)}"><span>${attractionIndex + 1}</span><small>D${day.day_index + 1}</small></button>`,
      })
      marker.on('click', () => {
        const rating = attraction.rating ? `<span>★ ${escapeHtml(attraction.rating)}</span>` : ''
        infoWindow?.close()
        infoWindow = new AMap!.InfoWindow({
          anchor: 'bottom-center',
          offset: new AMap!.Pixel(0, -42),
          content: `<div class="trip-map-info"><small>DAY ${day.day_index + 1} · STOP ${attractionIndex + 1}</small><strong>${escapeHtml(attraction.name)}</strong><p>${escapeHtml(attraction.address)}</p><div>${rating}<span>约 ${escapeHtml(attraction.visit_duration)} 分钟</span></div></div>`,
        })
        infoWindow.open(map, position)
      })
      overlays.push(marker)
    })

    if (path.length > 1) {
      const polyline = new AMap!.Polyline({
        path,
        strokeColor: color,
        strokeWeight: 5,
        strokeOpacity: 0.88,
        strokeStyle: 'solid',
        lineJoin: 'round',
        lineCap: 'round',
        showDir: true,
        zIndex: 70,
      })
      overlays.push(polyline)
    }
  }

  map.add(overlays)
  if (overlays.length) {
    map.setFitView(overlays, false, [78, 58, 78, 58], 16)
  } else {
    errorMessage.value = '当前行程没有可用于地图展示的有效经纬度。'
  }
}

async function initMap(): Promise<void> {
  const key = import.meta.env.VITE_AMAP_KEY
  if (!key) {
    loading.value = false
    errorMessage.value = '请在 trip_planner/frontend/.env 中配置 VITE_AMAP_KEY 以显示路线地图。'
    return
  }
  if (import.meta.env.VITE_AMAP_SECURITY_JS_CODE) {
    window._AMapSecurityConfig = { securityJsCode: import.meta.env.VITE_AMAP_SECURITY_JS_CODE }
  }

  try {
    AMap = await AMapLoader.load({
      key,
      version: '2.0',
      plugins: ['AMap.Scale', 'AMap.ToolBar', 'AMap.Polyline', 'AMap.InfoWindow'],
    }) as AMapInstance
    await nextTick()
    map = new AMap.Map(mapElement.value, {
      zoom: 11,
      viewMode: '2D',
      mapStyle: 'amap://styles/whitesmoke',
      showLabel: true,
    })
    map.addControl(new AMap.Scale({ position: 'LB' }))
    map.addControl(new AMap.ToolBar({ position: { right: '18px', bottom: '42px' } }))
    renderRoute()
  } catch (error) {
    console.error(error)
    errorMessage.value = '地图加载失败，请检查高德地图 Key、安全密钥和网络连接。'
  } finally {
    loading.value = false
  }
}

watch(() => [props.selectedDay, props.days], renderRoute, { deep: true })
onMounted(initMap)
onBeforeUnmount(() => {
  clearOverlays()
  map?.destroy()
  map = null
})
</script>

<template>
  <section class="map-shell" aria-label="每日行程地图">
    <div class="map-toolbar" data-html2canvas-ignore>
      <div>
        <span class="map-kicker"><EnvironmentOutlined /> 行程地图</span>
        <strong>{{ selectedDay === 'all' ? '全部路线总览' : `第 ${selectedDay + 1} 天路线` }}</strong>
      </div>
      <div class="day-switcher" role="group" aria-label="选择地图显示天数">
        <button :class="{ active: selectedDay === 'all' }" @click="emit('change', 'all')">全部</button>
        <button
          v-for="day in days"
          :key="day.day_index"
          :class="{ active: selectedDay === day.day_index }"
          :style="{ '--day-color': colors[day.day_index % colors.length] }"
          @click="emit('change', day.day_index)"
        >
          D{{ day.day_index + 1 }}
        </button>
      </div>
    </div>
    <div ref="mapElement" class="map-canvas"></div>
    <div v-if="loading" class="map-state"><a-spin size="large" tip="地图加载中…" /></div>
    <div v-else-if="errorMessage" class="map-state map-error">
      <EnvironmentOutlined />
      <strong>地图暂未显示</strong>
      <p>{{ errorMessage }}</p>
    </div>
    <div class="map-legend">
      <span v-for="day in visibleDays" :key="day.day_index">
        <i :style="{ background: colors[day.day_index % colors.length] }"></i>
        第{{ day.day_index + 1 }}天
      </span>
    </div>
  </section>
</template>

<style scoped>
.map-shell { position: relative; min-height: 650px; border-radius: 26px; overflow: hidden; background: #e7e9e4; box-shadow: 0 18px 50px rgba(31, 56, 51, .12); }
.map-canvas { position: absolute; inset: 0; }
.map-toolbar { position: absolute; z-index: 10; top: 18px; left: 18px; right: 18px; display: flex; align-items: center; justify-content: space-between; gap: 16px; pointer-events: none; }
.map-toolbar > div { pointer-events: auto; }
.map-toolbar > div:first-child { display: flex; flex-direction: column; gap: 3px; padding: 12px 16px; border-radius: 14px; background: rgba(255,255,255,.93); box-shadow: 0 8px 26px rgba(24,55,49,.11); backdrop-filter: blur(8px); }
.map-kicker { font-size: 10px; font-weight: 700; letter-spacing: .14em; color: #d96845; }
.map-toolbar strong { font-family: 'Noto Serif SC', 'Songti SC', serif; font-size: 16px; color: #203e38; }
.day-switcher { padding: 6px; display: flex; gap: 4px; border-radius: 14px; background: rgba(255,255,255,.94); box-shadow: 0 8px 26px rgba(24,55,49,.11); backdrop-filter: blur(8px); }
.day-switcher button { min-width: 40px; height: 34px; border: 0; border-radius: 9px; background: transparent; color: #687773; font: inherit; font-size: 12px; font-weight: 700; cursor: pointer; transition: .2s ease; }
.day-switcher button:hover { background: #f1eee7; color: #203e38; }
.day-switcher button.active { color: #fff; background: var(--day-color, #173f37); box-shadow: 0 6px 14px color-mix(in srgb, var(--day-color, #173f37) 28%, transparent); }
.map-state { position: absolute; z-index: 8; inset: 0; display: grid; place-content: center; justify-items: center; gap: 10px; background: #eceee9; color: #60716d; }
.map-error > span { font-size: 34px; color: #d96845; }
.map-error strong { color: #263f3a; font-size: 16px; }
.map-error p { max-width: 340px; margin: 0; text-align: center; font-size: 13px; }
.map-legend { position: absolute; z-index: 9; left: 18px; bottom: 18px; display: flex; flex-wrap: wrap; gap: 10px; padding: 9px 12px; border-radius: 12px; background: rgba(255,255,255,.92); box-shadow: 0 8px 24px rgba(24,55,49,.10); backdrop-filter: blur(8px); }
.map-legend span { display: inline-flex; align-items: center; gap: 5px; color: #52625e; font-size: 11px; }
.map-legend i { width: 8px; height: 8px; border-radius: 50%; }

@media (max-width: 900px) { .map-shell { min-height: 520px; } }
@media (max-width: 600px) {
  .map-shell { min-height: 460px; border-radius: 20px; }
  .map-toolbar { align-items: flex-start; flex-direction: column; }
  .day-switcher { max-width: 100%; overflow-x: auto; }
  .map-legend { display: none; }
}
</style>
