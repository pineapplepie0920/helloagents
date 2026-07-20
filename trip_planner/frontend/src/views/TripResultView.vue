<script setup lang="ts">
import { computed, nextTick, ref } from 'vue'
import { useRouter } from 'vue-router'
import dayjs from 'dayjs'
import {
  ArrowLeftOutlined,
  CalendarOutlined,
  CarOutlined,
  CheckCircleFilled,
  CloudOutlined,
  CoffeeOutlined,
  DownloadOutlined,
  EnvironmentOutlined,
  HomeOutlined,
  ReloadOutlined,
  StarFilled,
  WalletOutlined,
} from '@ant-design/icons-vue'
import AppHeader from '@/components/AppHeader.vue'
import TripMap from '@/components/TripMap.vue'
import { loadTripPlan, loadTripRequest } from '@/utils/tripStorage'
import type { DayPlan, Meal, TripPlan } from '@/types/trip'

type DayFilter = number | 'all'

const router = useRouter()
const plan = ref<TripPlan | null>(loadTripPlan())
const request = loadTripRequest()
const selectedDay = ref<DayFilter>('all')
const exporting = ref(false)
const exportError = ref('')
const reportElement = ref<HTMLElement | null>(null)
const dayColors = ['#d96845', '#2f7a65', '#d69a3a', '#6377a6', '#9c6a8d', '#508c9b', '#7e8952']

const visibleDays = computed(() => {
  if (!plan.value) return []
  return selectedDay.value === 'all'
    ? plan.value.days
    : plan.value.days.filter((day) => day.day_index === selectedDay.value)
})

const dateRange = computed(() => {
  if (!plan.value) return ''
  return `${dayjs(plan.value.start_date).format('M月D日')} — ${dayjs(plan.value.end_date).format('M月D日')}`
})

const totalStops = computed(() => plan.value?.days.reduce((sum, day) => sum + day.attractions.length, 0) || 0)

function weatherForDay(day: DayPlan) {
  return plan.value?.weather_info.find((item) => item.date === day.date)
    || plan.value?.weather_info[day.day_index]
}

function mealLabel(meal: Meal): string {
  return ({ breakfast: '早餐', lunch: '午餐', dinner: '晚餐', snack: '加餐' } as Record<string, string>)[meal.type] || meal.type
}

function formatMoney(value?: number | null): string {
  return new Intl.NumberFormat('zh-CN').format(Number(value || 0))
}

function wait(milliseconds: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds))
}

function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result || ''))
    reader.onerror = () => reject(reader.error || new Error('图片读取失败'))
    reader.readAsDataURL(blob)
  })
}

async function fetchImageAsDataUrl(url: string): Promise<string | null> {
  const controller = new AbortController()
  const timeoutId = window.setTimeout(() => controller.abort(), 8_000)
  try {
    const response = await fetch(url, {
      mode: 'cors',
      credentials: 'omit',
      cache: 'force-cache',
      signal: controller.signal,
    })
    if (!response.ok) return null
    const blob = await response.blob()
    if (!blob.type.startsWith('image/')) return null
    return await blobToDataUrl(blob)
  } catch {
    return null
  } finally {
    window.clearTimeout(timeoutId)
  }
}

async function prepareExportImages(root: HTMLElement): Promise<Map<string, string>> {
  const urls = Array.from(root.querySelectorAll<HTMLElement>('[data-export-image-url]'))
    .map((element) => element.dataset.exportImageUrl || '')
    .filter(Boolean)
  const uniqueUrls = Array.from(new Set(urls))
  const entries = await Promise.all(
    uniqueUrls.map(async (url) => [url, await fetchImageAsDataUrl(url)] as const),
  )
  return new Map(
    entries.filter((entry): entry is readonly [string, string] => Boolean(entry[1])),
  )
}

function calculateSafeCanvasScale(element: HTMLElement): number {
  const width = Math.max(1, element.scrollWidth)
  const height = Math.max(1, element.scrollHeight)
  const preferredScale = Math.min(1.5, window.devicePixelRatio || 1)
  const maxCanvasArea = 12_000_000
  const maxCanvasDimension = 16_000
  return Math.max(0.5, Math.min(
    preferredScale,
    Math.sqrt(maxCanvasArea / (width * height)),
    maxCanvasDimension / width,
    maxCanvasDimension / height,
  ))
}

async function exportPdf(): Promise<void> {
  if (!reportElement.value || !plan.value) return
  exportError.value = ''
  exporting.value = true
  selectedDay.value = 'all'
  await nextTick()
  await wait(700)

  try {
    const [{ default: html2canvas }, { jsPDF }] = await Promise.all([
      import('html2canvas'),
      import('jspdf'),
    ])
    const exportImages = await prepareExportImages(reportElement.value)
    const canvas = await html2canvas(reportElement.value, {
      scale: calculateSafeCanvasScale(reportElement.value),
      useCORS: false,
      allowTaint: false,
      backgroundColor: '#f4f1e9',
      windowWidth: reportElement.value.scrollWidth,
      windowHeight: reportElement.value.scrollHeight,
      imageTimeout: 0,
      onclone: (_document, clonedReport) => {
        clonedReport.querySelectorAll<HTMLElement>('[data-pdf-only]').forEach((element) => {
          element.style.display = 'block'
        })
        clonedReport.querySelectorAll<HTMLElement>('[data-export-image-url]').forEach((element) => {
          const originalUrl = element.dataset.exportImageUrl || ''
          const dataUrl = exportImages.get(originalUrl)
          if (dataUrl) {
            element.style.backgroundImage = `url("${dataUrl}")`
          } else {
            element.style.backgroundImage = 'linear-gradient(145deg, #e3e9e1, #f1e6db)'
            element.classList.add('export-image-fallback')
            element.textContent = 'PHOTO'
          }
        })
      },
    })
    const pdf = new jsPDF('p', 'mm', 'a4')
    const pageWidth = pdf.internal.pageSize.getWidth()
    const pageHeight = pdf.internal.pageSize.getHeight()
    const margin = 8
    const imageWidth = pageWidth - margin * 2
    const usablePageHeight = pageHeight - margin * 2
    const pagePixelHeight = Math.max(1, Math.floor((usablePageHeight * canvas.width) / imageWidth))
    let sourceY = 0
    let pageIndex = 0

    while (sourceY < canvas.height) {
      const sliceHeight = Math.min(pagePixelHeight, canvas.height - sourceY)
      const pageCanvas = document.createElement('canvas')
      pageCanvas.width = canvas.width
      pageCanvas.height = sliceHeight
      const context = pageCanvas.getContext('2d')
      if (!context) throw new Error('无法创建 PDF 页面画布')
      context.fillStyle = '#f4f1e9'
      context.fillRect(0, 0, pageCanvas.width, pageCanvas.height)
      context.drawImage(
        canvas,
        0,
        sourceY,
        canvas.width,
        sliceHeight,
        0,
        0,
        canvas.width,
        sliceHeight,
      )
      if (pageIndex > 0) pdf.addPage()
      const renderedHeight = (sliceHeight * imageWidth) / canvas.width
      pdf.addImage(
        pageCanvas.toDataURL('image/jpeg', 0.9),
        'JPEG',
        margin,
        margin,
        imageWidth,
        renderedHeight,
        undefined,
        'FAST',
      )
      sourceY += sliceHeight
      pageIndex += 1
    }
    pdf.save(`${plan.value.city}-${plan.value.start_date}-旅行计划.pdf`)
  } catch (error) {
    console.error(error)
    exportError.value = 'PDF 导出失败。请刷新页面后重试；导出时将自动跳过无法读取的外部图片。'
  } finally {
    exporting.value = false
  }
}
</script>

<template>
  <main class="result-page">
    <AppHeader compact>
      <div class="result-actions" data-html2canvas-ignore>
        <a-button type="text" @click="router.push('/')"><ReloadOutlined /> 重新规划</a-button>
        <a-button type="primary" :loading="exporting" @click="exportPdf"><DownloadOutlined /> 导出 PDF</a-button>
      </div>
    </AppHeader>

    <div v-if="plan" ref="reportElement" class="trip-report">
      <a-alert
        v-if="exportError"
        class="export-alert"
        type="error"
        show-icon
        closable
        :message="exportError"
        data-html2canvas-ignore
        @close="exportError = ''"
      />
      <section class="result-hero">
        <button class="back-link" data-html2canvas-ignore @click="router.push('/')"><ArrowLeftOutlined /> 返回规划</button>
        <div class="hero-meta"><span>YOUR PERSONAL JOURNEY</span><i></i><span>{{ plan.days.length }} DAYS</span></div>
        <h1><span>去</span>{{ plan.city }}，<br />慢慢走一程</h1>
        <p>{{ plan.overall_suggestions }}</p>
        <div class="trip-facts">
          <div><CalendarOutlined /><span>旅行日期<strong>{{ dateRange }}</strong></span></div>
          <div><EnvironmentOutlined /><span>行程规模<strong>{{ plan.days.length }} 天 · {{ totalStops }} 个目的地</strong></span></div>
          <div><CarOutlined /><span>主要交通<strong>{{ request?.transportation || plan.days[0]?.transportation }}</strong></span></div>
          <div v-if="plan.budget"><WalletOutlined /><span>预计总花费<strong>¥ {{ formatMoney(plan.budget.total) }}</strong></span></div>
        </div>
      </section>

      <section class="map-itinerary-layout">
        <div class="map-column" data-html2canvas-ignore>
          <TripMap :days="plan.days" :selected-day="selectedDay" :colors="dayColors" @change="selectedDay = $event" />
          <p class="map-caption"><span>MAP NOTE</span> 地图路线按照规划结果中的经纬度顺序连接，仅用于行程总览，实际导航请以高德地图实时路线为准。</p>
        </div>

        <section class="pdf-route-overview" data-pdf-only>
          <div class="pdf-route-heading"><span>ROUTE OVERVIEW</span><h2>每日路线总览</h2><p>交互地图已转换为适合打印的逐日站点列表。</p></div>
          <article v-for="day in plan.days" :key="`pdf-route-${day.day_index}`">
            <strong :style="{ color: dayColors[day.day_index % dayColors.length] }">DAY {{ String(day.day_index + 1).padStart(2, '0') }}</strong>
            <div>
              <span v-for="(attraction, index) in day.attractions" :key="`pdf-stop-${day.day_index}-${attraction.name}`">
                <i :style="{ background: dayColors[day.day_index % dayColors.length] }">{{ index + 1 }}</i>{{ attraction.name }}
              </span>
            </div>
          </article>
        </section>

        <div class="itinerary-column">
          <div class="column-title">
            <div><span>DAILY ITINERARY</span><h2>{{ selectedDay === 'all' ? '逐日行程' : `第 ${selectedDay + 1} 天` }}</h2></div>
            <small>{{ visibleDays.length }} DAY{{ visibleDays.length > 1 ? 'S' : '' }}</small>
          </div>

          <article v-for="day in visibleDays" :key="day.day_index" class="day-card" :style="{ '--day-color': dayColors[day.day_index % dayColors.length] }">
            <header class="day-header">
              <div class="day-number"><small>DAY</small><strong>{{ String(day.day_index + 1).padStart(2, '0') }}</strong></div>
              <div class="day-title">
                <span>{{ dayjs(day.date).format('YYYY年M月D日 · dddd') }}</span>
                <h3>{{ day.description || `探索${plan.city}的第${day.day_index + 1}天` }}</h3>
              </div>
              <div v-if="weatherForDay(day)" class="day-weather"><CloudOutlined /><span>{{ weatherForDay(day)?.day_weather }}<strong>{{ weatherForDay(day)?.day_temp }}°</strong></span></div>
            </header>

            <div class="attraction-list">
              <div v-for="(attraction, index) in day.attractions" :key="`${day.day_index}-${attraction.name}`" class="attraction-item">
                <div class="timeline-index"><span>{{ index + 1 }}</span><i v-if="index < day.attractions.length - 1"></i></div>
                <div class="attraction-content">
                  <div
                    v-if="attraction.image_url"
                    class="attraction-image"
                    :data-export-image-url="attraction.image_url"
                    :style="{ backgroundImage: `url(${attraction.image_url})` }"
                  ></div>
                  <div v-else class="attraction-image image-fallback"><EnvironmentOutlined /></div>
                  <div class="attraction-copy">
                    <div class="attraction-topline"><small>{{ attraction.category || '景点' }}</small><span v-if="attraction.rating"><StarFilled /> {{ attraction.rating }}</span></div>
                    <h4>{{ attraction.name }}</h4>
                    <p>{{ attraction.description }}</p>
                    <div class="attraction-meta">
                      <span><EnvironmentOutlined /> {{ attraction.address }}</span>
                      <span>约 {{ attraction.visit_duration }} 分钟</span>
                      <span v-if="attraction.ticket_price">门票 ¥{{ attraction.ticket_price }}</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            <div class="day-extras">
              <div v-if="day.meals.length" class="extra-block">
                <div class="extra-title"><CoffeeOutlined /><span>今日餐食</span></div>
                <div class="meal-chips">
                  <div v-for="meal in day.meals" :key="`${meal.type}-${meal.name}`">
                    <small>{{ mealLabel(meal) }}</small><strong>{{ meal.name }}</strong><span v-if="meal.estimated_cost">¥{{ meal.estimated_cost }}</span>
                  </div>
                </div>
              </div>
              <div v-if="day.hotel" class="extra-block hotel-block">
                <div class="extra-title"><HomeOutlined /><span>今晚住宿</span></div>
                <div class="hotel-summary">
                  <div><strong>{{ day.hotel.name }}</strong><span>{{ day.hotel.address || day.accommodation }}</span></div>
                  <b v-if="day.hotel.estimated_cost">¥{{ day.hotel.estimated_cost }}<small>/晚</small></b>
                </div>
              </div>
            </div>
          </article>
        </div>
      </section>

      <section v-if="plan.weather_info.length" class="weather-section">
        <div class="section-heading"><span>WEATHER OUTLOOK</span><h2>旅途天气</h2><p>根据温度与天气灵活调整每日穿搭和出发时间。</p></div>
        <div class="weather-grid">
          <div v-for="(weather, index) in plan.weather_info" :key="`${weather.date}-${index}`" class="weather-card">
            <div><small>DAY {{ index + 1 }}</small><strong>{{ dayjs(weather.date).format('M月D日') }}</strong></div>
            <CloudOutlined />
            <div class="weather-temp"><strong>{{ weather.day_temp }}°</strong><span>{{ weather.day_weather }}</span></div>
            <p>夜间 {{ weather.night_temp }}° · {{ weather.night_weather }}<br />{{ weather.wind_direction }}风 {{ weather.wind_power }}级</p>
          </div>
        </div>
      </section>

      <section v-if="plan.budget" class="budget-section">
        <div class="budget-intro"><span>TRIP BUDGET</span><h2>预算一览</h2><p>此预算为行程规划阶段的预估值，实际费用可能随季节与预订时间变化。</p></div>
        <div class="budget-total"><small>预计总费用</small><strong><sup>¥</sup>{{ formatMoney(plan.budget.total) }}</strong><span>{{ plan.days.length }} 天行程</span></div>
        <div class="budget-items">
          <div><i class="dot attractions"></i><span>景点门票</span><strong>¥{{ formatMoney(plan.budget.total_attractions) }}</strong></div>
          <div><i class="dot hotels"></i><span>住宿</span><strong>¥{{ formatMoney(plan.budget.total_hotels) }}</strong></div>
          <div><i class="dot meals"></i><span>餐饮</span><strong>¥{{ formatMoney(plan.budget.total_meals) }}</strong></div>
          <div><i class="dot transport"></i><span>交通</span><strong>¥{{ formatMoney(plan.budget.total_transportation) }}</strong></div>
        </div>
      </section>

      <footer class="report-footer"><CheckCircleFilled /><span>行程已就绪</span><p>愿你带着好奇出发，带着故事回来。</p><small>GENERATED BY HELLOAGENTS · 寻迹</small></footer>
    </div>

    <section v-else class="empty-result">
      <div class="empty-compass"><EnvironmentOutlined /></div>
      <p>NO JOURNEY FOUND</p>
      <h1>还没有可以展示的行程</h1>
      <span>旅行计划只保存在当前浏览器会话中，请先完成一次规划。</span>
      <a-button type="primary" size="large" @click="router.push('/')">开始规划</a-button>
    </section>
  </main>
</template>

<style scoped>
.result-page { min-height: 100vh; background: #f4f1e9; }
.result-actions { display: flex; gap: 8px; }
.trip-report { padding-bottom: 0; }
.export-alert { width: min(1320px, calc(100% - 64px)); margin: 16px auto 0; }
.result-hero { width: min(1320px, calc(100% - 64px)); margin: 0 auto; padding: 70px 0 56px; position: relative; }
.result-hero::after { content: ''; position: absolute; width: 430px; height: 280px; right: 20px; top: 20px; border: 1px solid rgba(43,91,80,.12); border-radius: 50%; transform: rotate(-12deg); box-shadow: 0 0 0 55px rgba(43,91,80,.025), 0 0 0 110px rgba(43,91,80,.018); pointer-events: none; }
.back-link { position: absolute; top: 6px; left: 0; padding: 0; display: inline-flex; align-items: center; gap: 7px; border: 0; background: transparent; color: #71807c; font: inherit; font-size: 12px; cursor: pointer; }
.back-link:hover { color: #d96845; }
.hero-meta { display: flex; align-items: center; gap: 12px; margin-bottom: 16px; color: #d96845; font-size: 9px; font-weight: 700; letter-spacing: .19em; }
.hero-meta i { width: 32px; height: 1px; background: #d7b09f; }
.result-hero h1 { margin: 0; font-family: 'Noto Serif SC', 'Songti SC', serif; color: #173b34; font-size: clamp(48px, 6vw, 78px); font-weight: 600; line-height: 1.12; letter-spacing: -.04em; }
.result-hero h1 span { display: inline-block; margin-right: 14px; color: #d96845; font-size: .4em; font-style: italic; vertical-align: top; transform: translateY(12px); }
.result-hero > p { max-width: 760px; margin: 25px 0 34px; color: #687773; font-size: 14px; line-height: 1.85; }
.trip-facts { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border-top: 1px solid #d9d5ca; border-bottom: 1px solid #d9d5ca; }
.trip-facts > div { padding: 17px 18px; display: flex; align-items: center; gap: 11px; }
.trip-facts > div:first-child { padding-left: 0; }.trip-facts > div + div { border-left: 1px solid #d9d5ca; }
.trip-facts > div > span:first-child { color: #d96845; font-size: 19px; }
.trip-facts div span:last-child { display: flex; flex-direction: column; color: #8a9591; font-size: 9px; letter-spacing: .06em; }
.trip-facts strong { margin-top: 3px; color: #344d48; font-size: 12px; letter-spacing: 0; }
.map-itinerary-layout { width: min(1440px, calc(100% - 48px)); margin: 0 auto; display: grid; grid-template-columns: minmax(0, 1.08fr) minmax(440px, .92fr); gap: 32px; align-items: start; }
.map-column { position: sticky; top: 16px; }
.map-caption { margin: 12px 8px 0; color: #87918e; font-size: 10px; line-height: 1.6; }.map-caption span { margin-right: 8px; color: #d96845; font-weight: 700; letter-spacing: .13em; }
.pdf-route-overview { display: none; padding: 28px; border-radius: 24px; background: #e9e5da; }
.pdf-route-heading span { color: #d96845; font-size: 9px; font-weight: 700; letter-spacing: .18em; }
.pdf-route-heading h2 { margin: 6px 0 5px; color: #203e38; font-family: 'Noto Serif SC', 'Songti SC', serif; font-size: 27px; }
.pdf-route-heading p { margin: 0 0 22px; color: #7b8985; font-size: 10px; }
.pdf-route-overview article { padding: 16px 0; border-top: 1px solid #d2cdc1; }
.pdf-route-overview article > strong { display: block; margin-bottom: 10px; font-family: Georgia, serif; font-size: 13px; letter-spacing: .08em; }
.pdf-route-overview article > div { display: flex; flex-direction: column; gap: 9px; }
.pdf-route-overview article span { display: flex; align-items: center; gap: 8px; color: #344d48; font-size: 11px; }
.pdf-route-overview article i { width: 22px; height: 22px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 50%; color: #fff; font-style: normal; font-size: 9px; font-weight: 700; }
.itinerary-column { min-width: 0; }
.column-title { min-height: 65px; margin-bottom: 16px; display: flex; align-items: flex-start; justify-content: space-between; }
.column-title span, .section-heading > span, .budget-intro > span { color: #d96845; font-size: 9px; font-weight: 700; letter-spacing: .18em; }
.column-title h2, .section-heading h2, .budget-intro h2 { margin: 5px 0 0; font-family: 'Noto Serif SC', 'Songti SC', serif; color: #203e38; font-size: 28px; }
.column-title small { margin-top: 12px; color: #9ca4a1; font-size: 9px; letter-spacing: .14em; }
.day-card { margin-bottom: 22px; border-radius: 22px; overflow: hidden; background: rgba(255,255,255,.86); box-shadow: 0 14px 38px rgba(35,63,57,.08); }
.day-header { padding: 20px 22px; display: grid; grid-template-columns: auto 1fr auto; gap: 15px; align-items: center; border-bottom: 1px solid #ece8df; }
.day-number { width: 52px; height: 56px; display: flex; flex-direction: column; align-items: center; justify-content: center; border-radius: 13px; color: #fff; background: var(--day-color); }
.day-number small { font-size: 7px; letter-spacing: .16em; }.day-number strong { font-family: Georgia, serif; font-size: 22px; font-style: italic; font-weight: 400; }
.day-title span { color: #8a9591; font-size: 9px; }.day-title h3 { margin: 4px 0 0; color: #29453f; font-size: 14px; line-height: 1.45; }
.day-weather { display: flex; align-items: center; gap: 7px; color: var(--day-color); }.day-weather > span:first-child { font-size: 21px; }.day-weather > span:last-child { display: flex; flex-direction: column; color: #687773; font-size: 9px; }.day-weather strong { color: #29453f; font-size: 16px; }
.attraction-list { padding: 22px 22px 8px; }
.attraction-item { display: grid; grid-template-columns: 28px 1fr; gap: 10px; }
.timeline-index { display: flex; flex-direction: column; align-items: center; }
.timeline-index span { width: 25px; height: 25px; display: grid; place-items: center; flex: 0 0 auto; border: 1px solid rgba(47,122,101,.38); border-radius: 50%; background: #edf4f1; color: var(--day-color); font-size: 10px; font-weight: 700; }
.timeline-index i { width: 1px; min-height: 104px; flex: 1; background: repeating-linear-gradient(to bottom, #d8d7d1 0, #d8d7d1 4px, transparent 4px, transparent 8px); }
.attraction-content { min-width: 0; padding-bottom: 20px; display: grid; grid-template-columns: 92px 1fr; gap: 14px; }
.attraction-image { min-height: 94px; border-radius: 12px; background-size: cover; background-position: center; }
.export-image-fallback { display: grid; place-items: center; color: #b07a66; font-family: Georgia, serif; font-size: 8px; letter-spacing: .14em; }
.image-fallback { display: grid; place-items: center; background: linear-gradient(145deg, #e3e9e1, #f1e6db); color: #d96845; font-size: 24px; }
.attraction-copy { min-width: 0; }.attraction-topline { display: flex; justify-content: space-between; gap: 8px; }.attraction-topline small { color: var(--day-color); font-size: 8px; font-weight: 700; letter-spacing: .12em; }.attraction-topline span { color: #d29a3d; font-size: 10px; }
.attraction-copy h4 { margin: 4px 0 6px; color: #29453f; font-size: 15px; }.attraction-copy > p { display: -webkit-box; margin: 0 0 8px; overflow: hidden; color: #73817d; font-size: 10px; line-height: 1.6; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }
.attraction-meta { display: flex; flex-wrap: wrap; gap: 5px 10px; color: #919a97; font-size: 8px; }.attraction-meta span:first-child { max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.day-extras { padding: 0 22px 22px; display: grid; gap: 10px; }
.extra-block { padding: 13px 14px; border-radius: 13px; background: #f4f1ea; }.extra-title { display: flex; align-items: center; gap: 6px; margin-bottom: 9px; color: var(--day-color); font-size: 10px; font-weight: 700; }
.meal-chips { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px; }.meal-chips > div { min-width: 0; display: flex; flex-direction: column; }.meal-chips small { color: #979f9c; font-size: 8px; }.meal-chips strong { overflow: hidden; color: #344d48; font-size: 10px; text-overflow: ellipsis; white-space: nowrap; }.meal-chips span { color: #d96845; font-size: 8px; }
.hotel-summary { display: flex; justify-content: space-between; gap: 10px; }.hotel-summary > div { min-width: 0; display: flex; flex-direction: column; }.hotel-summary strong { color: #344d48; font-size: 11px; }.hotel-summary span { overflow: hidden; color: #939c99; font-size: 8px; text-overflow: ellipsis; white-space: nowrap; }.hotel-summary b { color: #d96845; font-size: 14px; white-space: nowrap; }.hotel-summary b small { color: #9ca4a1; font-size: 7px; font-weight: 400; }
.weather-section { width: min(1320px, calc(100% - 64px)); margin: 100px auto 0; padding: 48px; border-radius: 28px; background: #173f37; color: #fff; }
.section-heading { margin-bottom: 28px; }.section-heading > span { color: #e9a48c; }.section-heading h2 { color: #fff; font-size: 32px; }.section-heading p { margin: 6px 0 0; color: #a9c0ba; font-size: 11px; }
.weather-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 1px; background: rgba(255,255,255,.14); }
.weather-card { min-height: 192px; padding: 20px; display: grid; grid-template-columns: 1fr auto; align-content: space-between; background: #173f37; }.weather-card > div:first-child { display: flex; flex-direction: column; }.weather-card small { color: #80a69c; font-size: 8px; letter-spacing: .13em; }.weather-card > div:first-child strong { margin-top: 4px; font-size: 12px; }.weather-card > span { color: #e9a48c; font-size: 25px; }.weather-temp { grid-column: 1 / -1; display: flex; align-items: flex-end; gap: 8px; }.weather-temp strong { font-family: Georgia, serif; font-size: 36px; font-weight: 400; }.weather-temp span { padding-bottom: 5px; color: #c1d2cd; font-size: 11px; }.weather-card p { grid-column: 1 / -1; margin: 0; color: #8eada5; font-size: 9px; line-height: 1.6; }
.budget-section { width: min(1120px, calc(100% - 64px)); margin: 100px auto; display: grid; grid-template-columns: 1fr auto 1.2fr; align-items: center; gap: 50px; }
.budget-intro h2 { font-size: 32px; }.budget-intro p { max-width: 310px; color: #85908c; font-size: 11px; line-height: 1.7; }
.budget-total { width: 190px; height: 190px; display: flex; flex-direction: column; align-items: center; justify-content: center; border: 1px solid #d8d1c4; border-radius: 50%; box-shadow: inset 0 0 0 10px #f4f1e9, inset 0 0 0 11px rgba(217,104,69,.25); }.budget-total small { color: #8e9894; font-size: 9px; }.budget-total > strong { margin: 5px 0 0; color: #d96845; font-family: Georgia, serif; font-size: 39px; font-weight: 400; }.budget-total sup { margin-right: 3px; font-size: 16px; }.budget-total span { color: #a1a8a5; font-size: 8px; }
.budget-items { display: grid; grid-template-columns: 1fr 1fr; gap: 15px 28px; }.budget-items > div { padding-bottom: 11px; display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 8px; border-bottom: 1px solid #ded9cf; }.budget-items .dot { width: 8px; height: 8px; border-radius: 50%; }.dot.attractions { background: #d96845; }.dot.hotels { background: #2f7a65; }.dot.meals { background: #d69a3a; }.dot.transport { background: #6377a6; }.budget-items span { color: #75827e; font-size: 10px; }.budget-items strong { color: #304b45; font-size: 12px; }
.report-footer { min-height: 190px; padding: 35px 24px; display: flex; flex-direction: column; align-items: center; justify-content: center; background: #ece7dc; color: #2f7a65; }.report-footer > span:first-child { font-size: 24px; }.report-footer > span:nth-child(2) { margin-top: 9px; font-family: 'Noto Serif SC', 'Songti SC', serif; color: #29453f; font-size: 19px; }.report-footer p { margin: 5px 0 16px; color: #7e8b87; font-size: 11px; }.report-footer small { color: #9ca4a1; font-size: 7px; letter-spacing: .15em; }
.empty-result { min-height: calc(100vh - 66px); padding: 40px 20px; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; }.empty-compass { width: 74px; height: 74px; display: grid; place-items: center; border-radius: 50%; background: #e6ded1; color: #d96845; font-size: 30px; }.empty-result > p { margin: 22px 0 6px; color: #d96845; font-size: 9px; letter-spacing: .2em; }.empty-result h1 { margin: 0; color: #29453f; font-family: 'Noto Serif SC', 'Songti SC', serif; font-size: 30px; }.empty-result > span { margin: 10px 0 24px; color: #7f8c88; font-size: 12px; }

@media (max-width: 1100px) {
  .map-itinerary-layout { grid-template-columns: 1fr; width: min(900px, calc(100% - 40px)); }
  .map-column { position: static; }
  .trip-facts { grid-template-columns: 1fr 1fr; }.trip-facts > div:nth-child(3) { border-left: 0; }.trip-facts > div:nth-child(n+3) { border-top: 1px solid #d9d5ca; }
  .budget-section { grid-template-columns: 1fr auto; }.budget-items { grid-column: 1 / -1; }
}
@media (max-width: 700px) {
  .result-actions .ant-btn:first-child { display: none; }
  .result-hero { width: calc(100% - 32px); padding-top: 58px; }.result-hero h1 { font-size: 45px; }.result-hero::after { display: none; }
  .trip-facts { grid-template-columns: 1fr; }.trip-facts > div { padding-left: 0; border-left: 0 !important; }.trip-facts > div + div { border-top: 1px solid #d9d5ca; }
  .map-itinerary-layout { width: calc(100% - 24px); gap: 22px; }
  .day-header { grid-template-columns: auto 1fr; }.day-weather { grid-column: 2; }
  .attraction-content { grid-template-columns: 74px 1fr; }.attraction-image { min-height: 86px; }
  .meal-chips { grid-template-columns: 1fr; }
  .weather-section { width: calc(100% - 24px); margin-top: 64px; padding: 28px 20px; }.weather-grid { grid-template-columns: 1fr 1fr; }
  .budget-section { width: calc(100% - 32px); margin: 64px auto; grid-template-columns: 1fr; gap: 28px; }.budget-total { margin: 0 auto; }.budget-items { grid-column: auto; grid-template-columns: 1fr; }
}
</style>
