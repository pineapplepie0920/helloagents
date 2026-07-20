<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref, shallowRef } from 'vue'
import { useRouter } from 'vue-router'
import type { Dayjs } from 'dayjs'
import dayjs from 'dayjs'
import {
  ArrowRightOutlined,
  BulbOutlined,
  CalendarOutlined,
  EnvironmentOutlined,
  SafetyCertificateOutlined,
} from '@ant-design/icons-vue'
import AppHeader from '@/components/AppHeader.vue'
import PlanningLoader from '@/components/PlanningLoader.vue'
import { createTripPlan, getApiErrorMessage, getSystemHealth, isRequestCanceled } from '@/api/trip'
import { saveTrip } from '@/utils/tripStorage'
import type { Budget, TripPlanRequest } from '@/types/trip'

const router = useRouter()
const loading = ref(false)
const errorMessage = ref('')
const activeRequest = shallowRef<AbortController | null>(null)
const healthState = ref<'checking' | 'ready' | 'warning' | 'offline'>('checking')
const healthWarning = ref('')

const form = reactive({
  city: '',
  dates: [dayjs().add(7, 'day'), dayjs().add(9, 'day')] as Dayjs[],
  preferences: ['人文历史', '当地美食'] as string[],
  accommodation: '舒适型',
  transportation: '公共交通',
  budget: 3000,
})

const popularCities = ['杭州', '成都', '北京', '厦门', '西安', '长沙']
const preferenceOptions = [
  { label: '人文历史', value: '人文历史' },
  { label: '自然风光', value: '自然风光' },
  { label: '当地美食', value: '当地美食' },
  { label: '亲子体验', value: '亲子体验' },
  { label: '小众漫游', value: '小众漫游' },
  { label: '摄影打卡', value: '摄影打卡' },
]

const tripDays = computed(() => {
  if (form.dates.length !== 2) return 0
  return Math.max(1, form.dates[1].startOf('day').diff(form.dates[0].startOf('day'), 'day') + 1)
})

function disabledDate(current: Dayjs): boolean {
  return current && current < dayjs().startOf('day')
}

const cityRules = [
  {
    validator: async (_rule: unknown, value: string) => {
      if (!value?.trim()) throw new Error('请输入想去的城市')
      if (value.trim().length > 80) throw new Error('城市名称不能超过 80 个字')
    },
    trigger: ['blur', 'change'],
  },
]

const dateRules = [
  {
    validator: async () => {
      if (form.dates.length !== 2) throw new Error('请选择旅行日期')
      if (tripDays.value > 14) throw new Error('单次行程最多支持 14 天')
    },
    trigger: 'change',
  },
]

function buildBudget(): Budget {
  return {
    total_attractions: 0,
    total_hotels: 0,
    total_meals: 0,
    total_transportation: 0,
    total: Number(form.budget || 0),
  }
}

async function handleSubmit(): Promise<void> {
  errorMessage.value = ''
  const request: TripPlanRequest = {
    city: form.city.trim(),
    preferences: form.preferences.join('、'),
    accommodation: form.accommodation,
    days: tripDays.value,
    start_date: form.dates[0].format('YYYY-MM-DD'),
    end_date: form.dates[1].format('YYYY-MM-DD'),
    budget: buildBudget(),
    transportation: form.transportation,
  }

  loading.value = true
  const controller = new AbortController()
  activeRequest.value = controller
  try {
    const plan = await createTripPlan(request, controller.signal)
    saveTrip(plan, request)
    await router.push('/result')
  } catch (error) {
    if (!isRequestCanceled(error)) errorMessage.value = getApiErrorMessage(error)
  } finally {
    if (activeRequest.value === controller) activeRequest.value = null
    loading.value = false
  }
}

function cancelPlanning(): void {
  activeRequest.value?.abort()
}

async function checkHealth(): Promise<void> {
  try {
    const health = await getSystemHealth()
    if (!health.services.amap_configured) {
      healthState.value = 'warning'
      healthWarning.value = '后端尚未配置 AMAP_API_KEY，配置完成后才能生成真实地点行程。'
      return
    }
    healthState.value = 'ready'
    healthWarning.value = ''
  } catch {
    healthState.value = 'offline'
    healthWarning.value = '暂时无法连接后端服务，请确认 API 已在 8000 端口启动。'
  }
}

onBeforeUnmount(cancelPlanning)
onMounted(checkHealth)
</script>

<template>
  <main class="planner-page">
    <AppHeader transparent>
      <button class="header-note" :class="`is-${healthState}`" type="button" @click="checkHealth">
        <SafetyCertificateOutlined />
        {{ healthState === 'ready' ? '规划服务已就绪' : healthState === 'checking' ? '正在检查服务' : '服务需要检查' }}
      </button>
    </AppHeader>

    <section class="hero-layout">
      <div class="hero-copy">
        <p class="section-kicker"><span></span> YOUR JOURNEY, BEAUTIFULLY PLANNED</p>
        <h1>把想去的地方，<br />编织成一段<em>好走的旅程</em></h1>
        <p class="hero-intro">告诉我们你向往的城市和旅行方式，AI 会结合真实景点、天气与住宿信息，为你排好每一天。</p>
        <div class="hero-proof">
          <div><strong>01</strong><span>真实地点<br />地图路线</span></div>
          <div><strong>02</strong><span>逐日天气<br />智能编排</span></div>
          <div><strong>03</strong><span>完整预算<br />随身导出</span></div>
        </div>

        <div class="route-sketch" aria-hidden="true">
          <div class="sketch-card sketch-card-a"><EnvironmentOutlined /><span>发现目的地</span></div>
          <div class="sketch-line"><i></i><i></i><i></i></div>
          <div class="sketch-card sketch-card-b"><CalendarOutlined /><span>生成日程</span></div>
        </div>
      </div>

      <div class="planner-card-wrap">
        <div class="planner-card">
          <div class="card-heading">
            <div>
              <p>START A NEW JOURNEY</p>
              <h2>今天，想去哪里？</h2>
            </div>
            <span class="card-index">01</span>
          </div>

          <a-alert v-if="errorMessage" class="form-alert" type="error" show-icon closable :message="errorMessage" @close="errorMessage = ''" />
          <a-alert v-else-if="healthWarning" class="form-alert" type="warning" show-icon :message="healthWarning" />

          <a-form :model="form" layout="vertical" @finish="handleSubmit">
            <a-form-item label="目的地" name="city" :rules="cityRules">
              <a-input v-model:value="form.city" size="large" placeholder="例如：杭州" allow-clear>
                <template #prefix><EnvironmentOutlined /></template>
              </a-input>
              <div class="quick-cities">
                <button v-for="city in popularCities" :key="city" type="button" @click="form.city = city">{{ city }}</button>
              </div>
            </a-form-item>

            <div class="form-grid two-columns">
              <a-form-item label="旅行日期" name="dates" :rules="dateRules">
                <a-range-picker v-model:value="form.dates" size="large" :disabled-date="disabledDate" format="MM月DD日" style="width: 100%" />
              </a-form-item>
              <a-form-item label="旅行天数">
                <div class="days-display"><strong>{{ tripDays }}</strong><span>天</span><small>自动计算</small></div>
              </a-form-item>
            </div>

            <a-form-item label="旅行偏好" name="preferences" :rules="[{ required: true, type: 'array', min: 1, message: '至少选择一种偏好' }]">
              <a-select v-model:value="form.preferences" mode="tags" size="large" placeholder="选择或输入你的偏好" :options="preferenceOptions" :max-tag-count="3" />
            </a-form-item>

            <div class="form-grid two-columns">
              <a-form-item label="住宿偏好">
                <a-select v-model:value="form.accommodation" size="large">
                  <a-select-option value="经济型">经济型</a-select-option>
                  <a-select-option value="舒适型">舒适型</a-select-option>
                  <a-select-option value="高端型">高端型</a-select-option>
                  <a-select-option value="特色民宿">特色民宿</a-select-option>
                </a-select>
              </a-form-item>
              <a-form-item label="总预算">
                <a-input-number v-model:value="form.budget" size="large" :min="0" :step="500" :precision="0" style="width: 100%">
                  <template #prefix>¥</template>
                  <template #addonAfter>人民币</template>
                </a-input-number>
              </a-form-item>
            </div>

            <a-form-item label="市内交通">
              <a-segmented v-model:value="form.transportation" block :options="['公共交通', '自驾', '打车为主']" />
            </a-form-item>

            <a-button class="plan-button" type="primary" html-type="submit" size="large" block>
              为我生成专属行程 <ArrowRightOutlined />
            </a-button>
          </a-form>

          <p class="form-footnote"><BulbOutlined /> 行程由 AI 生成，出发前请再次确认开放时间与票价</p>
        </div>
      </div>
    </section>

    <footer class="planner-footer">
      <span>HELLOAGENTS TRIP PLANNER</span>
      <span>DESIGNED FOR UNHURRIED JOURNEYS</span>
    </footer>

    <PlanningLoader v-if="loading" :city="form.city || '目的地'" @cancel="cancelPlanning" />
  </main>
</template>

<style scoped>
.planner-page { min-height: 100vh; position: relative; overflow: hidden; background: #f4f1e9; }
.planner-page::before { content: ''; position: absolute; width: 680px; height: 680px; left: -260px; top: -240px; border-radius: 50%; background: #dfe9df; filter: blur(1px); opacity: .7; }
.planner-page::after { content: ''; position: absolute; width: 420px; height: 420px; right: -110px; bottom: -220px; border-radius: 50%; border: 1px solid rgba(217,104,69,.18); box-shadow: 0 0 0 70px rgba(217,104,69,.035), 0 0 0 140px rgba(217,104,69,.025); }
.header-note { display: inline-flex; align-items: center; gap: 7px; padding: 6px 9px; border: 0; border-radius: 9px; background: transparent; color: #596b67; font: inherit; font-size: 12px; cursor: pointer; }
.header-note.is-ready { color: #2f7a65; background: rgba(47,122,101,.08); }
.header-note.is-warning, .header-note.is-offline { color: #b05f3f; background: rgba(217,104,69,.08); }
.hero-layout { width: min(1320px, calc(100% - 64px)); min-height: calc(100vh - 130px); margin: 0 auto; padding: 34px 0 64px; display: grid; grid-template-columns: minmax(0, 1.02fr) minmax(460px, .82fr); align-items: center; gap: clamp(54px, 7vw, 120px); position: relative; z-index: 2; }
.hero-copy { padding: 18px 0 30px; }
.section-kicker { display: flex; align-items: center; gap: 12px; margin: 0 0 22px; color: #61726e; font-size: 10px; font-weight: 700; letter-spacing: .2em; }
.section-kicker span { width: 38px; height: 1px; background: #d96845; }
h1 { margin: 0; font-family: 'Noto Serif SC', 'Songti SC', STSong, serif; color: #173b34; font-size: clamp(46px, 5.3vw, 76px); font-weight: 600; line-height: 1.22; letter-spacing: -.035em; }
h1 em { color: #d96845; font-style: normal; position: relative; }
h1 em::after { content: ''; position: absolute; height: 8px; left: 3px; right: 3px; bottom: 2px; background: rgba(237,183,82,.24); z-index: -1; transform: rotate(-1deg); }
.hero-intro { max-width: 590px; margin: 28px 0 32px; color: #65746f; font-size: 16px; line-height: 1.9; }
.hero-proof { display: flex; gap: 0; width: min(540px, 100%); border-top: 1px solid #d9d5ca; border-bottom: 1px solid #d9d5ca; }
.hero-proof > div { flex: 1; padding: 17px 12px 17px 0; display: flex; align-items: center; gap: 10px; }
.hero-proof > div + div { padding-left: 18px; border-left: 1px solid #d9d5ca; }
.hero-proof strong { font-family: Georgia, serif; color: #d96845; font-size: 22px; font-style: italic; font-weight: 400; }
.hero-proof span { color: #52635f; font-size: 11px; line-height: 1.55; }
.route-sketch { width: 470px; max-width: 88%; height: 86px; margin: 35px 0 0 12px; position: relative; }
.sketch-card { position: absolute; z-index: 2; display: inline-flex; align-items: center; gap: 8px; padding: 10px 13px; border-radius: 12px; background: rgba(255,255,255,.72); color: #274a43; font-size: 11px; box-shadow: 0 8px 28px rgba(35,65,58,.08); backdrop-filter: blur(5px); }
.sketch-card > span:first-child { color: #d96845; }
.sketch-card-a { left: 0; top: 2px; transform: rotate(-2deg); }
.sketch-card-b { right: 0; bottom: 2px; transform: rotate(2deg); }
.sketch-line { position: absolute; left: 100px; right: 100px; top: 38px; height: 28px; border-top: 1px dashed #c58d73; transform: rotate(7deg); }
.sketch-line i { position: absolute; width: 7px; height: 7px; border-radius: 50%; background: #d96845; top: -4px; }
.sketch-line i:nth-child(1) { left: 8%; }.sketch-line i:nth-child(2) { left: 52%; }.sketch-line i:nth-child(3) { right: 4%; }
.planner-card-wrap { position: relative; }
.planner-card-wrap::before { content: ''; position: absolute; inset: 18px -18px -18px 18px; border: 1px solid rgba(30,70,62,.14); border-radius: 28px; }
.planner-card { position: relative; padding: 30px 32px 24px; border-radius: 26px; background: rgba(255,255,255,.92); box-shadow: 0 30px 80px rgba(27,61,54,.14); backdrop-filter: blur(16px); }
.card-heading { display: flex; align-items: flex-start; justify-content: space-between; padding-bottom: 22px; margin-bottom: 20px; border-bottom: 1px solid #ece8df; }
.card-heading p { margin: 0 0 6px; color: #d96845; font-size: 9px; font-weight: 700; letter-spacing: .18em; }
.card-heading h2 { margin: 0; font-family: 'Noto Serif SC', 'Songti SC', serif; font-size: 25px; color: #203e38; }
.card-index { color: #ddd8cc; font-family: Georgia, serif; font-size: 34px; font-style: italic; }
.form-alert { margin-bottom: 18px; }
.form-grid { display: grid; gap: 14px; }.two-columns { grid-template-columns: minmax(0, 1.45fr) minmax(126px, .75fr); }
.quick-cities { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.quick-cities button { padding: 3px 8px; border: 0; border-radius: 6px; background: #f3f0e9; color: #78837f; font-size: 10px; cursor: pointer; }
.quick-cities button:hover { color: #d96845; background: #f8e9e2; }
.days-display { height: 44px; padding: 0 12px; display: flex; align-items: baseline; border: 1px solid #d9d9d9; border-radius: 12px; background: #faf9f6; }
.days-display strong { color: #d96845; font-size: 22px; }.days-display > span { margin-left: 3px; color: #314b46; font-size: 12px; }.days-display small { margin-left: auto; color: #9aa29f; font-size: 9px; }
.plan-button { height: 50px; margin-top: 4px; border: 0; background: #d96845; box-shadow: 0 12px 26px rgba(217,104,69,.26); }
.plan-button:hover { background: #c65a39 !important; transform: translateY(-1px); }
.form-footnote { margin: 14px 0 0; text-align: center; color: #959d9a; font-size: 10px; }
.planner-footer { width: min(1440px, calc(100% - 56px)); min-height: 54px; margin: 0 auto; display: flex; justify-content: space-between; align-items: center; position: relative; z-index: 2; border-top: 1px solid rgba(84,105,99,.16); color: #8b9692; font-size: 8px; letter-spacing: .17em; }

@media (max-width: 1050px) {
  .hero-layout { grid-template-columns: 1fr; padding-top: 60px; }
  .hero-copy { text-align: center; }
  .section-kicker, .hero-proof { margin-left: auto; margin-right: auto; }
  .hero-intro { margin-left: auto; margin-right: auto; }
  .route-sketch { margin-left: auto; margin-right: auto; }
  .planner-card-wrap { width: min(620px, 100%); margin: 0 auto; }
}
@media (max-width: 640px) {
  .header-note { display: none; }
  .hero-layout { width: calc(100% - 32px); padding: 36px 0 54px; gap: 46px; }
  h1 { font-size: 40px; }
  .hero-intro { margin-top: 20px; font-size: 14px; }
  .hero-proof > div { flex-direction: column; gap: 3px; align-items: flex-start; }
  .hero-proof > div + div { padding-left: 12px; }
  .route-sketch { display: none; }
  .planner-card-wrap::before { display: none; }
  .planner-card { padding: 25px 20px 20px; border-radius: 22px; }
  .form-grid.two-columns { grid-template-columns: 1fr; gap: 0; }
  .planner-footer { width: calc(100% - 32px); }.planner-footer span:last-child { display: none; }
}
</style>
