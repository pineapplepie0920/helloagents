<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { EnvironmentOutlined, CloudOutlined, HomeOutlined, AimOutlined } from '@ant-design/icons-vue'

defineProps<{ city: string }>()
const emit = defineEmits<{ cancel: [] }>()

const currentStep = ref(0)
const steps = [
  { title: '寻找合适的目的地体验', detail: '正在筛选与你偏好匹配的景点', icon: EnvironmentOutlined },
  { title: '读取当地天气', detail: '让每天的安排更从容', icon: CloudOutlined },
  { title: '挑选住宿落脚点', detail: '兼顾位置、预算与舒适度', icon: HomeOutlined },
  { title: '编排行程路线', detail: '正在生成完整的每日计划', icon: AimOutlined },
]

let timer: number | undefined
onMounted(() => {
  timer = window.setInterval(() => {
    if (currentStep.value < steps.length - 1) currentStep.value += 1
  }, 6500)
})
onBeforeUnmount(() => window.clearInterval(timer))

const progress = computed(() => Math.min(92, 18 + currentStep.value * 23))
</script>

<template>
  <div class="loader-backdrop" role="status" aria-live="polite">
    <div class="loader-card">
      <div class="loader-orbit" aria-hidden="true">
        <span class="orbit-ring"></span>
        <span class="orbit-dot"></span>
        <EnvironmentOutlined class="orbit-pin" />
      </div>
      <p class="eyebrow">AI TRIP DESIGNER</p>
      <h2>正在为你编织一段<br /><em>{{ city }}</em>之旅</h2>
      <div class="loader-step">
        <component :is="steps[currentStep].icon" />
        <div>
          <strong>{{ steps[currentStep].title }}</strong>
          <span>{{ steps[currentStep].detail }}</span>
        </div>
      </div>
      <a-progress :percent="progress" :show-info="false" stroke-color="#d96845" trail-color="#e7e1d5" />
      <p class="wait-note">一次完整规划通常需要几十秒，请不要关闭页面</p>
      <button class="cancel-button" type="button" @click="emit('cancel')">取消本次规划</button>
    </div>
  </div>
</template>

<style scoped>
.loader-backdrop {
  position: fixed;
  inset: 0;
  z-index: 1000;
  display: grid;
  place-items: center;
  padding: 24px;
  background: rgba(18, 47, 42, 0.62);
  backdrop-filter: blur(12px);
}
.loader-card {
  width: min(460px, 100%);
  padding: 42px 40px 34px;
  border-radius: 30px;
  background: #fbfaf6;
  text-align: center;
  box-shadow: 0 28px 80px rgba(12, 38, 33, 0.28);
}
.loader-orbit { width: 92px; height: 92px; position: relative; margin: 0 auto 24px; display: grid; place-items: center; }
.orbit-ring { position: absolute; inset: 6px; border: 1px dashed #d9ab91; border-radius: 50%; animation: spin 7s linear infinite; }
.orbit-dot { position: absolute; width: 12px; height: 12px; border-radius: 50%; background: #f0b44d; top: 2px; left: 40px; box-shadow: 0 0 0 6px rgba(240, 180, 77, 0.15); }
.orbit-pin { font-size: 34px; color: #d96845; }
.eyebrow { margin: 0 0 8px; font-size: 10px; font-weight: 700; letter-spacing: .2em; color: #82908d; }
h2 { margin: 0; font-family: 'Noto Serif SC', 'Songti SC', serif; font-size: 29px; line-height: 1.45; color: #1a3b35; }
h2 em { color: #d96845; font-style: normal; }
.loader-step { margin: 28px 0 18px; padding: 14px 16px; display: flex; align-items: center; gap: 12px; text-align: left; background: #f1eee6; border-radius: 14px; color: #d96845; }
.loader-step > span { font-size: 20px; }
.loader-step div { display: flex; flex-direction: column; gap: 2px; }
.loader-step strong { color: #263f3a; font-size: 14px; }
.loader-step span { color: #71807c; font-size: 12px; }
.wait-note { margin: 14px 0 0; color: #89938f; font-size: 12px; }
.cancel-button { margin-top: 14px; padding: 6px 10px; border: 0; background: transparent; color: #8b9592; font: inherit; font-size: 11px; cursor: pointer; }
.cancel-button:hover { color: #d96845; }
@keyframes spin { to { transform: rotate(360deg); } }
</style>
