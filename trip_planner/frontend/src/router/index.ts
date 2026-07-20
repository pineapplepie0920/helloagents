import { createRouter, createWebHistory } from 'vue-router'

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  scrollBehavior: () => ({ top: 0 }),
  routes: [
    {
      path: '/',
      name: 'planner',
      component: () => import('@/views/PlannerView.vue'),
      meta: { title: '寻迹 · 智能旅行规划' },
    },
    {
      path: '/result',
      name: 'result',
      component: () => import('@/views/TripResultView.vue'),
      meta: { title: '我的旅行计划 · 寻迹' },
    },
    { path: '/:pathMatch(.*)*', redirect: '/' },
  ],
})

router.afterEach((to) => {
  document.title = String(to.meta.title || '寻迹 · 智能旅行规划')
})

export default router
