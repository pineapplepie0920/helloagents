import axios from 'axios'
import type { TripPlan, TripPlanRequest } from '@/types/trip'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || '',
  timeout: 420_000,
  headers: {
    'Content-Type': 'application/json',
  },
})

export interface SystemHealth {
  status: string
  version: string
  services: {
    amap_configured: boolean
    unsplash_configured: boolean
  }
}

export async function getSystemHealth(): Promise<SystemHealth> {
  const { data } = await api.get<SystemHealth>('/api/health', { timeout: 5_000 })
  return data
}

export async function createTripPlan(
  payload: TripPlanRequest,
  signal?: AbortSignal,
): Promise<TripPlan> {
  const { data } = await api.post<TripPlan>('/api/trip/plan', payload, { signal })
  return data
}

export function isRequestCanceled(error: unknown): boolean {
  return axios.isCancel(error) || (axios.isAxiosError(error) && error.code === 'ERR_CANCELED')
}

export function getApiErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    if (error.code === 'ERR_CANCELED') return '本次规划已取消。'
    if (error.code === 'ECONNABORTED') {
      return '规划耗时较长，请稍后重试，或检查后端模型服务是否可用。'
    }
    if (!error.response) {
      return '暂时无法连接规划服务，请确认后端已经启动。'
    }
    const detail = error.response.data?.detail
    if (typeof detail === 'string') return detail
    return `规划服务返回异常（${error.response.status}），请稍后重试。`
  }
  return error instanceof Error ? error.message : '生成行程时发生未知错误。'
}
