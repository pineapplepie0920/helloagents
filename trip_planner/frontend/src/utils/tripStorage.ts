import type { TripPlan, TripPlanRequest } from '@/types/trip'

const PLAN_KEY = 'trace-trip-plan'
const REQUEST_KEY = 'trace-trip-request'

export function saveTrip(plan: TripPlan, request: TripPlanRequest): void {
  sessionStorage.setItem(PLAN_KEY, JSON.stringify(plan))
  sessionStorage.setItem(REQUEST_KEY, JSON.stringify(request))
}

export function loadTripPlan(): TripPlan | null {
  try {
    const value = sessionStorage.getItem(PLAN_KEY)
    return value ? (JSON.parse(value) as TripPlan) : null
  } catch {
    return null
  }
}

export function loadTripRequest(): TripPlanRequest | null {
  try {
    const value = sessionStorage.getItem(REQUEST_KEY)
    return value ? (JSON.parse(value) as TripPlanRequest) : null
  } catch {
    return null
  }
}
