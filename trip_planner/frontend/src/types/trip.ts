export interface Location {
  longitude: number
  latitude: number
}

export interface Attraction {
  name: string
  address: string
  location: Location
  rating?: number | null
  visit_duration: number
  description: string
  category?: string | null
  image_url?: string | null
  ticket_price: number
}

export interface Meal {
  type: 'breakfast' | 'lunch' | 'dinner' | 'snack' | string
  name: string
  address?: string | null
  location?: Location | null
  description?: string | null
  estimated_cost: number
}

export interface Hotel {
  name: string
  address: string
  location?: Location | null
  price_range: string
  rating?: number | null
  distance: string
  type: string
  estimated_cost: number
}

export interface Budget {
  total_attractions: number
  total_hotels: number
  total_meals: number
  total_transportation: number
  total: number
}

export interface DayPlan {
  date: string
  day_index: number
  description: string
  transportation: string
  accommodation: string
  attractions: Attraction[]
  hotel?: Hotel | null
  meals: Meal[]
}

export interface WeatherInfo {
  date: string
  day_weather: string
  night_weather: string
  day_temp: string | number
  night_temp: string | number
  wind_direction: string
  wind_power: string
  temperature: number
}

export interface TripPlan {
  city: string
  start_date: string
  end_date: string
  days: DayPlan[]
  weather_info: WeatherInfo[]
  overall_suggestions: string
  budget?: Budget | null
}

export interface TripPlanRequest {
  city: string
  preferences: string
  accommodation: string
  days: number
  start_date: string
  end_date: string
  budget?: Budget | null
  transportation: string
}
