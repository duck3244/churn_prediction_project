// API 클라이언트 — vite proxy 가 /api → :8000 으로 우회

export type CustomerInput = {
  gender: 'Male' | 'Female'
  SeniorCitizen: 0 | 1
  Partner: 'Yes' | 'No'
  Dependents: 'Yes' | 'No'
  tenure: number
  PhoneService: 'Yes' | 'No'
  MultipleLines: 'Yes' | 'No' | 'No phone service'
  InternetService: 'DSL' | 'Fiber optic' | 'No'
  OnlineSecurity: 'Yes' | 'No' | 'No internet service'
  OnlineBackup: 'Yes' | 'No' | 'No internet service'
  DeviceProtection: 'Yes' | 'No' | 'No internet service'
  TechSupport: 'Yes' | 'No' | 'No internet service'
  StreamingTV: 'Yes' | 'No' | 'No internet service'
  StreamingMovies: 'Yes' | 'No' | 'No internet service'
  Contract: 'Month-to-month' | 'One year' | 'Two year'
  PaperlessBilling: 'Yes' | 'No'
  PaymentMethod:
    | 'Bank transfer (automatic)'
    | 'Credit card (automatic)'
    | 'Electronic check'
    | 'Mailed check'
  MonthlyCharges: number
  TotalCharges: number
}

export type PredictResponse = {
  probability: number
  label: number
  threshold: number
  model: string
}

export type ModelMetric = {
  Model: string
  Accuracy: number
  Precision: number
  Recall: number
  'F1-Score': number
  'CV F1 (mean)': number | null
  'CV F1 (std)': number | null
  AUC: number
  'PR-AUC': number
  Threshold: number | null
}

export type EdaSummary = {
  n_rows: number
  n_cols: number
  churn_rate: number
  columns: string[]
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
  if (!res.ok) {
    const text = await res.text().catch(() => '')
    throw new Error(`${res.status} ${res.statusText}: ${text}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => request<{ status: string }>('/api/health'),
  predict: (input: CustomerInput) =>
    request<PredictResponse>('/api/predict', { method: 'POST', body: JSON.stringify(input) }),
  models: () => request<ModelMetric[]>('/api/models'),
  bestModel: () =>
    request<{ name: string; threshold: number; metrics: Record<string, number> }>('/api/models/best'),
  edaSummary: () => request<EdaSummary>('/api/eda/summary'),
  edaImageUrl: (name: string) => `/api/eda/image/${name}`,
}
