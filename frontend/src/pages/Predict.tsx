import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { z } from 'zod'
import { useMutation } from '@tanstack/react-query'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Label } from '@/components/ui/Label'
import { Select } from '@/components/ui/Select'
import { api, type CustomerInput, type PredictResponse } from '@/api/client'
import { cn, formatPercent, formatNumber } from '@/lib/utils'

const YESNO = ['Yes', 'No'] as const
const YESNO_INTERNET = ['Yes', 'No', 'No internet service'] as const

const schema = z.object({
  gender: z.enum(['Male', 'Female']),
  SeniorCitizen: z.number().int().min(0).max(1),
  Partner: z.enum(YESNO),
  Dependents: z.enum(YESNO),
  tenure: z.number().int().min(0).max(120),
  PhoneService: z.enum(YESNO),
  MultipleLines: z.enum(['Yes', 'No', 'No phone service']),
  InternetService: z.enum(['DSL', 'Fiber optic', 'No']),
  OnlineSecurity: z.enum(YESNO_INTERNET),
  OnlineBackup: z.enum(YESNO_INTERNET),
  DeviceProtection: z.enum(YESNO_INTERNET),
  TechSupport: z.enum(YESNO_INTERNET),
  StreamingTV: z.enum(YESNO_INTERNET),
  StreamingMovies: z.enum(YESNO_INTERNET),
  Contract: z.enum(['Month-to-month', 'One year', 'Two year']),
  PaperlessBilling: z.enum(YESNO),
  PaymentMethod: z.enum([
    'Bank transfer (automatic)',
    'Credit card (automatic)',
    'Electronic check',
    'Mailed check',
  ]),
  MonthlyCharges: z.number().min(0),
  TotalCharges: z.number().min(0),
})

type FormValues = z.infer<typeof schema>

const DEFAULT_VALUES: FormValues = {
  gender: 'Female',
  SeniorCitizen: 0,
  Partner: 'Yes',
  Dependents: 'No',
  tenure: 12,
  PhoneService: 'Yes',
  MultipleLines: 'No',
  InternetService: 'Fiber optic',
  OnlineSecurity: 'No',
  OnlineBackup: 'No',
  DeviceProtection: 'No',
  TechSupport: 'No',
  StreamingTV: 'Yes',
  StreamingMovies: 'Yes',
  Contract: 'Month-to-month',
  PaperlessBilling: 'Yes',
  PaymentMethod: 'Electronic check',
  MonthlyCharges: 89.5,
  TotalCharges: 1074,
}

export default function Predict() {
  const { register, handleSubmit, formState } = useForm<FormValues>({
    resolver: zodResolver(schema),
    defaultValues: DEFAULT_VALUES,
  })

  const mutation = useMutation<PredictResponse, Error, FormValues>({
    mutationFn: (values) => api.predict(values as CustomerInput),
  })

  return (
    <div className="grid gap-6 lg:grid-cols-[2fr_1fr]">
      <Card>
        <CardHeader>
          <CardTitle>Customer features</CardTitle>
          <CardDescription>Telco 컬럼 기반 — 19개 특성 입력 후 예측</CardDescription>
        </CardHeader>
        <CardContent>
          <form
            onSubmit={handleSubmit((v) => mutation.mutate(v))}
            className="grid gap-4 sm:grid-cols-2"
          >
            <Field label="Gender">
              <Select options={['Female', 'Male']} {...register('gender')} />
            </Field>
            <Field label="Senior citizen (0/1)">
              <Input type="number" min={0} max={1} {...register('SeniorCitizen', { valueAsNumber: true })} />
            </Field>
            <Field label="Partner">
              <Select options={YESNO} {...register('Partner')} />
            </Field>
            <Field label="Dependents">
              <Select options={YESNO} {...register('Dependents')} />
            </Field>
            <Field label="Tenure (months)">
              <Input type="number" min={0} {...register('tenure', { valueAsNumber: true })} />
            </Field>
            <Field label="Phone service">
              <Select options={YESNO} {...register('PhoneService')} />
            </Field>
            <Field label="Multiple lines">
              <Select
                options={['Yes', 'No', 'No phone service']}
                {...register('MultipleLines')}
              />
            </Field>
            <Field label="Internet service">
              <Select options={['DSL', 'Fiber optic', 'No']} {...register('InternetService')} />
            </Field>
            <Field label="Online security">
              <Select options={YESNO_INTERNET} {...register('OnlineSecurity')} />
            </Field>
            <Field label="Online backup">
              <Select options={YESNO_INTERNET} {...register('OnlineBackup')} />
            </Field>
            <Field label="Device protection">
              <Select options={YESNO_INTERNET} {...register('DeviceProtection')} />
            </Field>
            <Field label="Tech support">
              <Select options={YESNO_INTERNET} {...register('TechSupport')} />
            </Field>
            <Field label="Streaming TV">
              <Select options={YESNO_INTERNET} {...register('StreamingTV')} />
            </Field>
            <Field label="Streaming movies">
              <Select options={YESNO_INTERNET} {...register('StreamingMovies')} />
            </Field>
            <Field label="Contract">
              <Select
                options={['Month-to-month', 'One year', 'Two year']}
                {...register('Contract')}
              />
            </Field>
            <Field label="Paperless billing">
              <Select options={YESNO} {...register('PaperlessBilling')} />
            </Field>
            <Field label="Payment method">
              <Select
                options={[
                  'Bank transfer (automatic)',
                  'Credit card (automatic)',
                  'Electronic check',
                  'Mailed check',
                ]}
                {...register('PaymentMethod')}
              />
            </Field>
            <Field label="Monthly charges">
              <Input type="number" step="0.1" min={0} {...register('MonthlyCharges', { valueAsNumber: true })} />
            </Field>
            <Field label="Total charges" className="sm:col-span-2">
              <Input type="number" step="0.1" min={0} {...register('TotalCharges', { valueAsNumber: true })} />
            </Field>

            <div className="sm:col-span-2 flex justify-end">
              <Button type="submit" disabled={formState.isSubmitting || mutation.isPending}>
                {mutation.isPending ? 'Predicting…' : 'Predict'}
              </Button>
            </div>
          </form>
        </CardContent>
      </Card>

      <ResultCard result={mutation.data} error={mutation.error} pending={mutation.isPending} />
    </div>
  )
}

function Field({
  label,
  className,
  children,
}: {
  label: string
  className?: string
  children: React.ReactNode
}) {
  return (
    <div className={cn('grid gap-1.5', className)}>
      <Label>{label}</Label>
      {children}
    </div>
  )
}

function ResultCard({
  result,
  error,
  pending,
}: {
  result?: PredictResponse
  error: Error | null
  pending: boolean
}) {
  return (
    <Card className="h-fit sticky top-6">
      <CardHeader>
        <CardTitle>Prediction</CardTitle>
        <CardDescription>모델 예측 결과</CardDescription>
      </CardHeader>
      <CardContent>
        {pending && <p className="text-sm text-muted-foreground">Predicting…</p>}
        {error && (
          <p className="text-sm text-destructive whitespace-pre-wrap">{error.message}</p>
        )}
        {!result && !pending && !error && (
          <p className="text-sm text-muted-foreground">
            왼쪽 폼을 채우고 Predict 버튼을 눌러주세요.
          </p>
        )}
        {result && (
          <div className="space-y-4">
            <div>
              <div className="text-xs uppercase text-muted-foreground">Probability</div>
              <div className="text-3xl font-semibold">
                {formatPercent(result.probability, 2)}
              </div>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <Stat label="Decision" value={result.label === 1 ? 'Churn' : 'Stay'} accent={result.label === 1 ? 'bad' : 'good'} />
              <Stat label="Threshold" value={formatNumber(result.threshold, 3)} />
              <Stat label="Model" value={result.model} className="col-span-2" />
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  )
}

function Stat({
  label,
  value,
  accent,
  className,
}: {
  label: string
  value: string
  accent?: 'good' | 'bad'
  className?: string
}) {
  const accentClass =
    accent === 'good'
      ? 'text-success'
      : accent === 'bad'
      ? 'text-destructive'
      : 'text-foreground'
  return (
    <div className={cn('rounded-md border border-border p-3', className)}>
      <div className="text-xs uppercase text-muted-foreground">{label}</div>
      <div className={cn('text-base font-semibold mt-0.5', accentClass)}>{value}</div>
    </div>
  )
}
