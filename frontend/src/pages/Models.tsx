import { useQuery } from '@tanstack/react-query'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { api, type ModelMetric } from '@/api/client'
import { cn, formatNumber } from '@/lib/utils'

export default function Models() {
  const { data, isLoading, error } = useQuery({
    queryKey: ['models'],
    queryFn: api.models,
  })

  const { data: best } = useQuery({
    queryKey: ['best-model'],
    queryFn: api.bestModel,
  })

  return (
    <div className="space-y-6">
      <header>
        <h2 className="text-xl font-semibold">Model comparison</h2>
        <p className="text-sm text-muted-foreground">
          학습된 모델들의 메트릭과 임계값. 베스트는 F1 기준으로 선정.
        </p>
      </header>

      {best && (
        <Card>
          <CardHeader>
            <CardTitle>Currently serving: {best.name}</CardTitle>
            <CardDescription>
              임계값 {formatNumber(best.threshold, 3)} 적용 — F1{' '}
              {formatNumber(best.metrics.f1)}, AUC {formatNumber(best.metrics.auc)}, PR-AUC{' '}
              {formatNumber(best.metrics.pr_auc)}
            </CardDescription>
          </CardHeader>
        </Card>
      )}

      <Card>
        <CardHeader>
          <CardTitle>F1-Score (test set)</CardTitle>
          <CardDescription>임계값 튜닝 적용 후 test 평가</CardDescription>
        </CardHeader>
        <CardContent>
          {isLoading && <p className="text-sm text-muted-foreground">Loading…</p>}
          {error && <p className="text-sm text-destructive">{error.message}</p>}
          {data && <F1Chart rows={data} />}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Metrics table</CardTitle>
          <CardDescription>F1 / Precision / Recall / AUC / PR-AUC / 임계값</CardDescription>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          {data && <MetricsTable rows={data} />}
        </CardContent>
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <ImageCard title="ROC curves" name="roc_curves" />
        <ImageCard title="Confusion matrices" name="confusion_matrices" />
      </div>
    </div>
  )
}

function F1Chart({ rows }: { rows: ModelMetric[] }) {
  const chart = [...rows]
    .sort((a, b) => b['F1-Score'] - a['F1-Score'])
    .map((r) => ({ name: r.Model, F1: r['F1-Score'], 'PR-AUC': r['PR-AUC'] }))
  return (
    <div className="h-72">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={chart} margin={{ top: 10, right: 20, bottom: 50, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="name" angle={-25} textAnchor="end" height={70} interval={0} fontSize={12} />
          <YAxis domain={[0, 1]} />
          <Tooltip />
          <Bar dataKey="F1" fill="hsl(221 83% 53%)" radius={[4, 4, 0, 0]} />
          <Bar dataKey="PR-AUC" fill="hsl(142 71% 45%)" radius={[4, 4, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

const COLS: { key: keyof ModelMetric; label: string; format?: 'pct' | 'num' }[] = [
  { key: 'Model', label: 'Model' },
  { key: 'F1-Score', label: 'F1', format: 'num' },
  { key: 'CV F1 (mean)', label: 'CV F1', format: 'num' },
  { key: 'Precision', label: 'Precision', format: 'num' },
  { key: 'Recall', label: 'Recall', format: 'num' },
  { key: 'AUC', label: 'AUC', format: 'num' },
  { key: 'PR-AUC', label: 'PR-AUC', format: 'num' },
  { key: 'Threshold', label: 'Threshold', format: 'num' },
]

function MetricsTable({ rows }: { rows: ModelMetric[] }) {
  const sorted = [...rows].sort((a, b) => b['F1-Score'] - a['F1-Score'])
  return (
    <table className="min-w-full text-sm">
      <thead className="text-left text-xs uppercase text-muted-foreground border-b border-border">
        <tr>
          {COLS.map((c) => (
            <th key={c.key as string} className="py-2 pr-4 font-medium">
              {c.label}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {sorted.map((r, i) => (
          <tr key={r.Model} className={cn('border-b border-border last:border-0', i === 0 && 'font-semibold')}>
            {COLS.map((c) => {
              const v = r[c.key]
              return (
                <td key={c.key as string} className="py-2 pr-4">
                  {v == null ? '—' : typeof v === 'number' ? formatNumber(v) : v}
                </td>
              )
            })}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function ImageCard({ title, name }: { title: string; name: string }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
      </CardHeader>
      <CardContent>
        <img src={api.edaImageUrl(name)} alt={title} className="w-full rounded-md border border-border" />
      </CardContent>
    </Card>
  )
}
