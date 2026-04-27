import { useQuery } from '@tanstack/react-query'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { api } from '@/api/client'
import { formatPercent } from '@/lib/utils'

export default function Eda() {
  const { data, isLoading, error } = useQuery({
    queryKey: ['eda-summary'],
    queryFn: api.edaSummary,
  })

  return (
    <div className="space-y-6">
      <header>
        <h2 className="text-xl font-semibold">Exploratory Data Analysis</h2>
        <p className="text-sm text-muted-foreground">데이터셋 요약 + 학습 시 생성된 시각화</p>
      </header>

      {isLoading && <p className="text-sm text-muted-foreground">Loading…</p>}
      {error && <p className="text-sm text-destructive">{error.message}</p>}
      {data && (
        <div className="grid gap-4 sm:grid-cols-3">
          <SummaryCard label="Rows" value={data.n_rows.toLocaleString()} />
          <SummaryCard label="Columns" value={String(data.n_cols)} />
          <SummaryCard label="Churn rate" value={formatPercent(data.churn_rate, 2)} />
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        <ImageCard title="Distribution overview" name="eda_plot" />
        <ImageCard title="Model comparison" name="model_comparison" />
        <ImageCard title="DL training history" name="training_history" />
        <ImageCard title="ROC curves" name="roc_curves" />
      </div>

      {data && (
        <Card>
          <CardHeader>
            <CardTitle>Columns</CardTitle>
            <CardDescription>{data.columns.length}개 컬럼</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="flex flex-wrap gap-1.5">
              {data.columns.map((c) => (
                <span
                  key={c}
                  className="px-2 py-0.5 rounded-md bg-muted text-xs font-medium border border-border"
                >
                  {c}
                </span>
              ))}
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}

function SummaryCard({ label, value }: { label: string; value: string }) {
  return (
    <Card>
      <CardContent className="py-5">
        <div className="text-xs uppercase text-muted-foreground">{label}</div>
        <div className="text-2xl font-semibold mt-1">{value}</div>
      </CardContent>
    </Card>
  )
}

function ImageCard({ title, name }: { title: string; name: string }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
      </CardHeader>
      <CardContent>
        <img
          src={api.edaImageUrl(name)}
          alt={title}
          className="w-full rounded-md border border-border"
        />
      </CardContent>
    </Card>
  )
}
