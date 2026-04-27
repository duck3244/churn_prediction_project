import { NavLink, Routes, Route, Navigate } from 'react-router-dom'
import { cn } from '@/lib/utils'
import Predict from '@/pages/Predict'
import Models from '@/pages/Models'
import Eda from '@/pages/Eda'

const NAV = [
  { to: '/predict', label: 'Predict' },
  { to: '/models', label: 'Models' },
  { to: '/eda', label: 'EDA' },
] as const

export default function App() {
  return (
    <div className="min-h-full">
      <header className="border-b border-border bg-background">
        <div className="mx-auto max-w-6xl px-6 py-4 flex items-center justify-between">
          <div>
            <h1 className="text-lg font-semibold">Churn Prediction</h1>
            <p className="text-xs text-muted-foreground">Telco Customer Churn — MVP</p>
          </div>
          <nav className="flex gap-2">
            {NAV.map(({ to, label }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  cn(
                    'px-3 py-1.5 rounded-md text-sm font-medium transition-colors',
                    isActive
                      ? 'bg-primary text-primary-foreground'
                      : 'text-muted-foreground hover:bg-muted hover:text-foreground',
                  )
                }
              >
                {label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-6 py-8">
        <Routes>
          <Route path="/" element={<Navigate to="/predict" replace />} />
          <Route path="/predict" element={<Predict />} />
          <Route path="/models" element={<Models />} />
          <Route path="/eda" element={<Eda />} />
        </Routes>
      </main>
    </div>
  )
}
