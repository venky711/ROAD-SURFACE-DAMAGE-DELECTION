import { useEffect, useState } from "react";
import { useOutletContext } from "react-router-dom";
import { BarChart3, ShieldAlert } from "lucide-react";
import { api } from "../services/api";
import {
  CategoryDistributionChart,
  DailyActivityChart,
  MediaTypeComparisonChart,
  SeverityDistributionChart,
} from "../components/ChartsPanel";
import SeverityBadge from "../components/SeverityBadge";

export default function AnalyticsPage() {
  const { isDark } = useOutletContext();
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .getDashboardStats()
      .then(setStats)
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return <div className="p-8 text-sm text-slate-500">Loading damage analytics...</div>;
  }

  const categoryEntries = Object.entries(stats?.category_distribution || {});
  const totalCategoryDetections = categoryEntries.reduce((acc, [, v]) => acc + v, 0);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold tracking-tight">Damage Analytics</h2>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
          Real-time statistical telemetry computed from stored SQLite road damage inspections
        </p>
      </div>

      {/* Category Breakdown Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4">
        {categoryEntries.map(([name, count]) => {
          const share =
            totalCategoryDetections > 0
              ? ((count / totalCategoryDetections) * 100).toFixed(1)
              : "0.0";
          return (
            <div key={name} className="card-surface p-4 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-500 dark:text-slate-400 truncate">
                  {name}
                </span>
                <BarChart3 className="h-3.5 w-3.5 text-sky-500 shrink-0" />
              </div>
              <p className="text-2xl font-extrabold">{count}</p>
              <div className="h-1.5 w-full rounded-full bg-slate-200 dark:bg-navy-800 overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-sky-500 to-cyan-400 rounded-full"
                  style={{ width: `${share}%` }}
                />
              </div>
              <p className="text-[11px] font-mono text-slate-500">{share}% of detections</p>
            </div>
          );
        })}
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card-surface p-5">
          <h3 className="text-sm font-bold mb-3">Damage Category Share</h3>
          <div className="h-72">
            <CategoryDistributionChart
              distribution={stats?.category_distribution}
              isDark={isDark}
            />
          </div>
        </div>

        <div className="card-surface p-5">
          <h3 className="text-sm font-bold mb-3">Severity Distribution</h3>
          <div className="h-72">
            <SeverityDistributionChart
              distribution={stats?.severity_distribution}
              isDark={isDark}
            />
          </div>
        </div>

        <div className="card-surface p-5">
          <h3 className="text-sm font-bold mb-3">Daily Inspection &amp; Damage Trend</h3>
          <div className="h-72">
            <DailyActivityChart activity={stats?.daily_activity} isDark={isDark} />
          </div>
        </div>

        <div className="card-surface p-5">
          <h3 className="text-sm font-bold mb-3">Image vs. Video Throughput</h3>
          <div className="h-72">
            <MediaTypeComparisonChart stats={stats?.media_type_stats} isDark={isDark} />
          </div>
        </div>
      </div>

      {/* Priority Spotlight */}
      <div className="card-surface p-5 space-y-3">
        <div className="flex items-center gap-2 text-sm font-bold">
          <ShieldAlert className="h-4 w-4 text-orange-500" />
          Recent High &amp; Critical Findings
        </div>
        {!stats?.recent_activity?.filter((i) =>
          ["HIGH", "CRITICAL"].includes(i.overall_severity)
        ).length ? (
          <p className="text-xs text-slate-500">
            No High or Critical severity cases recorded in recent inspections.
          </p>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {stats.recent_activity
              .filter((i) => ["HIGH", "CRITICAL"].includes(i.overall_severity))
              .map((item) => (
                <div
                  key={item.id}
                  className="rounded-xl border border-slate-200 dark:border-slate-800 p-3.5 flex items-center justify-between gap-3"
                >
                  <div className="min-w-0">
                    <p className="text-xs font-bold truncate">{item.original_filename}</p>
                    <p className="text-[11px] text-slate-500 mt-0.5">
                      {item.primary_category} • {item.total_detections} detections •{" "}
                      {item.damaged_area_percentage}% est. area
                    </p>
                  </div>
                  <SeverityBadge severity={item.overall_severity} />
                </div>
              ))}
          </div>
        )}
      </div>
    </div>
  );
}
