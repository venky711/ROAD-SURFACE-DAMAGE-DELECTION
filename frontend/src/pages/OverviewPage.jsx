import { useEffect, useState } from "react";
import { Link, useOutletContext } from "react-router-dom";
import {
  AlertOctagon,
  ArrowRight,
  Cpu,
  Eye,
  FileText,
  Gauge,
  Image as ImageIcon,
  Layers,
  ScanLine,
  Video,
} from "lucide-react";
import { api, resolveMediaUrl } from "../services/api";
import ModelStatusBanner from "../components/ModelStatusBanner";
import SeverityBadge from "../components/SeverityBadge";
import AnalysisDetailModal from "../components/AnalysisDetailModal";
import {
  CategoryDistributionChart,
  DailyActivityChart,
  MediaTypeComparisonChart,
  SeverityDistributionChart,
} from "../components/ChartsPanel";

export default function OverviewPage() {
  const { isDark, health } = useOutletContext();
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [selectedRecord, setSelectedRecord] = useState(null);

  useEffect(() => {
    let active = true;
    api
      .getDashboardStats()
      .then((data) => {
        if (active) setStats(data);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const kpis = [
    {
      label: "Total Images Analysed",
      value: stats?.total_images_analysed ?? 0,
      sub: `${stats?.total_videos_analysed ?? 0} videos analysed`,
      icon: ImageIcon,
      accent: "from-sky-500 to-blue-600",
    },
    {
      label: "Total Damage Detected",
      value: stats?.total_damage_detected ?? 0,
      sub: `${stats?.total_analyses ?? 0} total inspections`,
      icon: Layers,
      accent: "from-cyan-500 to-teal-500",
    },
    {
      label: "High / Critical Cases",
      value: stats?.high_critical_cases ?? 0,
      sub: "Flagged for priority review",
      icon: AlertOctagon,
      accent: "from-orange-500 to-rose-600",
    },
    {
      label: "Avg Detection Confidence",
      value: `${((stats?.average_detection_confidence ?? 0) * 100).toFixed(1)}%`,
      sub: "Across detected instances",
      icon: Gauge,
      accent: "from-indigo-500 to-sky-500",
    },
  ];

  return (
    <div className="space-y-6">
      <ModelStatusBanner health={health} compact />

      {/* Hero Section */}
      <section className="relative overflow-hidden rounded-3xl border border-slate-200 dark:border-sky-500/20 bg-gradient-to-br from-slate-900 via-navy-900 to-navy-950 p-6 sm:p-8 text-white shadow-xl">
        <div className="absolute -right-24 -top-24 h-72 w-72 rounded-full bg-sky-500/15 blur-3xl pointer-events-none" />
        <div className="absolute -left-16 -bottom-24 h-64 w-64 rounded-full bg-cyan-500/10 blur-3xl pointer-events-none" />

        <div className="relative grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-7 space-y-4">
            <div className="inline-flex items-center gap-2 rounded-full border border-sky-400/30 bg-sky-500/10 px-3 py-1 text-xs font-medium text-sky-300">
              <Cpu className="h-3.5 w-3.5" />
              OpenCV + YOLOv8 Deep Learning Pavement Intelligence
            </div>
            <h2 className="text-2xl sm:text-4xl font-extrabold tracking-tight leading-tight">
              Automated Road Surface Damage Analysis &amp; Monitoring
            </h2>
            <p className="text-sm sm:text-base text-slate-300 max-w-2xl leading-relaxed">
              Detect potholes, longitudinal cracks, transverse cracks, and alligator fatigue
              cracking across road imagery and dashcam video with CLAHE enhancement,
              preliminary severity estimation, and automated ReportLab PDF reports.
            </p>
            <div className="flex flex-wrap gap-3 pt-1">
              <Link to="/image-analysis" className="btn-primary">
                <ImageIcon className="h-4 w-4" />
                Analyse Road Image
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                to="/video-analysis"
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-navy-800/80 hover:bg-navy-700 px-4 py-2.5 text-sm font-semibold text-slate-100 transition"
              >
                <Video className="h-4 w-4 text-cyan-400" />
                Analyse Road Video
              </Link>
            </div>
          </div>

          {/* Interactive Computer Vision Pipeline Schematic */}
          <div className="lg:col-span-5">
            <div className="relative rounded-2xl border border-slate-700/70 bg-navy-950/80 p-4 backdrop-blur-md">
              <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 mb-3">
                <span className="flex items-center gap-1.5 text-sky-400">
                  <ScanLine className="h-3.5 w-3.5" />
                  DETECTION PIPELINE SCHEMATIC
                </span>
                <span>NMS + CLAHE</span>
              </div>
              <svg
                viewBox="0 0 380 200"
                className="w-full h-auto rounded-xl bg-gradient-to-b from-slate-800 to-slate-900 border border-slate-700/60"
                role="img"
                aria-label="Road surface damage detection schematic"
              >
                {/* Perspective road surface */}
                <polygon points="90,20 290,20 370,195 10,195" fill="#1e293b" />
                <line x1="190" y1="25" x2="190" y2="195" stroke="#eab308" strokeWidth="3" strokeDasharray="12 10" />
                {/* Simulated detection overlay boxes (schematic illustration) */}
                <rect x="65" y="110" width="90" height="52" rx="4" fill="rgba(239,68,68,0.18)" stroke="#ef4444" strokeWidth="2" />
                <rect x="65" y="93" width="84" height="17" rx="3" fill="#ef4444" />
                <text x="70" y="105" fill="#ffffff" fontSize="9" fontFamily="monospace" fontWeight="bold">
                  Pothole • HIGH
                </text>

                <rect x="215" y="55" width="76" height="44" rx="4" fill="rgba(56,189,248,0.16)" stroke="#38bdf8" strokeWidth="2" />
                <rect x="215" y="38" width="96" height="17" rx="3" fill="#0284c7" />
                <text x="220" y="50" fill="#ffffff" fontSize="9" fontFamily="monospace" fontWeight="bold">
                  Long. Crack • LOW
                </text>

                <rect x="210" y="122" width="110" height="56" rx="4" fill="rgba(249,115,22,0.18)" stroke="#f97316" strokeWidth="2" />
                <rect x="210" y="105" width="118" height="17" rx="3" fill="#ea580c" />
                <text x="215" y="117" fill="#ffffff" fontSize="9" fontFamily="monospace" fontWeight="bold">
                  Alligator • CRITICAL
                </text>
              </svg>
              <div className="mt-3 grid grid-cols-3 gap-2 text-center text-[11px]">
                <div className="rounded-lg bg-navy-900 border border-slate-800 py-1.5 px-2">
                  <span className="block font-semibold text-sky-400">OpenCV</span>
                  <span className="text-slate-400">Denoise &amp; CLAHE</span>
                </div>
                <div className="rounded-lg bg-navy-900 border border-slate-800 py-1.5 px-2">
                  <span className="block font-semibold text-cyan-400">YOLOv8</span>
                  <span className="text-slate-400">Multi-Class Box</span>
                </div>
                <div className="rounded-lg bg-navy-900 border border-slate-800 py-1.5 px-2">
                  <span className="block font-semibold text-emerald-400">ReportLab</span>
                  <span className="text-slate-400">PDF Inspection</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {kpis.map(({ label, value, sub, icon: Icon, accent }) => (
          <div
            key={label}
            className="card-surface p-5 flex items-start justify-between gap-4 hover:border-sky-500/40 transition"
          >
            <div>
              <p className="text-xs font-medium text-slate-500 dark:text-slate-400">{label}</p>
              <p className="text-2xl sm:text-3xl font-extrabold mt-1.5 tracking-tight">
                {loading ? "—" : value}
              </p>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">{sub}</p>
            </div>
            <div
              className={`h-11 w-11 rounded-xl bg-gradient-to-br ${accent} flex items-center justify-center text-white shadow-md shrink-0`}
            >
              <Icon className="h-5 w-5" />
            </div>
          </div>
        ))}
      </section>

      {/* Charts Grid */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card-surface p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-bold">Damage Category Distribution</h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Cumulative detections by road distress type
              </p>
            </div>
          </div>
          <div className="h-64">
            <CategoryDistributionChart
              distribution={stats?.category_distribution}
              isDark={isDark}
            />
          </div>
        </div>

        <div className="card-surface p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-bold">Preliminary Severity Distribution</h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Image-based severity estimates across detections
              </p>
            </div>
          </div>
          <div className="h-64">
            <SeverityDistributionChart
              distribution={stats?.severity_distribution}
              isDark={isDark}
            />
          </div>
        </div>

        <div className="card-surface p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-bold">Daily Detection Activity (7 Days)</h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Uploaded analyses and detected damage volume
              </p>
            </div>
          </div>
          <div className="h-64">
            <DailyActivityChart activity={stats?.daily_activity} isDark={isDark} />
          </div>
        </div>

        <div className="card-surface p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-bold">Image &amp; Video Analysis Statistics</h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Comparison across media pipelines
              </p>
            </div>
          </div>
          <div className="h-64">
            <MediaTypeComparisonChart stats={stats?.media_type_stats} isDark={isDark} />
          </div>
        </div>
      </section>

      {/* Recent Activity */}
      <section className="card-surface overflow-hidden">
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-200 dark:border-slate-800">
          <div>
            <h3 className="text-sm font-bold">Recent Analysis Activity</h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Latest uploaded road inspections stored in SQLite
            </p>
          </div>
          <Link to="/history" className="text-xs font-semibold text-sky-500 hover:underline">
            View Full History →
          </Link>
        </div>

        {!stats?.recent_activity?.length ? (
          <div className="p-8 text-center text-sm text-slate-500 dark:text-slate-400">
            No road inspections recorded yet. Upload a road image or video to generate real analytics.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 dark:bg-navy-800/60 text-xs uppercase text-slate-500 dark:text-slate-400">
                <tr>
                  <th className="px-5 py-3">Media</th>
                  <th className="px-5 py-3">Analysis ID</th>
                  <th className="px-5 py-3">Primary Category</th>
                  <th className="px-5 py-3">Detections</th>
                  <th className="px-5 py-3">Severity</th>
                  <th className="px-5 py-3">Date</th>
                  <th className="px-5 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {stats.recent_activity.map((item) => (
                  <tr
                    key={item.id}
                    className="hover:bg-slate-50/80 dark:hover:bg-navy-800/40 transition"
                  >
                    <td className="px-5 py-3 font-medium">
                      <div className="flex items-center gap-2.5">
                        <span className="rounded-lg bg-sky-500/10 p-1.5 text-sky-500">
                          {item.media_type === "video" ? (
                            <Video className="h-4 w-4" />
                          ) : (
                            <ImageIcon className="h-4 w-4" />
                          )}
                        </span>
                        <span className="truncate max-w-[180px]">{item.original_filename}</span>
                      </div>
                    </td>
                    <td className="px-5 py-3 font-mono text-xs text-slate-500">
                      {item.analysis_code}
                    </td>
                    <td className="px-5 py-3">{item.primary_category}</td>
                    <td className="px-5 py-3 font-semibold">{item.total_detections}</td>
                    <td className="px-5 py-3">
                      <SeverityBadge severity={item.overall_severity} />
                    </td>
                    <td className="px-5 py-3 text-xs text-slate-500">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="px-5 py-3 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          onClick={() => setSelectedRecord(item)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-700 px-2.5 py-1 text-xs font-medium hover:bg-slate-100 dark:hover:bg-navy-800"
                        >
                          <Eye className="h-3.5 w-3.5" />
                          View
                        </button>
                        {item.report_url && (
                          <a
                            href={resolveMediaUrl(item.report_url)}
                            download
                            className="inline-flex items-center gap-1 rounded-lg bg-sky-500/15 text-sky-600 dark:text-sky-400 px-2.5 py-1 text-xs font-medium hover:bg-sky-500/25"
                          >
                            <FileText className="h-3.5 w-3.5" />
                            PDF
                          </a>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <AnalysisDetailModal record={selectedRecord} onClose={() => setSelectedRecord(null)} />
    </div>
  );
}
