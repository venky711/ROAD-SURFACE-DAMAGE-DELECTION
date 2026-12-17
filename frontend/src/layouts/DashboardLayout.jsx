import { useEffect, useState } from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Bell,
  FileText,
  History,
  Image as ImageIcon,
  Info,
  LayoutDashboard,
  Menu,
  Moon,
  Search,
  Settings,
  ShieldAlert,
  Sun,
  UserCheck,
  Video,
  X,
} from "lucide-react";
import { api } from "../services/api";
import SeverityBadge from "../components/SeverityBadge";

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/image-analysis", label: "Image Analysis", icon: ImageIcon },
  { to: "/video-analysis", label: "Video Analysis", icon: Video },
  { to: "/history", label: "Detection History", icon: History },
  { to: "/analytics", label: "Damage Analytics", icon: BarChart3 },
  { to: "/reports", label: "Reports", icon: FileText },
  { to: "/settings", label: "Settings", icon: Settings },
  { to: "/about", label: "About Project", icon: Info },
];

export default function DashboardLayout({ isDark, toggleTheme, health, onRefreshHealth }) {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [notifOpen, setNotifOpen] = useState(false);
  const [alerts, setAlerts] = useState([]);
  const navigate = useNavigate();

  useEffect(() => {
    let active = true;
    api
      .getHistory({ limit: 5 })
      .then((res) => {
        if (!active) return;
        const critical = (res.items || []).filter(
          (i) => i.overall_severity === "HIGH" || i.overall_severity === "CRITICAL"
        );
        setAlerts(critical);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    const q = searchQuery.trim();
    navigate(q ? `/history?search=${encodeURIComponent(q)}` : "/history");
  };

  return (
    <div className="min-h-screen flex bg-slate-50 dark:bg-navy-950 text-slate-900 dark:text-slate-100">
      {/* Mobile backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-950/60 backdrop-blur-xs lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed lg:sticky top-0 left-0 z-40 h-screen w-64 shrink-0 flex flex-col border-r border-slate-200 dark:border-slate-800/80 bg-white dark:bg-navy-900 transition-transform duration-200 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0"
        }`}
      >
        <div className="flex items-center justify-between px-5 h-16 border-b border-slate-200 dark:border-slate-800/80">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-sky-500 to-cyan-500 text-white shadow-glow">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <p className="text-sm font-bold tracking-tight leading-none">RoadSight AI</p>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                Surface Intelligence
              </p>
            </div>
          </div>
          <button
            onClick={() => setSidebarOpen(false)}
            className="lg:hidden rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 dark:hover:bg-navy-800"
            aria-label="Close sidebar"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              onClick={() => setSidebarOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition ${
                  isActive
                    ? "bg-sky-500/12 text-sky-600 dark:text-sky-400 border border-sky-500/25 shadow-xs"
                    : "text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-navy-800/70 hover:text-slate-900 dark:hover:text-slate-100"
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="p-4 border-t border-slate-200 dark:border-slate-800/80">
          <div className="rounded-xl bg-slate-100 dark:bg-navy-800/80 p-3 text-xs space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-700 dark:text-slate-200">
                Engine Status
              </span>
              <span
                className={`inline-flex items-center gap-1 font-mono text-[11px] ${
                  health?.model?.model_loaded
                    ? "text-emerald-500"
                    : "text-amber-500"
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    health?.model?.model_loaded ? "bg-emerald-500" : "bg-amber-500"
                  }`}
                />
                {health?.model?.model_loaded ? "READY" : "SETUP"}
              </span>
            </div>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 truncate">
              OpenCV {health?.opencv_version || "..."} • YOLOv8
            </p>
          </div>
        </div>
      </aside>

      {/* Main Column */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Navbar */}
        <header className="sticky top-0 z-20 h-16 border-b border-slate-200 dark:border-slate-800/80 bg-white/85 dark:bg-navy-900/85 backdrop-blur-md px-4 sm:px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setSidebarOpen(true)}
              className="lg:hidden rounded-lg p-2 text-slate-500 hover:bg-slate-100 dark:hover:bg-navy-800"
              aria-label="Open menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="hidden sm:block truncate">
              <h1 className="text-sm font-bold tracking-tight">Road Monitoring System</h1>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                AI-Based Pavement Distress Detection &amp; Inspection
              </p>
            </div>
          </div>

          <form onSubmit={handleSearchSubmit} className="flex-1 max-w-md hidden md:block">
            <div className="relative">
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-slate-400" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search analyses by filename, ID, or damage class..."
                className="w-full rounded-xl border border-slate-200 dark:border-slate-700/80 bg-slate-100/70 dark:bg-navy-800/70 pl-9 pr-3 py-2 text-xs text-slate-800 dark:text-slate-100 placeholder:text-slate-400 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/20"
              />
            </div>
          </form>

          <div className="flex items-center gap-2 sm:gap-3">
            <button
              onClick={toggleTheme}
              className="rounded-xl border border-slate-200 dark:border-slate-700/80 p-2 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-navy-800 transition"
              title={isDark ? "Switch to Light Mode" : "Switch to Dark Mode"}
              aria-label="Toggle dark/light mode"
            >
              {isDark ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4" />}
            </button>

            <div className="relative">
              <button
                onClick={() => setNotifOpen((v) => !v)}
                className="relative rounded-xl border border-slate-200 dark:border-slate-700/80 p-2 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-navy-800 transition"
                aria-label="Notifications"
              >
                <Bell className="h-4 w-4" />
                {(alerts.length > 0 || !health?.model?.model_loaded) && (
                  <span className="absolute top-1.5 right-1.5 h-2 w-2 rounded-full bg-sky-500" />
                )}
              </button>

              {notifOpen && (
                <div className="absolute right-0 mt-2 w-80 rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-navy-900 shadow-xl p-4 z-50 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                      System Alerts
                    </span>
                    <button
                      onClick={() => setNotifOpen(false)}
                      className="text-xs text-sky-500 hover:underline"
                    >
                      Close
                    </button>
                  </div>
                  {!health?.model?.model_loaded && (
                    <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 p-2.5 text-xs text-amber-700 dark:text-amber-300">
                      Model weights are not configured yet. Visit Settings to configure.
                    </div>
                  )}
                  {alerts.length === 0 ? (
                    <p className="text-xs text-slate-500">No recent High/Critical alerts.</p>
                  ) : (
                    <div className="space-y-2 max-h-60 overflow-y-auto">
                      {alerts.map((item) => (
                        <div
                          key={item.id}
                          onClick={() => {
                            setNotifOpen(false);
                            navigate("/history");
                          }}
                          className="cursor-pointer rounded-xl border border-slate-200 dark:border-slate-800 p-2.5 hover:bg-slate-50 dark:hover:bg-navy-800 transition"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold truncate flex items-center gap-1.5">
                              <ShieldAlert className="h-3.5 w-3.5 text-orange-500 shrink-0" />
                              {item.original_filename}
                            </span>
                            <SeverityBadge severity={item.overall_severity} />
                          </div>
                          <p className="text-[11px] text-slate-500 mt-1">
                            {item.total_detections} detections • {item.primary_category}
                          </p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="hidden sm:flex items-center gap-2.5 rounded-xl border border-slate-200 dark:border-slate-700/80 px-3 py-1.5 bg-slate-50 dark:bg-navy-800/60">
              <div className="h-6 w-6 rounded-full bg-gradient-to-tr from-sky-500 to-cyan-400 flex items-center justify-center text-white">
                <UserCheck className="h-3.5 w-3.5" />
              </div>
              <div className="leading-tight">
                <p className="text-xs font-semibold">Road Inspector</p>
                <p className="text-[10px] text-slate-500 dark:text-slate-400">CV Engineering</p>
              </div>
            </div>
          </div>
        </header>

        {/* Page Content */}
        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1600px] w-full mx-auto">
          <Outlet context={{ isDark, health, onRefreshHealth }} />
        </main>
      </div>
    </div>
  );
}
