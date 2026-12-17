import { useCallback, useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Eye, FileText, Image as ImageIcon, Search, Trash2, Video } from "lucide-react";
import { api, resolveMediaUrl } from "../services/api";
import SeverityBadge from "../components/SeverityBadge";
import AnalysisDetailModal from "../components/AnalysisDetailModal";

const CATEGORIES = [
  "all",
  "Pothole",
  "Longitudinal crack",
  "Transverse crack",
  "Alligator crack",
  "Surface deterioration",
];

const SEVERITIES = ["ALL", "NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"];

export default function DetectionHistoryPage() {
  const [searchParams] = useSearchParams();
  const [search, setSearch] = useState(searchParams.get("search") || "");
  const [category, setCategory] = useState("all");
  const [severity, setSeverity] = useState("ALL");
  const [mediaType, setMediaType] = useState("all");
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState(null);

  useEffect(() => {
    const q = searchParams.get("search");
    if (q !== null) setSearch(q);
  }, [searchParams]);

  const fetchHistory = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.getHistory({
        search,
        category,
        severity,
        media_type: mediaType,
        limit: 100,
      });
      setItems(res.items || []);
      setTotal(res.total || 0);
    } catch {
      setItems([]);
    } finally {
      setLoading(false);
    }
  }, [search, category, severity, mediaType]);

  useEffect(() => {
    const t = setTimeout(fetchHistory, 180);
    return () => clearTimeout(t);
  }, [fetchHistory]);

  const handleDelete = async (id) => {
    try {
      await api.deleteHistoryItem(id);
      setItems((prev) => prev.filter((item) => item.id !== id));
      setTotal((prev) => Math.max(0, prev - 1));
    } catch {
      // keep UI safe
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold tracking-tight">Detection History</h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            SQLite-persisted road surface inspection logs ({total} records matching filters)
          </p>
        </div>
      </div>

      {/* Filter Bar */}
      <div className="card-surface p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="relative">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search filename or ID..."
            className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-800 pl-9 pr-3 py-2 text-xs focus:border-sky-500 focus:outline-none"
          />
        </div>

        <select
          value={category}
          onChange={(e) => setCategory(e.target.value)}
          className="rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-800 px-3 py-2 text-xs focus:border-sky-500 focus:outline-none"
        >
          {CATEGORIES.map((c) => (
            <option key={c} value={c}>
              {c === "all" ? "All Damage Categories" : c}
            </option>
          ))}
        </select>

        <select
          value={severity}
          onChange={(e) => setSeverity(e.target.value)}
          className="rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-800 px-3 py-2 text-xs focus:border-sky-500 focus:outline-none"
        >
          {SEVERITIES.map((s) => (
            <option key={s} value={s}>
              {s === "ALL" ? "All Severity Levels" : s}
            </option>
          ))}
        </select>

        <select
          value={mediaType}
          onChange={(e) => setMediaType(e.target.value)}
          className="rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-800 px-3 py-2 text-xs focus:border-sky-500 focus:outline-none"
        >
          <option value="all">All Media Types</option>
          <option value="image">Images Only</option>
          <option value="video">Videos Only</option>
        </select>
      </div>

      {/* Records Table */}
      <div className="card-surface overflow-hidden">
        {loading ? (
          <div className="p-8 text-center text-sm text-slate-500">Loading analysis records...</div>
        ) : items.length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-500">
            No matching detection records found.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 dark:bg-navy-800/60 text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-3">Preview</th>
                  <th className="px-4 py-3">File / ID</th>
                  <th className="px-4 py-3">Primary Category</th>
                  <th className="px-4 py-3">Count</th>
                  <th className="px-4 py-3">Confidence</th>
                  <th className="px-4 py-3">Severity</th>
                  <th className="px-4 py-3">Timestamp</th>
                  <th className="px-4 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {items.map((item) => (
                  <tr
                    key={item.id}
                    className="hover:bg-slate-50/70 dark:hover:bg-navy-800/40 transition"
                  >
                    <td className="px-4 py-3">
                      {item.media_type === "image" ? (
                        <img
                          src={resolveMediaUrl(item.processed_url)}
                          alt={item.original_filename}
                          className="h-11 w-16 rounded-lg object-cover border border-slate-200 dark:border-slate-700"
                        />
                      ) : (
                        <div className="h-11 w-16 rounded-lg bg-navy-800 border border-slate-700 flex items-center justify-center text-cyan-400">
                          <Video className="h-5 w-5" />
                        </div>
                      )}
                    </td>
                    <td className="px-4 py-3">
                      <p className="font-semibold text-xs truncate max-w-[200px]">
                        {item.original_filename}
                      </p>
                      <p className="font-mono text-[11px] text-slate-500 flex items-center gap-1 mt-0.5">
                        {item.media_type === "image" ? (
                          <ImageIcon className="h-3 w-3" />
                        ) : (
                          <Video className="h-3 w-3" />
                        )}
                        {item.analysis_code}
                      </p>
                    </td>
                    <td className="px-4 py-3 text-xs">{item.primary_category}</td>
                    <td className="px-4 py-3 font-bold text-xs">{item.total_detections}</td>
                    <td className="px-4 py-3 text-xs">
                      {(item.average_confidence * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-3">
                      <SeverityBadge severity={item.overall_severity} />
                    </td>
                    <td className="px-4 py-3 text-xs text-slate-500">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          onClick={() => setSelected(item)}
                          className="rounded-lg border border-slate-200 dark:border-slate-700 p-1.5 hover:bg-slate-100 dark:hover:bg-navy-800"
                          title="Inspect Details"
                        >
                          <Eye className="h-4 w-4" />
                        </button>
                        {item.report_url && (
                          <a
                            href={resolveMediaUrl(item.report_url)}
                            download
                            className="rounded-lg bg-sky-500/15 text-sky-500 p-1.5 hover:bg-sky-500/25"
                            title="Download PDF Report"
                          >
                            <FileText className="h-4 w-4" />
                          </a>
                        )}
                        <button
                          onClick={() => handleDelete(item.id)}
                          className="rounded-lg text-rose-500 hover:bg-rose-500/15 p-1.5"
                          title="Delete Record"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <AnalysisDetailModal record={selected} onClose={() => setSelected(null)} />
    </div>
  );
}
