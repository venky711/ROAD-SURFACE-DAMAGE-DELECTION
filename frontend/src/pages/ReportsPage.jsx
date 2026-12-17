import { useEffect, useState } from "react";
import { Download, Eye, FileText, Search } from "lucide-react";
import { api, resolveMediaUrl } from "../services/api";
import SeverityBadge from "../components/SeverityBadge";

export default function ReportsPage() {
  const [items, setItems] = useState([]);
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [previewUrl, setPreviewUrl] = useState(null);

  useEffect(() => {
    setLoading(true);
    api
      .getHistory({ media_type: "image", search, limit: 100 })
      .then((res) => setItems(res.items || []))
      .catch(() => setItems([]))
      .finally(() => setLoading(false));
  }, [search]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold tracking-tight">Inspection PDF Reports</h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Download or preview ReportLab-generated road damage inspection reports
          </p>
        </div>

        <div className="relative w-full sm:w-72">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter reports by filename or ID..."
            className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-navy-900 pl-9 pr-3 py-2 text-xs focus:border-sky-500 focus:outline-none"
          />
        </div>
      </div>

      {loading ? (
        <div className="card-surface p-8 text-center text-sm text-slate-500">
          Loading inspection reports...
        </div>
      ) : items.length === 0 ? (
        <div className="card-surface p-8 text-center text-sm text-slate-500">
          No PDF reports available yet. Analyse a road image to generate a downloadable PDF report.
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {items.map((item) => (
            <div key={item.id} className="card-surface p-5 flex flex-col justify-between gap-4">
              <div className="space-y-3">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <div className="rounded-xl bg-sky-500/15 p-2.5 text-sky-500 shrink-0">
                      <FileText className="h-5 w-5" />
                    </div>
                    <div className="min-w-0">
                      <p className="text-sm font-bold truncate">{item.original_filename}</p>
                      <p className="font-mono text-[11px] text-slate-500">{item.analysis_code}</p>
                    </div>
                  </div>
                  <SeverityBadge severity={item.overall_severity} />
                </div>

                <div className="grid grid-cols-3 gap-2 rounded-xl bg-slate-50 dark:bg-navy-800/70 p-3 text-center text-xs">
                  <div>
                    <p className="text-[10px] text-slate-500">Detections</p>
                    <p className="font-bold">{item.total_detections}</p>
                  </div>
                  <div>
                    <p className="text-[10px] text-slate-500">Confidence</p>
                    <p className="font-bold">{(item.average_confidence * 100).toFixed(1)}%</p>
                  </div>
                  <div>
                    <p className="text-[10px] text-slate-500">Area Est.</p>
                    <p className="font-bold">{item.damaged_area_percentage}%</p>
                  </div>
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 pt-2 border-t border-slate-200 dark:border-slate-800">
                <span className="text-[11px] text-slate-500">
                  {new Date(item.created_at).toLocaleDateString()}
                </span>
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => setPreviewUrl(resolveMediaUrl(`${item.report_url}?inline=1`))}
                    className="btn-secondary px-3 py-1.5 text-xs"
                  >
                    <Eye className="h-3.5 w-3.5" />
                    Preview
                  </button>
                  <a
                    href={resolveMediaUrl(item.report_url)}
                    download
                    className="btn-primary px-3 py-1.5 text-xs"
                  >
                    <Download className="h-3.5 w-3.5" />
                    PDF
                  </a>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {previewUrl && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4">
          <div className="w-full max-w-5xl h-[88vh] rounded-2xl overflow-hidden bg-white dark:bg-navy-900 border border-slate-700 flex flex-col">
            <div className="flex items-center justify-between px-5 py-3 border-b border-slate-200 dark:border-slate-800">
              <span className="text-sm font-bold">PDF Inspection Report Preview</span>
              <button
                onClick={() => setPreviewUrl(null)}
                className="btn-secondary px-3 py-1 text-xs"
              >
                Close
              </button>
            </div>
            <iframe title="PDF Report Preview" src={previewUrl} className="w-full flex-1 border-0" />
          </div>
        </div>
      )}
    </div>
  );
}
