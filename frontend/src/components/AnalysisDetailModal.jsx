import { Download, FileText, X } from "lucide-react";
import { resolveMediaUrl } from "../services/api";
import SeverityBadge from "./SeverityBadge";

export default function AnalysisDetailModal({ record, onClose }) {
  if (!record) return null;

  const isVideo = record.media_type === "video";

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 backdrop-blur-sm p-4">
      <div className="relative w-full max-w-5xl max-h-[90vh] overflow-y-auto rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-navy-900 shadow-2xl">
        <div className="sticky top-0 z-10 flex items-center justify-between border-b border-slate-200 dark:border-slate-800 bg-white/95 dark:bg-navy-900/95 backdrop-blur px-6 py-4">
          <div>
            <div className="flex items-center gap-3">
              <h3 className="text-lg font-bold">{record.original_filename}</h3>
              <SeverityBadge severity={record.overall_severity} />
            </div>
            <p className="text-xs font-mono text-slate-500 dark:text-slate-400 mt-0.5">
              {record.analysis_code} • {new Date(record.created_at).toLocaleString()}
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-2 text-slate-400 hover:bg-slate-100 dark:hover:bg-navy-800 hover:text-slate-700 dark:hover:text-white"
            aria-label="Close modal"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="p-6 space-y-6">
          {/* Media preview */}
          {isVideo ? (
            <div className="rounded-xl overflow-hidden border border-slate-200 dark:border-slate-800 bg-black">
              <video
                controls
                className="w-full max-h-[420px] object-contain mx-auto"
                src={resolveMediaUrl(record.processed_url)}
              />
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="space-y-2">
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Original Uploaded Image
                </p>
                <img
                  src={resolveMediaUrl(record.original_url)}
                  alt="Original road"
                  className="w-full h-64 object-contain rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-950/30"
                />
              </div>
              <div className="space-y-2">
                <p className="text-xs font-semibold uppercase tracking-wider text-sky-500">
                  AI Annotated Detection Output
                </p>
                <img
                  src={resolveMediaUrl(record.processed_url)}
                  alt="Annotated road damage"
                  className="w-full h-64 object-contain rounded-xl border border-sky-500/30 bg-slate-950/30"
                />
              </div>
            </div>
          )}

          {/* Metrics Row */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="rounded-xl bg-slate-100 dark:bg-navy-800 p-3.5">
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {isVideo ? "Unique Observations" : "Total Detections"}
              </p>
              <p className="text-xl font-bold mt-0.5">{record.total_detections}</p>
            </div>
            <div className="rounded-xl bg-slate-100 dark:bg-navy-800 p-3.5">
              <p className="text-xs text-slate-500 dark:text-slate-400">Primary Category</p>
              <p className="text-base font-semibold mt-1 truncate">{record.primary_category}</p>
            </div>
            <div className="rounded-xl bg-slate-100 dark:bg-navy-800 p-3.5">
              <p className="text-xs text-slate-500 dark:text-slate-400">Avg Confidence</p>
              <p className="text-xl font-bold mt-0.5">
                {(record.average_confidence * 100).toFixed(1)}%
              </p>
            </div>
            <div className="rounded-xl bg-slate-100 dark:bg-navy-800 p-3.5">
              <p className="text-xs text-slate-500 dark:text-slate-400">Damaged Area (Est.)</p>
              <p className="text-xl font-bold mt-0.5">{record.damaged_area_percentage}%</p>
            </div>
          </div>

          {/* Recommendations */}
          {record.recommendations?.length > 0 && (
            <div className="space-y-2">
              <h4 className="text-sm font-semibold">Preliminary Recommendations</h4>
              <div className="space-y-2">
                {record.recommendations.map((rec, idx) => (
                  <div
                    key={idx}
                    className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-navy-800/60 p-3 text-sm"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold">{rec.title}</span>
                      <SeverityBadge severity={rec.severity} />
                    </div>
                    <p className="text-xs text-slate-600 dark:text-slate-300 mt-1">{rec.action}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Action Footer */}
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 dark:border-slate-800 pt-4">
            <p className="text-[11px] text-slate-500 max-w-xl">{record.disclaimer}</p>
            <div className="flex items-center gap-2">
              <a
                href={`${resolveMediaUrl(record.processed_url)}?download=1`}
                download
                className="btn-secondary text-xs"
              >
                <Download className="h-4 w-4" />
                Download Processed {isVideo ? "Video" : "Image"}
              </a>
              {record.report_url && (
                <a
                  href={resolveMediaUrl(record.report_url)}
                  download
                  className="btn-primary text-xs"
                >
                  <FileText className="h-4 w-4" />
                  Download PDF Report
                </a>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
