import { AlertTriangle, CheckCircle2, Settings, Terminal } from "lucide-react";
import { Link } from "react-router-dom";

export default function ModelStatusBanner({ health, compact = false }) {
  if (!health) return null;
  const model = health.model;

  if (model?.model_loaded) {
    if (compact) return null;
    return (
      <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-700 dark:text-emerald-300 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-500" />
          <span>
            <strong>YOLO Model Ready:</strong> {model.status_message}
          </span>
        </div>
        <span className="font-mono text-xs opacity-80">Device: {model.device}</span>
      </div>
    );
  }

  return (
    <div className="rounded-2xl border border-amber-500/40 bg-amber-500/10 p-4 text-sm text-amber-800 dark:text-amber-200">
      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          <AlertTriangle className="h-5 w-5 shrink-0 text-amber-500 mt-0.5" />
          <div className="space-y-1.5">
            <p className="font-semibold text-amber-900 dark:text-amber-100">
              AI Model Weights Not Configured — Inference Disabled
            </p>
            <p className="text-xs leading-relaxed opacity-90">
              {model?.status_message ||
                "No road damage YOLO weights were found. This system never generates fake or simulated detections."}
            </p>
            <div className="mt-2 rounded-lg bg-slate-950/70 px-3 py-2 font-mono text-[11px] text-sky-300 flex items-center gap-2">
              <Terminal className="h-3.5 w-3.5 shrink-0" />
              <span>python training/download_pretrained.py</span>
            </div>
          </div>
        </div>
        <Link
          to="/settings"
          className="inline-flex items-center gap-1.5 rounded-xl bg-amber-500/20 hover:bg-amber-500/30 border border-amber-500/40 px-3 py-1.5 text-xs font-semibold shrink-0 transition"
        >
          <Settings className="h-3.5 w-3.5" />
          Configure Model
        </Link>
      </div>
    </div>
  );
}
