import { useEffect, useState } from "react";
import { useOutletContext } from "react-router-dom";
import { CheckCircle2, RefreshCw, Save, Sliders } from "lucide-react";
import { api } from "../services/api";
import ModelStatusBanner from "../components/ModelStatusBanner";

export default function SettingsPage() {
  const { health, onRefreshHealth } = useOutletContext();
  const [form, setForm] = useState(null);
  const [saving, setSaving] = useState(false);
  const [reloading, setReloading] = useState(false);
  const [feedback, setFeedback] = useState(null);

  useEffect(() => {
    api
      .getSettings()
      .then(setForm)
      .catch(() => {});
  }, []);

  const handleSave = async (e) => {
    e.preventDefault();
    if (!form) return;
    setSaving(true);
    setFeedback(null);
    try {
      const updated = await api.updateSettings(form);
      setForm(updated);
      await onRefreshHealth?.();
      setFeedback({ type: "success", text: "Pipeline settings saved and applied." });
    } catch (err) {
      setFeedback({ type: "error", text: err.message });
    } finally {
      setSaving(false);
    }
  };

  const handleReloadModel = async () => {
    setReloading(true);
    setFeedback(null);
    try {
      const status = await api.reloadModel();
      await onRefreshHealth?.();
      setFeedback({
        type: status.model_loaded ? "success" : "error",
        text: status.status_message,
      });
    } catch (err) {
      setFeedback({ type: "error", text: err.message });
    } finally {
      setReloading(false);
    }
  };

  if (!form) {
    return <div className="p-8 text-sm text-slate-500">Loading settings...</div>;
  }

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h2 className="text-xl font-bold tracking-tight">System &amp; Model Settings</h2>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
          Configure inference thresholds, tiled analysis, road segmentation, hardware device, and
          model weights path
        </p>
      </div>

      <ModelStatusBanner health={health} />

      {feedback && (
        <div
          className={`rounded-xl border px-4 py-3 text-xs flex items-center gap-2 ${
            feedback.type === "success"
              ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-600 dark:text-emerald-300"
              : "border-rose-500/40 bg-rose-500/10 text-rose-600 dark:text-rose-300"
          }`}
        >
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{feedback.text}</span>
        </div>
      )}

      <form onSubmit={handleSave} className="card-surface p-6 space-y-6">
        <div className="flex items-center gap-2 text-sm font-bold border-b border-slate-200 dark:border-slate-800 pb-3">
          <Sliders className="h-4 w-4 text-sky-500" />
          Detection, Tiling &amp; Hardware Parameters
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
          <div>
            <label className="block text-xs font-semibold mb-1.5">
              Confidence Threshold ({(form.confidence_threshold * 100).toFixed(0)}%)
            </label>
            <input
              type="range"
              min="0.05"
              max="0.90"
              step="0.05"
              value={form.confidence_threshold}
              onChange={(e) =>
                setForm({ ...form, confidence_threshold: parseFloat(e.target.value) })
              }
              className="w-full accent-sky-500"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold mb-1.5">
              NMS IoU Threshold ({form.iou_threshold.toFixed(2)})
            </label>
            <input
              type="range"
              min="0.10"
              max="0.90"
              step="0.05"
              value={form.iou_threshold}
              onChange={(e) => setForm({ ...form, iou_threshold: parseFloat(e.target.value) })}
              className="w-full accent-sky-500"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold mb-1.5">
              Max Image Resolution (px)
            </label>
            <input
              type="number"
              min="320"
              max="3840"
              step="64"
              value={form.max_inference_dim}
              onChange={(e) =>
                setForm({ ...form, max_inference_dim: parseInt(e.target.value || "1280", 10) })
              }
              className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-800 px-3 py-2 text-xs"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold mb-1.5">
              Tile Size (px) for High-Res Inference
            </label>
            <input
              type="number"
              min="320"
              max="1280"
              step="64"
              value={form.tile_size ?? 640}
              onChange={(e) =>
                setForm({ ...form, tile_size: parseInt(e.target.value || "640", 10) })
              }
              className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-800 px-3 py-2 text-xs"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold mb-1.5">
              Tile Overlap ({Math.round((form.tile_overlap ?? 0.25) * 100)}%)
            </label>
            <input
              type="range"
              min="0.00"
              max="0.50"
              step="0.05"
              value={form.tile_overlap ?? 0.25}
              onChange={(e) => setForm({ ...form, tile_overlap: parseFloat(e.target.value) })}
              className="w-full accent-sky-500"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold mb-1.5">
              Maximum Detections per Image
            </label>
            <input
              type="number"
              min="5"
              max="300"
              value={form.max_detections ?? 100}
              onChange={(e) =>
                setForm({ ...form, max_detections: parseInt(e.target.value || "100", 10) })
              }
              className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-800 px-3 py-2 text-xs"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold mb-1.5">Inference Device</label>
            <select
              value={form.inference_device ?? "auto"}
              onChange={(e) => setForm({ ...form, inference_device: e.target.value })}
              className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-800 px-3 py-2 text-xs"
            >
              <option value="auto">Auto (Use CUDA GPU if available, else CPU)</option>
              <option value="cpu">CPU Only</option>
              <option value="cuda:0">CUDA GPU (cuda:0)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold mb-1.5">
              Video Frame Sample Rate (every Nth frame)
            </label>
            <input
              type="number"
              min="1"
              max="60"
              value={form.frame_sample_rate}
              onChange={(e) =>
                setForm({ ...form, frame_sample_rate: parseInt(e.target.value || "5", 10) })
              }
              className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-800 px-3 py-2 text-xs"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <label className="flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-800 px-4 py-3 text-xs cursor-pointer">
            <span>Enable Tiled High-Res Inference</span>
            <input
              type="checkbox"
              checked={form.enable_tiled_inference ?? true}
              onChange={(e) => setForm({ ...form, enable_tiled_inference: e.target.checked })}
              className="h-4 w-4 accent-sky-500"
            />
          </label>
          <label className="flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-800 px-4 py-3 text-xs cursor-pointer">
            <span>Enable Road Surface Segmentation</span>
            <input
              type="checkbox"
              checked={form.enable_road_masking ?? true}
              onChange={(e) => setForm({ ...form, enable_road_masking: e.target.checked })}
              className="h-4 w-4 accent-sky-500"
            />
          </label>
          <label className="flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-800 px-4 py-3 text-xs cursor-pointer">
            <span>Enable OpenCV Crack/Pothole Hybrid</span>
            <input
              type="checkbox"
              checked={form.enable_cv_hybrid ?? true}
              onChange={(e) => setForm({ ...form, enable_cv_hybrid: e.target.checked })}
              className="h-4 w-4 accent-sky-500"
            />
          </label>
          <label className="flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-800 px-4 py-3 text-xs cursor-pointer">
            <span>Enable Denoising + CLAHE Enhancement</span>
            <input
              type="checkbox"
              checked={form.enable_denoise && form.enable_clahe}
              onChange={(e) =>
                setForm({
                  ...form,
                  enable_denoise: e.target.checked,
                  enable_clahe: e.target.checked,
                })
              }
              className="h-4 w-4 accent-sky-500"
            />
          </label>
        </div>

        <div>
          <label className="block text-xs font-semibold mb-1.5">
            YOLO Model Weights Path (relative to backend/ or absolute)
          </label>
          <div className="flex flex-col sm:flex-row gap-2">
            <input
              type="text"
              value={form.model_weights_path}
              onChange={(e) => setForm({ ...form, model_weights_path: e.target.value })}
              className="flex-1 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-800 px-3 py-2 font-mono text-xs"
            />
            <button
              type="button"
              onClick={handleReloadModel}
              disabled={reloading}
              className="btn-secondary text-xs"
            >
              <RefreshCw className={`h-4 w-4 ${reloading ? "animate-spin" : ""}`} />
              Reload Weights
            </button>
          </div>
        </div>

        <div className="flex justify-end pt-2 border-t border-slate-200 dark:border-slate-800">
          <button type="submit" disabled={saving} className="btn-primary">
            <Save className="h-4 w-4" />
            {saving ? "Saving..." : "Save Configuration"}
          </button>
        </div>
      </form>
    </div>
  );
}
