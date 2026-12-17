const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

export function resolveMediaUrl(path) {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE}${path}`;
}

async function handleResponse(res) {
  if (res.ok) {
    return res.json();
  }
  let payload = null;
  try {
    payload = await res.json();
  } catch {
    payload = { detail: `Request failed with status ${res.status}` };
  }

  const err = new Error(
    typeof payload?.detail === "string"
      ? payload.detail
      : payload?.detail?.message || `HTTP ${res.status}`
  );
  err.status = res.status;
  err.code = payload?.detail?.code || null;
  err.setupSteps = payload?.detail?.setup_steps || null;
  err.raw = payload;
  throw err;
}

export const api = {
  async getHealth() {
    const res = await fetch(`${API_BASE}/api/health`);
    return handleResponse(res);
  },

  async getDashboardStats() {
    const res = await fetch(`${API_BASE}/api/dashboard/stats`);
    return handleResponse(res);
  },

  async analyzeImage(file, options = {}) {
    const form = new FormData();
    form.append("file", file);
    if (options.confidenceThreshold != null) {
      form.append("confidence_threshold", String(options.confidenceThreshold));
    }
    if (options.iouThreshold != null) {
      form.append("iou_threshold", String(options.iouThreshold));
    }
    if (options.enableDenoise != null) {
      form.append("enable_denoise", String(options.enableDenoise));
    }
    if (options.enableClahe != null) {
      form.append("enable_clahe", String(options.enableClahe));
    }
    if (options.enableTiledInference != null) {
      form.append("enable_tiled_inference", String(options.enableTiledInference));
    }
    if (options.enableRoadMasking != null) {
      form.append("enable_road_masking", String(options.enableRoadMasking));
    }
    if (options.enableCvHybrid != null) {
      form.append("enable_cv_hybrid", String(options.enableCvHybrid));
    }

    const res = await fetch(`${API_BASE}/api/analyze/image`, {
      method: "POST",
      body: form,
    });
    return handleResponse(res);
  },

  async analyzeVideo(file, options = {}) {
    const form = new FormData();
    form.append("file", file);
    if (options.frameSampleRate != null) {
      form.append("frame_sample_rate", String(options.frameSampleRate));
    }
    if (options.confidenceThreshold != null) {
      form.append("confidence_threshold", String(options.confidenceThreshold));
    }
    if (options.iouThreshold != null) {
      form.append("iou_threshold", String(options.iouThreshold));
    }
    if (options.jobId) {
      form.append("job_id", options.jobId);
    }

    const res = await fetch(`${API_BASE}/api/analyze/video`, {
      method: "POST",
      body: form,
    });
    return handleResponse(res);
  },

  async getVideoProgress(jobId) {
    const res = await fetch(`${API_BASE}/api/analyze/video/progress/${encodeURIComponent(jobId)}`);
    return handleResponse(res);
  },

  async getHistory(params = {}) {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "" && v !== "ALL" && v !== "all") {
        qs.set(k, String(v));
      }
    });
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    const res = await fetch(`${API_BASE}/api/history${suffix}`);
    return handleResponse(res);
  },

  async getHistoryItem(id) {
    const res = await fetch(`${API_BASE}/api/history/${id}`);
    return handleResponse(res);
  },

  async deleteHistoryItem(id) {
    const res = await fetch(`${API_BASE}/api/history/${id}`, {
      method: "DELETE",
    });
    return handleResponse(res);
  },

  async getSettings() {
    const res = await fetch(`${API_BASE}/api/settings`);
    return handleResponse(res);
  },

  async updateSettings(payload) {
    const res = await fetch(`${API_BASE}/api/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return handleResponse(res);
  },

  async reloadModel() {
    const res = await fetch(`${API_BASE}/api/model/reload`, { method: "POST" });
    return handleResponse(res);
  },

  async getModelMetrics() {
    const res = await fetch(`${API_BASE}/api/model/metrics`);
    return handleResponse(res);
  },
};
