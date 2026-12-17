const STYLES = {
  NONE: "bg-slate-500/15 text-slate-500 dark:text-slate-300 border-slate-400/30",
  LOW: "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border-emerald-500/30",
  MEDIUM: "bg-amber-500/15 text-amber-600 dark:text-amber-400 border-amber-500/30",
  HIGH: "bg-orange-500/15 text-orange-600 dark:text-orange-400 border-orange-500/30",
  CRITICAL: "bg-rose-500/15 text-rose-600 dark:text-rose-400 border-rose-500/40",
};

export default function SeverityBadge({ severity = "NONE", size = "sm" }) {
  const normalized = String(severity || "NONE").toUpperCase();
  const cls = STYLES[normalized] || STYLES.NONE;
  const sizeCls = size === "lg" ? "px-3 py-1 text-xs" : "px-2.5 py-0.5 text-[11px]";

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-semibold tracking-wide ${cls} ${sizeCls}`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full ${
          normalized === "CRITICAL"
            ? "bg-rose-500 animate-pulse"
            : normalized === "HIGH"
            ? "bg-orange-500"
            : normalized === "MEDIUM"
            ? "bg-amber-500"
            : normalized === "LOW"
            ? "bg-emerald-500"
            : "bg-slate-400"
        }`}
      />
      {normalized}
    </span>
  );
}
