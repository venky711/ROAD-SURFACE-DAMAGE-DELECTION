import {
  ArcElement,
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Filler,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  Title,
  Tooltip,
} from "chart.js";
import { Bar, Doughnut, Line } from "react-chartjs-2";

ChartJS.register(
  CategoryScale,
  LinearScale,
  BarElement,
  PointElement,
  LineElement,
  ArcElement,
  Title,
  Tooltip,
  Legend,
  Filler
);

function getAxisTheme(isDark) {
  return {
    tickColor: isDark ? "#94a3b8" : "#475569",
    gridColor: isDark ? "rgba(148, 163, 184, 0.1)" : "rgba(15, 23, 42, 0.08)",
    legendColor: isDark ? "#cbd5e1" : "#334155",
  };
}

export function CategoryDistributionChart({ distribution = {}, isDark = true }) {
  const labels = Object.keys(distribution);
  const values = Object.values(distribution);
  const theme = getAxisTheme(isDark);

  const data = {
    labels,
    datasets: [
      {
        label: "Detections",
        data: values,
        backgroundColor: [
          "rgba(239, 68, 68, 0.85)",
          "rgba(56, 189, 248, 0.85)",
          "rgba(6, 182, 212, 0.85)",
          "rgba(249, 115, 22, 0.85)",
          "rgba(168, 85, 247, 0.85)",
        ],
        borderColor: isDark ? "#0a1122" : "#ffffff",
        borderWidth: 2,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    cutout: "62%",
    plugins: {
      legend: {
        position: "bottom",
        labels: { color: theme.legendColor, boxWidth: 12, padding: 14, font: { size: 11 } },
      },
    },
  };

  return <Doughnut data={data} options={options} />;
}

export function SeverityDistributionChart({ distribution = {}, isDark = true }) {
  const labels = ["LOW", "MEDIUM", "HIGH", "CRITICAL"];
  const values = labels.map((l) => distribution[l] || 0);
  const theme = getAxisTheme(isDark);

  const data = {
    labels,
    datasets: [
      {
        label: "Cases",
        data: values,
        backgroundColor: [
          "rgba(16, 185, 129, 0.85)",
          "rgba(245, 158, 11, 0.85)",
          "rgba(249, 115, 22, 0.85)",
          "rgba(239, 68, 68, 0.85)",
        ],
        borderRadius: 8,
        maxBarThickness: 44,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { display: false } },
    scales: {
      x: { ticks: { color: theme.tickColor }, grid: { display: false } },
      y: {
        beginAtZero: true,
        ticks: { color: theme.tickColor, precision: 0 },
        grid: { color: theme.gridColor },
      },
    },
  };

  return <Bar data={data} options={options} />;
}

export function DailyActivityChart({ activity = [], isDark = true }) {
  const theme = getAxisTheme(isDark);
  const labels = activity.map((d) => d.date.slice(5));

  const data = {
    labels,
    datasets: [
      {
        label: "Damages Detected",
        data: activity.map((d) => d.damages),
        borderColor: "#38bdf8",
        backgroundColor: "rgba(56, 189, 248, 0.16)",
        fill: true,
        tension: 0.35,
        pointRadius: 3.5,
      },
      {
        label: "Analyses Run",
        data: activity.map((d) => d.analyses),
        borderColor: "#06b6d4",
        backgroundColor: "rgba(6, 182, 212, 0.08)",
        fill: false,
        tension: 0.35,
        pointRadius: 3.5,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        position: "top",
        align: "end",
        labels: { color: theme.legendColor, boxWidth: 10, font: { size: 11 } },
      },
    },
    scales: {
      x: { ticks: { color: theme.tickColor }, grid: { display: false } },
      y: {
        beginAtZero: true,
        ticks: { color: theme.tickColor, precision: 0 },
        grid: { color: theme.gridColor },
      },
    },
  };

  return <Line data={data} options={options} />;
}

export function MediaTypeComparisonChart({ stats = {}, isDark = true }) {
  const theme = getAxisTheme(isDark);
  const img = stats.image || { analyses: 0, damages: 0 };
  const vid = stats.video || { analyses: 0, damages: 0 };

  const data = {
    labels: ["Image Analysis", "Video Analysis"],
    datasets: [
      {
        label: "Files Analysed",
        data: [img.analyses, vid.analyses],
        backgroundColor: "rgba(14, 165, 233, 0.85)",
        borderRadius: 8,
        maxBarThickness: 36,
      },
      {
        label: "Unique Damages Detected",
        data: [img.damages, vid.damages],
        backgroundColor: "rgba(6, 182, 212, 0.85)",
        borderRadius: 8,
        maxBarThickness: 36,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        position: "top",
        align: "end",
        labels: { color: theme.legendColor, boxWidth: 10, font: { size: 11 } },
      },
    },
    scales: {
      x: { ticks: { color: theme.tickColor }, grid: { display: false } },
      y: {
        beginAtZero: true,
        ticks: { color: theme.tickColor, precision: 0 },
        grid: { color: theme.gridColor },
      },
    },
  };

  return <Bar data={data} options={options} />;
}
