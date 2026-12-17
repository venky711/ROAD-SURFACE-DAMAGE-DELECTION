import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import DashboardLayout from "./layouts/DashboardLayout";
import { useTheme } from "./hooks/useTheme";
import { useSystemHealth } from "./hooks/useSystemHealth";
import OverviewPage from "./pages/OverviewPage";
import ImageAnalysisPage from "./pages/ImageAnalysisPage";
import VideoAnalysisPage from "./pages/VideoAnalysisPage";
import DetectionHistoryPage from "./pages/DetectionHistoryPage";
import AnalyticsPage from "./pages/AnalyticsPage";
import ReportsPage from "./pages/ReportsPage";
import SettingsPage from "./pages/SettingsPage";
import AboutPage from "./pages/AboutPage";

export default function App() {
  const { isDark, toggleTheme } = useTheme();
  const { health, refresh } = useSystemHealth();

  return (
    <BrowserRouter>
      <Routes>
        <Route
          element={
            <DashboardLayout
              isDark={isDark}
              toggleTheme={toggleTheme}
              health={health}
              onRefreshHealth={refresh}
            />
          }
        >
          <Route path="/" element={<OverviewPage />} />
          <Route path="/image-analysis" element={<ImageAnalysisPage />} />
          <Route path="/video-analysis" element={<VideoAnalysisPage />} />
          <Route path="/history" element={<DetectionHistoryPage />} />
          <Route path="/analytics" element={<AnalyticsPage />} />
          <Route path="/reports" element={<ReportsPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="/about" element={<AboutPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
