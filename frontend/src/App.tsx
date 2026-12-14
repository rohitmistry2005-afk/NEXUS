import { useCallback, useEffect, useState } from 'react';
import { knowledgeApi, systemApi } from './api';
import type { KnowledgeBase, ResourceResponse, SourceItem, StorageResponse } from './api/types';
import { Sidebar, type NavTab } from './components/Sidebar';
import { ChatPage } from './pages/ChatPage';
import { DashboardPage } from './pages/DashboardPage';
import { EvaluationPage } from './pages/EvaluationPage';
import { GraphPage } from './pages/GraphPage';
import { KnowledgeBasePage } from './pages/KnowledgeBasePage';
import { MediaViewerPage } from './pages/MediaViewerPage';
import { SearchPage } from './pages/SearchPage';
import { SettingsPage } from './pages/SettingsPage';

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('dashboard');
  const [knowledgeBases, setKnowledgeBases] = useState<KnowledgeBase[]>([]);
  const [selectedKbId, setSelectedKbId] = useState<string>('');
  const [inspectSourceId, setInspectSourceId] = useState<string | null>(null);
  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null);
  const [resources, setResources] = useState<ResourceResponse | null>(null);
  const [storage, setStorage] = useState<StorageResponse | null>(null);

  const loadKnowledgeBases = useCallback(async () => {
    try {
      const res = await knowledgeApi.listKnowledgeBases({ limit: 100 });
      setKnowledgeBases(res.items);
      setSelectedKbId((current) => {
        if (current && res.items.some((k) => k.id === current)) return current;
        return res.items[0]?.id ?? '';
      });
    } catch {
      // Handled gracefully by offline status pill / page error banners
    }
  }, []);

  const loadShellTelemetry = useCallback(async () => {
    try {
      const [h, r, s] = await Promise.all([
        systemApi.getHealth(),
        systemApi.getSystemResources(),
        systemApi.getSystemStorage(),
      ]);
      setBackendHealthy(h.status === 'ok' || h.status === 'healthy');
      setResources(r);
      setStorage(s);
    } catch {
      setBackendHealthy(false);
    }
  }, []);

  useEffect(() => {
    void loadKnowledgeBases();
    void loadShellTelemetry();
  }, [loadKnowledgeBases, loadShellTelemetry]);

  const handleInspectSource = (source: SourceItem) => {
    setInspectSourceId(source.id);
    setActiveTab('media');
  };

  const handleJumpToMediaSource = (sourceId: string) => {
    setInspectSourceId(sourceId);
    setActiveTab('media');
  };

  return (
    <div className="flex h-screen overflow-hidden bg-nexus-bg text-slate-100">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        knowledgeBases={knowledgeBases}
        selectedKbId={selectedKbId}
        onSelectKb={setSelectedKbId}
        backendHealthy={backendHealthy}
        resources={resources}
        storage={storage}
      />
      <main className="flex-1 overflow-y-auto p-6">
        {activeTab === 'dashboard' && (
          <DashboardPage
            knowledgeBases={knowledgeBases}
            selectedKbId={selectedKbId}
            onNavigate={setActiveTab}
            onRefreshShell={() => void loadShellTelemetry()}
          />
        )}
        {activeTab === 'knowledge' && (
          <KnowledgeBasePage
            knowledgeBases={knowledgeBases}
            selectedKbId={selectedKbId}
            onSelectKb={setSelectedKbId}
            onRefreshKbs={loadKnowledgeBases}
            onInspectSource={handleInspectSource}
          />
        )}
        {activeTab === 'chat' && <ChatPage selectedKbId={selectedKbId} />}
        {activeTab === 'search' && (
          <SearchPage
            selectedKbId={selectedKbId}
            onJumpToMediaSource={handleJumpToMediaSource}
          />
        )}
        {activeTab === 'media' && (
          <MediaViewerPage
            selectedKbId={selectedKbId}
            initialSourceId={inspectSourceId}
          />
        )}
        {activeTab === 'graph' && <GraphPage selectedKbId={selectedKbId} />}
        {activeTab === 'evaluation' && <EvaluationPage />}
        {activeTab === 'settings' && <SettingsPage />}
      </main>
    </div>
  );
}

export default App;
