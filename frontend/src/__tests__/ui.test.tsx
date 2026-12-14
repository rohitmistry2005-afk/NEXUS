import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { CitationText } from '../components/CitationPanel';
import { Sidebar } from '../components/Sidebar';
import { ChatPage } from '../pages/ChatPage';
import type { CitationSummary, KnowledgeBase } from '../api/types';

describe('NEXUS Core UI Components', () => {
  it('renders inline clickable citation badges matching backend CitationSummary entries', () => {
    const onSelect = vi.fn();
    const citations: CitationSummary[] = [
      {
        citation_id: 'cit-1',
        message_id: 'msg-1',
        evidence_id: '[1]',
        modality: 'text',
        source_id: 'src-1',
        chunk_id: 'chk-1',
        visual_asset_id: null,
        structured_table_id: null,
        structured_query_run_id: null,
        cell_references: null,
        audio_asset_id: null,
        audio_transcript_id: null,
        audio_start_ms: null,
        audio_end_ms: null,
        video_asset_id: null,
        video_frame_id: null,
        video_timestamp_ms: null,
        video_end_ms: null,
        display_range: null,
        filename: 'architecture.pdf',
        content_generation: 1,
        index_generation: 1,
        page_number: 3,
        location: {},
        content_unit_ids: [],
        excerpt: 'ResourceGuard enforces 1 active heavy model.',
        similarity_score: 0.91,
        availability_status: 'AVAILABLE',
        extraction_method: 'pymupdf',
        coordinate_space: null,
        model_revision: 'rev1',
        created_at: '2026-12-14T00:00:00Z',
      },
    ];

    render(
      <CitationText
        text="NEXUS enforces a single active model policy [1]."
        citations={citations}
        onSelectCitation={onSelect}
      />
    );

    const badge = screen.getByRole('button', { name: '[1]' });
    fireEvent.click(badge);
    expect(onSelect).toHaveBeenCalledTimes(1);
    expect(onSelect).toHaveBeenCalledWith(citations[0]);
  });

  it('renders Sidebar KB selector cleanly and switches KB selection', () => {
    const onSelectKb = vi.fn();
    const kbs: KnowledgeBase[] = [
      {
        id: 'kb-a',
        name: 'Research Corpus',
        description: 'Docs',
        status: 'ACTIVE',
        created_at: '2026-12-14T00:00:00Z',
        updated_at: '2026-12-14T00:00:00Z',
      },
      {
        id: 'kb-b',
        name: 'Video Archive',
        description: 'Clips',
        status: 'ACTIVE',
        created_at: '2026-12-14T00:00:00Z',
        updated_at: '2026-12-14T00:00:00Z',
      },
    ];

    render(
      <Sidebar
        activeTab="chat"
        onSelectTab={vi.fn()}
        knowledgeBases={kbs}
        selectedKbId="kb-a"
        onSelectKb={onSelectKb}
        backendHealthy={true}
        resources={null}
        storage={null}
      />
    );

    expect(screen.getByText('ONLINE')).toBeInTheDocument();
    const select = screen.getByLabelText('Active Knowledge Base');
    fireEvent.change(select, { target: { value: 'kb-b' } });
    expect(onSelectKb).toHaveBeenCalledWith('kb-b');
  });

  it('defaults ChatPage external generation toggle to OFF and updates privacy banner only on opt-in', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ items: [], total: 0, limit: 50, offset: 0 }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    vi.stubGlobal('fetch', fetchMock);

    render(<ChatPage selectedKbId="kb-a" />);

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalled();
    });

    expect(screen.getByText('100% Local Privacy Mode')).toBeInTheDocument();
    const externalToggle = screen.getByLabelText(/External Gemini Opt-In/i) as HTMLInputElement;
    expect(externalToggle.checked).toBe(false);

    fireEvent.click(externalToggle);
    expect(externalToggle.checked).toBe(true);
    expect(screen.getByText(/External API Opt-In \(Gemini\)/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Allow Image Upload/i)).toBeInTheDocument();

    const modeSelect = screen.getByLabelText('Retrieval Mode') as HTMLSelectElement;
    expect(modeSelect.value).toBe('auto');
    fireEvent.change(modeSelect, { target: { value: 'hybrid' } });
    expect(modeSelect.value).toBe('hybrid');
  });
});
