export interface ApiErrorPayload {
  error_code: string;
  message: string;
  details: Record<string, unknown>;
  correlation_id?: string | null;
}

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  app_version: string;
  env: string;
  timestamp_utc: string;
}

export interface ReadinessResponse {
  ready: boolean;
  database: Record<string, unknown>;
  resource_state: string;
  supported_job_types: string[];
  timestamp_utc: string;
}

export interface ResourceResponse {
  state: string;
  allowed: boolean;
  primary_reason_code: string;
  primary_explanation: string;
  cancellation_recommended: boolean;
  warnings: string[];
  active_heavy_workers: number;
  max_heavy_workers: number;
  phase_budget_exceeded: boolean;
  reading: {
    ram_total_bytes?: number;
    ram_available_bytes?: number;
    ram_used_percent?: number;
    c_drive_free_bytes?: number;
    project_total_bytes?: number;
    [key: string]: unknown;
  } | null;
  process_tree: Record<string, unknown>;
  thresholds: Record<string, unknown>;
  recent_events: Array<Record<string, unknown>>;
}

export interface StorageResponse {
  snapshot: {
    captured_at_utc?: string;
    project_total_bytes?: number;
    storage_dir_bytes?: number;
    reserved_bytes?: number;
    c_drive_free_bytes?: number | null;
    project_drive_free_bytes?: number;
    [key: string]: unknown;
  };
  usage_by_category: Record<string, unknown>;
  stale_candidates_count: number;
}

export interface ModelsResponse {
  cache_accounting: Record<string, unknown>;
  models: Array<{
    model_id: string;
    model_name?: string;
    status?: string;
    revision?: string;
    device?: string;
    last_warmup_ms?: number | null;
    [key: string]: unknown;
  }>;
}

export interface WorkersResponse {
  active_workers: Array<Record<string, unknown>>;
  active_count: number;
  tracked_process_count: number;
  max_heavy_workers: number;
  process_tree: Record<string, unknown>;
  recent_workers: Array<Record<string, unknown>>;
}

export interface KnowledgeBase {
  id: string;
  name: string;
  description: string;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface SourceItem {
  id: string;
  knowledge_base_id: string;
  original_filename: string;
  stored_filename: string;
  relative_storage_path: string;
  media_type: string;
  file_extension: string;
  file_size_bytes: number;
  content_hash: string | null;
  status: string;
  storage_verified: boolean;
  source_origin: string;
  page_count: number | null;
  content_unit_count: number;
  chunk_count: number;
  extracted_text_bytes: number;
  processing_version: string | null;
  extraction_completeness: string | null;
  ocr_required: boolean;
  ocr_pages_json: number[] | null;
  processing_warnings_json: string[] | null;
  processed_at: string | null;
  content_generation: number;
  chunking_config_hash: string | null;
  metadata_json: Record<string, unknown>;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface UploadSourceResponse {
  source_id: string;
  knowledge_base_id: string;
  original_filename: string;
  media_type: string;
  file_extension: string;
  file_size_bytes: number;
  content_hash: string;
  status: string;
  storage_verified: boolean;
  source_origin: string;
  content_generation: number;
  chunking_config_hash: string | null;
  page_count: number | null;
  ingestion_job_id: string | null;
  warnings: string[];
  created_at: string;
}

export interface SourceProcessingResponse {
  source_id: string;
  knowledge_base_id: string;
  status: string;
  storage_verified: boolean;
  source_origin: string;
  content_generation: number;
  chunking_config_hash: string | null;
  page_count: number | null;
  content_unit_count: number;
  chunk_count: number;
  extracted_text_bytes: number;
  processing_version: string | null;
  extraction_completeness: string | null;
  ocr_required: boolean;
  ocr_pages: number[];
  warnings: string[];
  error_message: string | null;
  processed_at: string | null;
  latest_job_id: string | null;
  latest_job_status: string | null;
}

export interface SourcePreviewResponse {
  source_id: string;
  status: string;
  preview_text: string;
  returned_chars: number;
  total_extracted_bytes: number;
  truncated: boolean;
}

export interface ContentUnitItem {
  id: string;
  source_id: string;
  knowledge_base_id: string;
  unit_type: string;
  sequence_index: number;
  raw_text: string;
  normalized_text: string;
  page_number: number | null;
  paragraph_index: number | null;
  line_start: number | null;
  line_end: number | null;
  heading_path_json: string[];
  bounding_box_json: number[] | null;
  metadata_json: Record<string, unknown>;
  extraction_status: string;
  processor_version: string;
  created_at: string;
  updated_at: string;
}

export interface ChunkItem {
  id: string;
  source_id: string;
  knowledge_base_id: string;
  primary_content_unit_id: string | null;
  contributing_content_unit_ids: string[];
  sequence_index: number;
  text: string;
  token_count: number;
  tokenizer_identifier: string;
  tokenizer_version: string;
  tokenizer_checksum: string | null;
  content_generation: number;
  chunking_strategy: string;
  chunking_version: string;
  normalized_start_offset: number;
  normalized_end_offset: number;
  content_hash: string;
  page_number: number | null;
  heading_path_json: string[];
  metadata_json: Record<string, unknown>;
  created_at: string;
}

export interface IngestionJob {
  id: string;
  knowledge_base_id: string;
  source_id: string | null;
  job_type: string;
  status: string;
  priority: number;
  progress: number;
  payload_json: Record<string, unknown>;
  result_json: Record<string, unknown> | null;
  error_message: string | null;
  attempt_count: number;
  max_attempts: number;
  cancellation_requested: boolean;
  worker_id: string | null;
  heartbeat_at: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  updated_at: string;
}

export interface EmbedJobResponse {
  job_id: string;
  source_id: string;
  knowledge_base_id: string;
  job_type: string;
  status: string;
  priority: number;
  content_generation: number;
  created_at: string;
}

export interface SourceIndexStatus {
  source_id: string;
  knowledge_base_id: string;
  source_status: string;
  source_content_generation: number;
  chunk_count: number;
  collection_name: string;
  model_version: string;
  index_status: string;
  active_indexed_generation: number;
  pending_indexed_generation: number | null;
  last_indexed_chunk_count: number;
  is_current_generation_indexed: boolean;
  vector_counts: Record<string, number>;
  last_indexed_at: string | null;
  last_error: string | null;
}

export interface SemanticSearchHit {
  rank: number;
  score: number;
  chunk_id: string;
  source_id: string;
  knowledge_base_id: string;
  source_filename: string;
  media_type: string;
  file_extension: string;
  text: string;
  token_count: number;
  sequence_index: number;
  content_generation: number;
  active_index_generation: number;
  model_version: string;
  model_revision: string;
  chunk_content_hash: string;
  contributing_content_unit_ids: string[];
  page_number: number | null;
  paragraph_index: number | null;
  heading_path: string[];
  line_start: number | null;
  line_end: number | null;
  bounding_box: Record<string, unknown> | number[] | null;
  normalized_start_offset: number;
  normalized_end_offset: number;
  extraction_completeness: string;
  ocr_required: boolean;
  processing_warnings: string[];
  qdrant_point_id: string;
  modality: string;
  retrieval_mode: string;
  retrieval_channels: string[];
  bm25_score: number | null;
  dense_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
  dense_rank: number | null;
  bm25_rank: number | null;
  graph_hops: number | null;
  graph_path: string[];
  matched_entities: string[];
}

export interface SemanticSearchResponse {
  query: string;
  knowledge_base_id: string | null;
  top_k: number;
  total_results: number;
  total_candidates: number;
  filtered_stale_or_orphaned: number;
  partial_results: boolean;
  model_version: string;
  collection_name: string;
  elapsed_ms: number;
  retrieval_mode: string;
  deduplicated_count: number;
  results: SemanticSearchHit[];
}

export interface VectorStatsResponse {
  qdrant: Record<string, unknown>;
  visual_qdrant: Record<string, unknown> | null;
  sqlite_vector_references: Record<string, number>;
  sqlite_visual_vector_references: Record<string, number>;
  registered_model_version: string;
  registered_visual_model_version: string | null;
  embedding_model_record: Record<string, unknown> | null;
  visual_model_record: Record<string, unknown> | null;
  model_runtime: Record<string, unknown>;
  visual_model_runtime: Record<string, unknown> | null;
}

export interface VectorHealthResponse {
  healthy: boolean;
  model_verified: boolean;
  model_status: string;
  visual_model_verified: boolean;
  visual_model_status: string;
  collection_name: string;
  qdrant_points_count: number;
  visual_collection_name: string | null;
  visual_qdrant_points_count: number;
  consistency: Record<string, unknown>;
}

export interface HybridSearchResponse {
  query: string;
  mode: string;
  retrieval_mode: string;
  sanitized_match_expression: string;
  knowledge_base_id: string | null;
  top_k: number;
  total_results: number;
  total_candidates: number;
  dense_candidates: number;
  lexical_candidates: number;
  deduplicated_count: number;
  filtered_stale_or_orphaned: number;
  rrf_k: number;
  reranker_applied: boolean;
  results: SemanticSearchHit[];
  visual_results: Array<Record<string, unknown>>;
  table_results: Array<Record<string, unknown>>;
  timings_ms: Record<string, number>;
  routing_decision: RoutingDecisionResponse | null;
  warnings: string[];
}

export interface VisualSearchHit {
  rank: number;
  score: number;
  visual_asset_id: string;
  source_id: string;
  knowledge_base_id: string;
  source_filename: string;
  asset_type: string;
  media_type: string;
  width: number;
  height: number;
  image_hash: string;
  derivative_storage_reference: string;
  thumbnail_storage_reference: string | null;
  content_generation: number;
  visual_index_generation: number;
  model_version: string;
  model_revision: string;
  qdrant_point_id: string;
  page_number: number | null;
  bounding_box: number[] | null;
  coordinate_space: string;
  ocr_text_preview: string | null;
  ocr_mean_confidence: number | null;
  nearby_text: string | null;
  occurrence_pages: number[];
  occurrence_count: number;
}

export interface VisualSearchResponse {
  query: string | null;
  query_modality: string;
  query_image_format: string | null;
  query_image_dimensions: number[] | null;
  knowledge_base_id: string | null;
  top_k: number;
  total_results: number;
  total_candidates: number;
  filtered_stale_or_orphaned: number;
  partial_results: boolean;
  model_version: string;
  collection_name: string;
  elapsed_ms: number;
  results: VisualSearchHit[];
}

export interface TableSearchHit {
  rank: number;
  score: number;
  table_id: string;
  source_id: string;
  knowledge_base_id: string;
  source_filename: string;
  table_name: string;
  canonical_name: string;
  sheet_name: string | null;
  source_page_number: number | null;
  row_count: number;
  column_count: number;
  content_generation: number;
  columns: Array<Record<string, unknown>>;
  extraction_method: string;
}

export interface TableSearchResponse {
  query: string;
  knowledge_base_id: string | null;
  collection_name: string;
  model_version: string;
  total_results: number;
  filtered_stale_or_orphaned: number;
  elapsed_ms: number;
  results: TableSearchHit[];
}

export interface AudioSearchHit {
  rank: number;
  score: number;
  modality: string;
  chunk_id: string;
  source_id: string;
  knowledge_base_id: string;
  audio_asset_id: string;
  audio_transcript_id: string;
  audio_segment_ids: string[];
  source_filename: string;
  content_generation: number;
  active_index_generation: number;
  chunk_content_hash: string;
  start_ms: number;
  end_ms: number;
  display_range: string;
  duration_ms: number;
  language: string | null;
  model_id: string;
  model_revision: string;
  processing_completeness: string;
  timing_provenance: string;
  text: string;
  qdrant_point_id: string;
}

export interface AudioSearchResponse {
  query: string;
  knowledge_base_id: string | null;
  collection_name: string;
  model_version: string;
  top_k: number;
  total_results: number;
  total_candidates_scanned: number;
  filtered_stale_or_orphaned: number;
  partial_results: boolean;
  elapsed_ms: number;
  results: AudioSearchHit[];
}

export interface VideoSearchHit {
  rank?: number;
  score?: number;
  modality?: string;
  source_id?: string;
  source_filename?: string;
  video_asset_id?: string;
  video_frame_id?: string;
  visual_asset_id?: string;
  timestamp_ms?: number;
  start_ms?: number;
  end_ms?: number;
  display_timestamp?: string;
  display_range?: string;
  text?: string;
  ocr_text?: string;
  [key: string]: unknown;
}

export interface VideoSearchResponse {
  query: string | null;
  query_mode: string | null;
  knowledge_base_id: string | null;
  top_k: number;
  total_results: number;
  transcript_results: VideoSearchHit[];
  ocr_results: VideoSearchHit[];
  frame_results: VideoSearchHit[];
  results: VideoSearchHit[];
  scanned_candidates: number;
  filtered_stale_or_orphaned: number;
  search_latency_ms: number;
}

export interface Conversation {
  id: string;
  knowledge_base_id: string;
  title: string;
  status: string;
  created_at: string;
  updated_at: string;
  last_message_at: string | null;
}

export interface CitationSummary {
  citation_id: string;
  message_id: string;
  evidence_id: string;
  modality: string;
  source_id: string | null;
  chunk_id: string | null;
  visual_asset_id: string | null;
  structured_table_id: string | null;
  structured_query_run_id: string | null;
  cell_references: Array<Record<string, unknown>> | null;
  audio_asset_id: string | null;
  audio_transcript_id: string | null;
  audio_start_ms: number | null;
  audio_end_ms: number | null;
  video_asset_id: string | null;
  video_frame_id: string | null;
  video_timestamp_ms: number | null;
  video_end_ms: number | null;
  display_range: string | null;
  filename: string;
  content_generation: number;
  index_generation: number;
  page_number: number | null;
  location: Record<string, unknown>;
  content_unit_ids: string[];
  excerpt: string | null;
  similarity_score: number;
  availability_status: string;
  extraction_method: string | null;
  coordinate_space: string | null;
  model_revision: string | null;
  created_at: string;
}

export interface CitationDetail extends CitationSummary {
  conversation_id: string;
  knowledge_base_id: string;
  content_hash: string;
}

export interface ChatMessage {
  id: string;
  conversation_id: string;
  role: string;
  content: string;
  sequence_index: number;
  status: string;
  generation_mode: string | null;
  provider: string | null;
  model_identifier: string | null;
  request_id: string | null;
  citations: CitationSummary[];
  created_at: string;
  updated_at: string;
}

export interface ChatRequest {
  knowledge_base_id: string;
  conversation_id?: string | null;
  request_id?: string | null;
  question: string;
  source_ids?: string[] | null;
  provider?: 'local' | 'gemini';
  allow_external_generation?: boolean;
  include_visual_evidence?: boolean;
  allow_external_visual_generation?: boolean;
  include_structured_evidence?: boolean;
  allow_external_structured_generation?: boolean;
  include_audio_evidence?: boolean;
  allow_external_audio_transcript_generation?: boolean;
  include_video_evidence?: boolean;
  allow_external_video_generation?: boolean;
  include_graph_evidence?: boolean;
  enable_multimodal_reasoning?: boolean | null;
  retrieval_mode?: 'auto' | 'hybrid' | 'dense' | 'lexical' | null;
  top_k?: number;
}

export interface RoutingDecisionResponse {
  predicted_intent: string;
  confidence: number;
  secondary_intents: Array<{ intent: string; confidence: number }>;
  intent_probabilities: Record<string, number>;
  target_modalities: string[];
  complexity: string;
  chosen_strategy: string;
  effective_retrieval_mode: string;
  recommended_top_k: number;
  recommended_candidate_multiplier: number;
  recommended_dense_weight: number;
  recommended_bm25_weight: number;
  activate_structured: boolean;
  activate_visual: boolean;
  activate_audio: boolean;
  activate_video: boolean;
  low_confidence_fallback: boolean;
  override_applied: boolean;
  override_mode: string | null;
  resource_degraded: boolean;
  degradation_reason: string | null;
  fallback_reason: string | null;
  inventory_adjusted: boolean;
  inventory_adjustment_reason: string | null;
  kb_inventory: Record<string, unknown>;
  feature_breakdown: Record<string, unknown>;
  classifier_version: string;
  routing_latency_ms: number;
}

export interface CrossModalConflict {
  conflict_id: string;
  claim_key: string;
  conflict_type: string;
  severity: string;
  side_a_modality: string;
  side_a_source_id: string;
  side_a_evidence_id: string;
  side_a_value: string;
  side_a_citation: string;
  side_b_modality: string;
  side_b_source_id: string;
  side_b_evidence_id: string;
  side_b_value: string;
  side_b_citation: string;
  explanation: string;
}

export interface CorroboratedClaim {
  claim_key: string;
  statement: string;
  modalities: string[];
  source_ids: string[];
  evidence_ids: string[];
  agreed_value: string | null;
  confidence: number;
}

export interface CrossModalVerificationReport {
  status: string;
  confidence: number;
  sub_queries: Array<{
    step_index: number;
    target_modality: string;
    sub_query: string;
    entity_seeds: string[];
    priority: number;
    activated: boolean;
    skipped_reason: string | null;
  }>;
  corroborated_claims: CorroboratedClaim[];
  conflicts: CrossModalConflict[];
  cross_modal_links: Array<Record<string, unknown>>;
  modalities_covered: string[];
  missing_requested_modalities: string[];
  abstention_reason: string | null;
  verification_ms: number;
  loaded_neural_models: number;
}

export interface ChatResponse {
  request_id: string;
  generation_run_id: string;
  conversation_id: string;
  knowledge_base_id: string;
  user_message_id: string | null;
  message_id: string | null;
  status: string;
  answer: string;
  provider: string;
  generation_mode: string;
  retrieval_mode: string;
  routed_intent: string | null;
  routed_strategy: string | null;
  routing_confidence: number | null;
  routing_complexity: string | null;
  routing_resource_degraded: boolean;
  routing_decision: RoutingDecisionResponse | null;
  reasoning_mode: string | null;
  verification_status: string | null;
  cross_modal_conflict_count: number;
  modalities_used: string[];
  verification_report: CrossModalVerificationReport | null;
  model: string | null;
  citations: CitationSummary[];
  grounding_status: string;
  external_data_transmitted: boolean;
  external_visual_authorized: boolean;
  visual_evidence_count: number;
  external_image_payload_bytes: number;
  external_structured_authorized: boolean;
  structured_evidence_count: number;
  external_structured_payload_bytes: number;
  analytical_query_run_id: string | null;
  external_audio_transcript_authorized: boolean;
  audio_evidence_count: number;
  external_audio_payload_bytes: number;
  external_video_authorized: boolean;
  video_frame_evidence_count: number;
  video_speech_evidence_count: number;
  video_ocr_evidence_count: number;
  external_video_payload_bytes: number;
  external_transmission_status: string;
  external_attempts_count: number;
  external_retries_count: number;
  token_estimation_method: string | null;
  fallback_reason: string | null;
  usage: Record<string, number | null>;
  timings: Record<string, number | null>;
  warnings: string[];
  abstention_reason: string | null;
}

export interface SseEnvelope {
  event: string;
  request_id: string;
  sequence: number;
  timestamp_utc: string;
  payload: Record<string, unknown>;
}

export interface OcrResultItem {
  id: string;
  visual_asset_id: string | null;
  source_id: string;
  knowledge_base_id: string;
  content_unit_id: string | null;
  content_generation: number;
  page_number: number | null;
  ocr_engine: string;
  ocr_version: string;
  ocr_language: string;
  extracted_text: string;
  mean_confidence: number | null;
  confidence_metadata: Record<string, unknown>;
  word_boxes: Array<Record<string, unknown>>;
  processing_configuration: Record<string, unknown>;
  processing_duration_ms: number;
  status: string;
  created_at: string;
}

export interface VisualAssetItem {
  id: string;
  knowledge_base_id: string;
  source_id: string;
  content_generation: number;
  asset_type: string;
  media_type: string;
  width: number;
  height: number;
  image_hash: string;
  perceptual_hash: string | null;
  page_number: number | null;
  bounding_box: number[] | null;
  coordinate_space: string;
  extraction_method: string;
  processing_status: string;
  derivative_storage_reference: string;
  thumbnail_storage_reference: string | null;
  metadata: Record<string, unknown>;
  ocr_result: OcrResultItem | null;
  created_at: string;
}

export interface StructuredColumnItem {
  id: string | null;
  column_index: number;
  raw_header: string;
  canonical_name: string;
  inferred_type: string;
  nullable: boolean;
  distinct_count: number;
  null_count: number;
  min_value: string | null;
  max_value: string | null;
  mean_value: number | null;
  sum_value: string | null;
  sample_values: unknown[];
  type_confidence: number;
  quality_notes: string[];
}

export interface StructuredTableItem {
  id: string;
  dataset_id: string;
  knowledge_base_id: string;
  source_id: string;
  content_generation: number;
  table_name: string;
  canonical_name: string;
  sheet_name: string | null;
  table_index: number;
  source_page_number: number | null;
  row_count: number;
  column_count: number;
  header_confidence: number;
  title_caption: string | null;
  extraction_method: string;
  processing_status: string;
  structured_index_generation: number;
  columns: StructuredColumnItem[];
  quality_warnings: Array<Record<string, unknown>>;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface StructuredRowItem {
  row_index: number;
  raw_cells: Record<string, string | null>;
  typed_cells: Record<string, unknown>;
}

export interface AnalyticalQueryRun {
  run_id: string;
  table_id: string | null;
  knowledge_base_id: string;
  question: string;
  planner_mode: string;
  validation_status: string;
  execution_status: string;
  query_plan: Record<string, unknown> | null;
  result_rows: Array<Record<string, unknown>>;
  result_summary: Record<string, unknown>;
  cell_citations: Array<Record<string, unknown>>;
  row_count_scanned: number;
  execution_ms: number;
  error_message: string | null;
  plan_version: string | null;
  plan_hash: string | null;
  result_hash: string | null;
  precision_policy: string | null;
  completeness_status: string | null;
  lineage: Record<string, unknown> | null;
  created_at: string;
}

export interface AudioAssetItem {
  id: string;
  knowledge_base_id: string;
  source_id: string;
  content_generation: number;
  media_type: string;
  container_format: string;
  codec: string;
  duration_ms: number;
  sample_rate: number;
  channels: number;
  bitrate: number | null;
  file_size_bytes: number;
  decoder_backend: string;
  processing_status: string;
  language: string | null;
  transcript_id: string | null;
  segment_count: number;
  processing_completeness: string | null;
  warnings: string[];
  created_at: string;
  updated_at: string;
}

export interface AudioSegmentItem {
  id: string;
  audio_asset_id: string;
  transcript_id: string;
  segment_index: number;
  start_ms: number;
  end_ms: number;
  display_range: string;
  original_text: string;
  normalized_text: string;
  language: string | null;
  warnings: string[];
  created_at: string;
}

export interface AudioTranscriptItem {
  id: string;
  audio_asset_id: string;
  source_id: string;
  knowledge_base_id: string;
  content_generation: number;
  model_id: string;
  model_revision: string;
  detected_language: string | null;
  language_probability: number | null;
  full_text: string;
  segment_count: number;
  total_duration_ms: number;
  processed_duration_ms: number;
  processing_completeness: string;
  status: string;
  warnings: string[];
  segments: AudioSegmentItem[];
  total_segments: number;
  offset: number;
  limit: number;
}

export interface VideoAssetItem {
  id: string;
  knowledge_base_id: string;
  source_id: string;
  content_generation: number;
  media_type: string;
  container_format: string;
  codec: string;
  duration_ms: number;
  width: number;
  height: number;
  fps: number;
  rotation_degrees: number;
  has_audio: boolean;
  audio_codec: string | null;
  processing_status: string;
  processing_completeness: string;
  decoded_frame_count: number;
  retained_frame_count: number;
  unique_frame_count: number;
  ocr_evaluated_count: number;
  warnings: string[];
  created_at: string;
  updated_at: string;
}

export interface VideoFrameItem {
  id: string;
  video_asset_id: string;
  frame_index: number;
  timestamp_ms: number;
  display_timestamp: string;
  duration_hint_ms: number | null;
  extraction_reason: string;
  scene_score: number;
  visual_asset_id: string | null;
  is_duplicate: boolean;
  width: number;
  height: number;
  ocr_text_preview: string | null;
  ocr_word_count: number;
  ocr_status: string;
  processing_status: string;
}

export interface GraphStatsResponse {
  knowledge_base_id: string | null;
  entities_count: number;
  relations_count: number;
  mentions_count: number;
  relation_evidence_count: number;
  mentions_by_modality: Record<string, number>;
  entities_by_type: Record<string, number>;
  loaded_neural_models: number;
}

export interface GraphEntityItem {
  id: string;
  knowledge_base_id: string;
  canonical_name: string;
  normalized_key: string;
  entity_type: string;
  aliases: string[];
  mention_count: number;
  first_seen_at: string;
  updated_at: string;
}

export interface GraphEntityListResponse {
  knowledge_base_id: string;
  total: number;
  offset: number;
  limit: number;
  items: GraphEntityItem[];
}

export interface GraphNodeItem {
  entity_id: string;
  canonical_name: string;
  normalized_key: string;
  entity_type: string;
  aliases: string[];
  mention_count: number;
  hop_distance: number;
  is_seed: boolean;
}

export interface GraphEdgeItem {
  relation_id: string;
  source_entity_id: string;
  source_name: string;
  target_entity_id: string;
  target_name: string;
  relation_type: string;
  confidence: number;
  evidence_count: number;
  hop_depth: number;
  supporting_chunk_ids: string[];
  evidence_snippets: string[];
}

export interface GraphPathItem {
  nodes: string[];
  node_ids: string[];
  edges: string[];
  hops: number;
  confidence: number;
  supporting_chunk_ids: string[];
}

export interface GraphNeighborsResponse {
  entity: GraphEntityItem;
  knowledge_base_id: string;
  max_hops: number;
  hops_executed: number;
  truncated_by_budget: boolean;
  traversal_ms: number;
  nodes: GraphNodeItem[];
  edges: GraphEdgeItem[];
  paths: GraphPathItem[];
  loaded_neural_models: number;
}

export interface GraphQueryResponse {
  query: string;
  knowledge_base_id: string;
  seed_entities: GraphNodeItem[];
  nodes: GraphNodeItem[];
  edges: GraphEdgeItem[];
  paths: GraphPathItem[];
  evidences: SemanticSearchHit[];
  hops_executed: number;
  truncated_by_budget: boolean;
  traversal_ms: number;
  loaded_neural_models: number;
  metadata: Record<string, unknown>;
}

export interface ReasoningVerifyResponse {
  query: string;
  knowledge_base_id: string;
  verification_id: string;
  report: CrossModalVerificationReport;
  synthesized_summary: string;
  insufficient_evidence: boolean;
  evidences: Record<string, Record<string, unknown>>;
  loaded_neural_models: number;
}

export interface VectorReconcileResponse {
  healthy: boolean;
  dry_run: boolean;
  collection_name: string;
  qdrant_points_scanned: number;
  sqlite_published_refs: number;
  orphan_qdrant_points_detected: number;
  orphan_sqlite_refs_detected: number;
  missing_in_qdrant_count: number;
  pending_outbox_deletions: number;
  processed_outbox_events: number;
  deleted_qdrant_orphans: number;
  deleted_sqlite_orphans: number;
  repaired_index_states: number;
  visual_consistency: Record<string, unknown> | null;
  lexical_consistency: Record<string, unknown> | null;
  graph_consistency: Record<string, unknown> | null;
  repair_plan: Record<string, unknown>;
  checked_at_utc: string;
}

export interface ExperimentMetric {
  id: string;
  suite_name: string;
  metric_name: string;
  metric_value: number;
  unit: string;
  higher_is_better: boolean;
  threshold: number | null;
  passed: boolean;
}

export interface ExperimentRunSummary {
  id: string;
  run_name: string;
  git_commit_sha: string | null;
  seed: number;
  config_hash: string;
  suites: string[];
  status: string;
  overall_passed: boolean;
  peak_rss_mb: number;
  storage_bytes: number;
  total_duration_ms: number;
  is_baseline: boolean;
  created_at: string;
  completed_at: string | null;
}

export interface ExperimentRunDetail extends ExperimentRunSummary {
  metrics: ExperimentMetric[];
}

export interface ExperimentRunListResponse {
  runs: ExperimentRunSummary[];
  total_returned: number;
}

export interface RegressionDelta {
  suite: string;
  metric_name: string;
  baseline_value: number;
  candidate_value: number;
  delta: number;
  pct_change: number | null;
  unit: string;
  higher_is_better: boolean;
  status: 'REGRESSED' | 'IMPROVED' | 'UNCHANGED';
  reason: string;
}

export interface RegressionComparisonResponse {
  baseline_run_id: string;
  candidate_run_id: string;
  regressed_metrics: RegressionDelta[];
  improved_metrics: RegressionDelta[];
  unchanged_count: number;
  overall_passed: boolean;
}
