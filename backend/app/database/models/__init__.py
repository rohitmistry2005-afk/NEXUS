"""SQLAlchemy ORM models for NEXUS."""

from backend.app.database.models.audio_asset import AudioAsset, AudioSegment, AudioTranscript
from backend.app.database.models.chunk import Chunk, ChunkContentUnit
from backend.app.database.models.citation import Citation
from backend.app.database.models.content_unit import ContentUnit
from backend.app.database.models.conversation import Conversation
from backend.app.database.models.embedding_model import (
    EmbeddingModel,
    SourceIndexState,
    VectorReference,
)
from backend.app.database.models.experiment import ExperimentMetric, ExperimentRun
from backend.app.database.models.generation_run import GenerationEvidence, GenerationRun
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.knowledge_graph import (
    KGEntity,
    KGEntityMention,
    KGRelation,
    KGRelationEvidence,
)
from backend.app.database.models.lexical_index import LexicalIndexState
from backend.app.database.models.lifecycle_event import LifecycleEvent
from backend.app.database.models.message import Message
from backend.app.database.models.ocr_result import OCRResult
from backend.app.database.models.reasoning_verification import ReasoningVerificationRecord
from backend.app.database.models.routing_decision import RoutingDecisionRecord
from backend.app.database.models.security_audit import SecurityAuditEvent
from backend.app.database.models.source import Source
from backend.app.database.models.structured_data import (
    AnalyticalQueryRun,
    StructuredColumn,
    StructuredDataset,
    StructuredRow,
    StructuredTable,
)
from backend.app.database.models.video_asset import VideoAsset, VideoFrame
from backend.app.database.models.visual_asset import (
    VisualAsset,
    VisualAssetOccurrence,
    VisualVectorReference,
)

__all__ = [
    "KnowledgeBase",
    "LexicalIndexState",
    "Source",
    "IngestionJob",
    "ContentUnit",
    "Chunk",
    "ChunkContentUnit",
    "LifecycleEvent",
    "EmbeddingModel",
    "SourceIndexState",
    "VectorReference",
    "Conversation",
    "Message",
    "Citation",
    "GenerationRun",
    "GenerationEvidence",
    "VisualAsset",
    "VisualAssetOccurrence",
    "VisualVectorReference",
    "OCRResult",
    "StructuredDataset",
    "StructuredTable",
    "StructuredColumn",
    "StructuredRow",
    "AnalyticalQueryRun",
    "AudioAsset",
    "AudioTranscript",
    "AudioSegment",
    "VideoAsset",
    "VideoFrame",
    "RoutingDecisionRecord",
    "ReasoningVerificationRecord",
    "ExperimentRun",
    "ExperimentMetric",
    "SecurityAuditEvent",
    "KGEntity",
    "KGEntityMention",
    "KGRelation",
    "KGRelationEvidence",
]
