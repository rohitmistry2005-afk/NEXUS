# NEXUS Phase 5.1 — RAG Reliability & Privacy Hardening Report

## 1. Summary of Resolved Weaknesses

No new pretrained models or external binaries were introduced during Phase 5.1. All changes strengthen reliability, privacy accuracy, context budgeting, and lifecycle consistency over the Phase 5 stack (`0006_rag_reliability_hardening`).

| Hardening Area | Original Behavior | Implemented Fix | Modified Files |
|---|---|---|---|
| **Strict Context Budgets** | `if prompt_evidences and ...` & `if selected and ...` allowed `E1` to exceed token/char budgets; schema overhead was underestimated (`64` tok) | Unconditional check on **all** evidence passages including `E1`; reserved `96`-token schema + `24`-token/item metadata overhead; raises `ContextBudgetExceededError` when zero fit; reports `token_estimation_method="char_div_4_approx"` separately from provider SDK tokens | [context_builder.py](file:///c:/Projects/NEXUS/backend/app/reasoning/context_builder.py), [evidence_selector.py](file:///c:/Projects/NEXUS/backend/app/reasoning/evidence_selector.py) |
| **Pre-Publication Evidence Revalidation** | `GenerationManager` persisted `Message` and `Citation` after external generation without re-checking whether source/chunk changed mid-flight | Added `_revalidate_published_evidences()` inside the final atomic write transaction checking KB active status, `Source` deletion state, `content_generation`, `Chunk` existence/hash, and `PUBLISHED` `VectorReference`; refuses publication (`404 EVIDENCE_UNAVAILABLE`) on race | [generation_manager.py](file:///c:/Projects/NEXUS/backend/app/services/generation_manager.py) |
| **Truthful Transmission Auditing** | Local fallback after an external failure set `external_data_transmitted=False`, masking outbound attempts/timeouts | Added `TransmissionStatus` (`NOT_AUTHORIZED`, `AUTHORIZED_NOT_ATTEMPTED`, `ATTEMPTED`, `PROVIDER_RESPONSE_RECEIVED`, `TRANSMISSION_UNKNOWN`, `FAILED_BEFORE_TRANSMISSION`), cumulative `provider_attempts_count`, `provider_retries_count`, and `transmitted_evidence_count` persisted via `0006` even on fallback/failure | [privacy.py](file:///c:/Projects/NEXUS/backend/app/core/privacy.py), [rag_engine.py](file:///c:/Projects/NEXUS/backend/app/reasoning/rag_engine.py), [generation_run.py](file:///c:/Projects/NEXUS/backend/app/database/models/generation_run.py), [0006_rag_reliability_hardening.py](file:///c:/Projects/NEXUS/backend/migrations/versions/0006_rag_reliability_hardening.py) |
| **Quota-Safe Retries** | `GeminiGenerationProvider._reserve_rate_slot()` ran once before retries, allowing retries to bypass RPM/RPD caps | Moved `_reserve_rate_slot()` inside the retry loop before every dispatch attempt; propagates exact `attempts_made` & `retries_made` across both primary and repair attempts | [gemini_provider.py](file:///c:/Projects/NEXUS/backend/app/providers/gemini_provider.py), [contracts.py](file:///c:/Projects/NEXUS/backend/app/providers/contracts.py) |
| **Grounding & Sentence Coverage** | Uncited factual sentences inside multi-sentence answers could receive `STRUCTURALLY_VALID` | Enforces sentence-level `[En]` presence on synthesized prose (preserving block prefix `[En] (source)` for extractive chunks), downgrading uncited prose sentences to `PARTIALLY_SUPPORTED` | [grounding_validator.py](file:///c:/Projects/NEXUS/backend/app/reasoning/grounding_validator.py), [local_extractive_provider.py](file:///c:/Projects/NEXUS/backend/app/providers/local_extractive_provider.py) |
| **Extractive Compatibility & Abstention** | `2/10` out-of-domain queries containing shared terms (`"NEXUS"`, `"Phase 6"`) falsely passed at `0.35` cosine | Added distinctive content-term & numeric compatibility gating inside `EvidenceSelector` for moderate-similarity (`<0.52`) candidates and removed uncited header prose in `LocalExtractiveProvider` | [evidence_selector.py](file:///c:/Projects/NEXUS/backend/app/reasoning/evidence_selector.py), [local_extractive_provider.py](file:///c:/Projects/NEXUS/backend/app/providers/local_extractive_provider.py) |
| **Late Cancellation Integrity** | Cooperative cancellation could race final persistence if triggered after generation returned | Enforces `_check_cancelled()` at every pipeline boundary and checks `cancel_ev` + run status inside the final DB commit transaction before publishing | [rag_engine.py](file:///c:/Projects/NEXUS/backend/app/reasoning/rag_engine.py), [generation_manager.py](file:///c:/Projects/NEXUS/backend/app/services/generation_manager.py), [streaming.py](file:///c:/Projects/NEXUS/backend/app/reasoning/streaming.py) |

## 2. Before-and-After Evaluation (`scripts/evaluate_rag.py`)

Evaluated across `28` local documents (`24` primary + `4` secondary) and `42` total queries (`18` primary answerable, `10` primary unanswerable, `4` adversarial prompt-injection, plus a **fresh 10-query held-out split** of `5` unseen answerable + `5` unseen unanswerable queries):

| Metric | Before Phase 5.1 | After Phase 5.1 (Primary) | Held-Out Split (Unseen) |
|---|---:|---:|---:|
| Recall@5 | `1.0000` | `1.0000` | `1.0000` |
| MRR | `1.0000` | `1.0000` | — |
| Citation Validity Rate | `1.0000` | `1.0000` | — |
| Citation Coverage (sentence-level) | `0.6019` | `1.0000` | `1.0000` |
| Answer Token F1 | `0.4250` | `0.6211` | — |
| Answer Keyword Recall | `1.0000` | `1.0000` | `1.0000` |
| Abstention Precision | `1.0000` | `1.0000` | `1.0000` |
| Abstention Recall | `0.8000` (`8/10`) | `1.0000` (`10/10`) | `1.0000` (`5/5`) |
| Cross-KB Leakage / Injections Contained | `0` / `4/4` | `0` / `4/4` | `0` false abstentions |

## 3. Known Remaining Limitations

- Structural grounding cannot prove semantic entailment over paraphrased LLM outputs without NLI (scheduled for Phase 13).
- Compatibility gating assumes non-deictic technical queries share at least one distinctive keyword with moderate-similarity (`<0.52`) candidates; pure cross-terminology synonym queries with cosine `<0.52` may require higher-ranking embeddings or future hybrid reranking (Phase 10).
- Local cancellation signals stop NEXUS immediately, but already-dispatched remote Google API HTTP requests cannot be guaranteed to halt remotely before server completion.
