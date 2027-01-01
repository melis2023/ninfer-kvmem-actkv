#pragma once

// Declarations of the value types of the in-tree interface. A header that names a type only by
// reference or pointer, or an enum without its enumerators, includes this header instead of
// the defining one, so a change to the definition does not recompile its users.
// ninfer/types.h includes both, which keeps the declarations and the definitions consistent;
// scripts/check-include-boundaries.py checks that every type is declared here.

#include <cstdint>

namespace ninfer {

// ninfer/model_enums.h
enum class EnginePurpose : std::uint8_t;
enum class KvCapacityMode : std::uint8_t;
enum class ProposalHead : std::uint8_t;
enum class SpeculativeBackend : std::uint8_t;
enum class MtpDraftPolicy : std::uint8_t;
enum class VisionResidency : std::uint8_t;
enum class EmbeddingResidency : std::uint8_t;
enum class ExpertResidency : std::uint8_t;
enum class AdaFp8Fallback : std::uint8_t;
enum class ExpertDirect : std::uint8_t;
enum class CudaGraphMode : std::uint8_t;
enum class TensorAttention : std::uint8_t;
enum class ExpertPlacement : std::uint8_t;
enum class TensorParallelTransport : std::uint8_t;
enum class TensorParallelPartials : std::uint8_t;
enum class NgramResidency : std::uint8_t;
enum class NgramIo : std::uint8_t;
enum class PrefillTail : std::uint8_t;
enum class LoopKvCache : std::uint8_t;
enum class LoopCdReference : std::uint8_t;
enum class LoopCdMode : std::uint8_t;
enum class LoopScope : std::uint8_t;
struct LoopDepthOptions;

// ninfer/kv_cache_storage.h
enum class KvCacheStorage : std::uint8_t;

// ninfer/startup.h
enum class StartupPhase : std::uint8_t;
enum class StartupStatus : std::uint8_t;
enum class StartupProgressUnit : std::uint8_t;
struct StartupEvent;
struct StartupObserver;

// ninfer/engine_options.h
struct KvCapacityPolicy;
struct KvHostTier;
struct SpeculativeOptions;
enum class DiagnosticLevel : std::uint8_t;
struct Diagnostic;
struct DiagnosticObserver;
enum class ContextCacheMode : std::uint8_t;
class PrefixCacheSaveControl;
struct HybridPrefixCacheOptions;
struct SlotAutoSaveEvent;
struct SlotAutoSaveOptions;
struct ContextCacheOptions;
struct ContextCostOptions;
struct GraftSource;
struct LoraAdapterSource;
struct ControlVectorSource;
struct ControlVectorLayers;
enum class SuspendSnapshotMemory : std::uint8_t;
enum class SuspendWeightSource : std::uint8_t;
struct ModelSuspendOptions;
struct HybridExpertOptions;
struct NgramTableOptions;
enum class QsaIndexerDtype : std::uint8_t;
struct EngineOptions;

// ninfer/request.h
enum class StrictTools : std::uint8_t;
enum class SamplingMode : std::uint8_t;
struct SamplingPreset;
struct ModelSamplingDefaults;
struct SamplingOverrides;
struct ResolvedSamplingParameters;
enum class OutputChannel : std::uint8_t;
struct StopString;
struct StopPolicy;
enum class ReasoningLoopAction : std::uint8_t;
class AnswerNowSignal;
struct ThinkingControlOptions;
enum class StructuredOutputKind : std::uint8_t;
struct StructuredOutputOptions;
struct ExecutionOptions;
struct OutputOptions;
struct NgramSessionHints;
struct RequestOptions;
enum class MediaKind : std::uint8_t;
enum class ImageResizePolicy : std::uint8_t;
enum class ImageDetail : std::uint8_t;
struct OwnedMedia;
struct ToolCall;
struct GeneratedToolCall;
enum class ToolCallParseFallbackReason : std::uint8_t;
struct ToolCallParseDiagnostics;
enum class ChatRole : std::uint8_t;
enum class MessagePartKind : std::uint8_t;
struct MessagePart;
struct ChatMessage;
enum class ReasoningEffort : std::uint8_t;
enum class PromptContinuationMode : std::uint8_t;
struct LoraScale;
struct PromptOptions;
enum class CacheRetentionHint : std::uint8_t;
enum class PromptCacheMarkerKind : std::uint8_t;
enum class SharedCandidateEvidence : std::uint8_t;
enum class PromptCacheMarkerLocation : std::uint8_t;
struct PromptCacheMarker;
struct ContextCacheHints;
struct PromptInput;
class ContextCacheExhausted;
enum class RequestErrorKind : std::uint8_t;
class RequestError;
struct PromptSummary;
struct PromptPreparationStats;
enum class FinishReason : std::uint8_t;
struct TokenLogprob;
struct BranchResult;
struct OutputDelta;
struct GenerationStart;
struct PromptProgress;
struct GenerationTimingObservation;
class OutputSink;
enum class OutputConsumerMode : std::uint8_t;
struct GenerationObservationOptions;
class CancellationView;
struct PreparationControl;
struct GenerationResult;

// ninfer/observability/execution.h
struct GenerationTimings;
struct GenerationEngineTiming;
struct SpeculativeStats;
struct ThinkingBudgetStats;
struct BadWordsStats;
enum class PrefixReusePath : std::uint8_t;
enum class MaterializationStopReason : std::uint8_t;
enum class MaterializationSearchPhase : std::uint8_t;
struct MaterializationDiagnostics;
struct NgramArchiveStats;

// ninfer/observability/resources.h
struct MediaCacheSummary;
struct ArenaMemorySummary;
struct VisionWorkspaceMemorySummary;
struct DeviceMemorySummary;
struct MemorySummary;
struct RuntimeHostWorkStats;
struct NgramTableStats;
struct ExpertResidencyStats;

// ninfer/observability/snapshot.h
enum class ModelResidency : std::uint8_t;
struct ResidencyTransition;
struct ResidencyStatus;
struct RuntimeStats;
enum class ContextCostPresetSource : std::uint8_t;
struct ContextCostSummary;
struct ModelMetadata;
struct SlotCheckpoint;
struct SlotState;
struct SlotSaveResult;
struct SlotRestoreResult;
class SlotSessionMismatch;
enum class RopeScalingType : std::uint8_t;
struct RopeScalingSummary;
struct LoadSummary;

} // namespace ninfer
