import Foundation

/// One phase of an engine launch, advanced by a marker that the engine
/// prints on its own stderr while starting up. Markers come from the real
/// `qwen4-metal4 serve` output, so the progress reflects what the engine
/// is actually doing instead of a timed animation.
struct EngineLaunchStep: Sendable {
    /// Localization key shown while the engine works on this step.
    let titleKey: String
    /// Text that appears in the engine output once this step is done.
    let completionMarker: String
    /// Whether the launch configuration produces this step at all.
    let applies: @Sendable (EngineConfiguration) -> Bool

    static func always(_: EngineConfiguration) -> Bool { true }
}

enum EngineLaunchProgress {
    static let steps: [EngineLaunchStep] = [
        EngineLaunchStep(titleKey: "Loading tile cache", completionMarker: "[tile-cache]", applies: EngineLaunchStep.always),
        EngineLaunchStep(
            titleKey: "Loading DFlash 2 draft",
            completionMarker: "[qwen4] DFlash 2 loaded from",
            applies: { $0.dflashMode != .off }
        ),
        EngineLaunchStep(
            titleKey: "Preparing ANE prefill",
            completionMarker: "[qwen4] ANE prefill:",
            applies: { $0.aneMode != .off }
        ),
        EngineLaunchStep(
            titleKey: "Building draft head",
            completionMarker: "[qwen4] DFlash 2 draft head",
            applies: { $0.dflashMode != .off }
        ),
        EngineLaunchStep(titleKey: "Detecting GPU", completionMarker: "[mometal] GPU:", applies: EngineLaunchStep.always),
        EngineLaunchStep(titleKey: "Loading model weights", completionMarker: "[mometal] Model:", applies: EngineLaunchStep.always),
        EngineLaunchStep(titleKey: "Loading tokenizer", completionMarker: "[mometal] Tokenizer loaded", applies: EngineLaunchStep.always),
        EngineLaunchStep(titleKey: "Warming up", completionMarker: "[mometal] GPU warmup complete", applies: EngineLaunchStep.always),
    ]

    /// Steps this launch goes through, in order.
    static func applicableSteps(for configuration: EngineConfiguration) -> [EngineLaunchStep] {
        steps.filter { $0.applies(configuration) }
    }

    /// Number of steps already completed after reading `output`. Steps are
    /// ordered, so the position of the last marker seen is the count: a step
    /// whose marker never appears (for example a cache this model does not
    /// use) is passed over as soon as a later marker shows up.
    static func completedSteps(
        in output: String,
        configuration: EngineConfiguration,
        after completed: Int
    ) -> Int {
        let applicable = applicableSteps(for: configuration)
        guard let lastSeen = applicable.lastIndex(where: { output.contains($0.completionMarker) }) else {
            return completed
        }
        return max(completed, lastSeen + 1)
    }
}
