import Darwin
import Foundation

/// What a Mac must provide before the engine can run and models can be
/// downloaded. The report is computed once at launch and shown at the top
/// of the page, so a missing prerequisite is visible before the user clicks
/// anything rather than failing later with an obscure error.
enum EnvironmentIssue: Hashable {
    case systemTooOld(current: String)
    case notAppleSilicon
    case engineMissing
    case lowMemory(gigabytes: Int)

    /// Failures block the engine; warnings only concern memory.
    var isBlocking: Bool {
        switch self {
        case .lowMemory: return false
        default: return true
        }
    }
}

struct EnvironmentReport: Equatable {
    static let minimumSystemVersion = OperatingSystemVersion(majorVersion: 15, minorVersion: 0, patchVersion: 0)
    /// The 4-bit model keeps about 21 GB on the GPU while running; below this
    /// much unified memory it is not expected to fit.
    static let recommendedMemoryGigabytes = 24

    let issues: [EnvironmentIssue]

    static let healthy = EnvironmentReport(issues: [])

    static func evaluate(
        systemVersion: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion,
        isAppleSilicon: Bool = StudioHardware.isAppleSilicon,
        enginePath: String? = EngineLocator.discoveredPath()?.path,
        physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory,
        fileManager: FileManager = .default
    ) -> EnvironmentReport {
        var issues: [EnvironmentIssue] = []
        if StudioHardware.isOrdered(systemVersion, before: minimumSystemVersion) {
            issues.append(.systemTooOld(current: StudioHardware.string(from: systemVersion)))
        }
        if !isAppleSilicon {
            issues.append(.notAppleSilicon)
        }
        if let enginePath, !enginePath.isEmpty {
            let url = EngineLocator.expandedURL(enginePath)
            if !fileManager.isExecutableFile(atPath: url.path) {
                issues.append(.engineMissing)
            }
        } else {
            issues.append(.engineMissing)
        }
        let gigabytes = Int(physicalMemory / 1_073_741_824)
        if gigabytes < recommendedMemoryGigabytes {
            issues.append(.lowMemory(gigabytes: gigabytes))
        }
        return EnvironmentReport(issues: issues)
    }

    var blockingIssues: [EnvironmentIssue] { issues.filter(\.isBlocking) }
    var warnings: [EnvironmentIssue] { issues.filter { !$0.isBlocking } }
}

enum StudioHardware {
    static var isAppleSilicon: Bool {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname("hw.optional.arm64", &value, &size, nil, 0) == 0 else { return false }
        return value == 1
    }

    static func isOrdered(_ lhs: OperatingSystemVersion, before rhs: OperatingSystemVersion) -> Bool {
        if lhs.majorVersion != rhs.majorVersion { return lhs.majorVersion < rhs.majorVersion }
        if lhs.minorVersion != rhs.minorVersion { return lhs.minorVersion < rhs.minorVersion }
        return lhs.patchVersion < rhs.patchVersion
    }

    static func string(from version: OperatingSystemVersion) -> String {
        "\(version.majorVersion).\(version.minorVersion)"
    }
}

extension EnvironmentIssue {
    /// Sentence shown in the page notice.
    @MainActor var message: String {
        switch self {
        case .systemTooOld(let current):
            String(format: L("This Mac runs macOS %@. Qwen4 Metal Studio needs macOS 15 or later."), current)
        case .notAppleSilicon:
            L("This Mac has an Intel processor. The engine needs Apple Silicon.")
        case .engineMissing:
            L("The engine executable was not found. Use the packaged app, or build qwen4-metal4 and point QWEN4_METAL_ENGINE at it.")
        case .lowMemory(let gigabytes):
            String(
                format: L("This Mac has %lld GB of memory. The 4-bit model needs about 21 GB of unified memory and may not run here."),
                gigabytes
            )
        }
    }
}

/// Whether the command-line tools Studio drives for model downloads are
/// installed. Downloads are the one prerequisite Studio deliberately leaves
/// to the user, so a missing tool gets instructions, not an error dialog.
enum DownloadToolStatus: Equatable {
    case bothMissing
    case modelScopeMissing
    case huggingFaceMissing
    case ready

    static func evaluate(environment: [String: String] = ProcessInfo.processInfo.environment) -> DownloadToolStatus {
        let hf = (try? ModelDownloadCLILocator.locate(source: .huggingFace, environment: environment)) != nil
        let ms = (try? ModelDownloadCLILocator.locate(source: .modelScope, environment: environment)) != nil
        switch (hf, ms) {
        case (false, false): return .bothMissing
        case (true, false): return .modelScopeMissing
        case (false, true): return .huggingFaceMissing
        case (true, true): return .ready
        }
    }

    /// Install commands for whatever is missing, one per line.
    var installCommands: [String] {
        var commands: [String] = []
        if self == .bothMissing || self == .huggingFaceMissing {
            commands.append("python3 -m pip install --user -U 'huggingface_hub[cli]'")
        }
        if self == .bothMissing || self == .modelScopeMissing {
            commands.append("python3 -m pip install --user -U modelscope")
        }
        return commands
    }
}
