import XCTest
@testable import Qwen4MetalStudio

final class EngineLaunchProgressTests: XCTestCase {
    private let realStartupOutput = """
    [mometal] Warning: Qwen4 does not support these options and ignores them: --sparse-kv-budget (native QSA sparse attention)
    [tile-cache] Active MAP_SHARED cache: 1.14 GiB (363 entries, 1 MTLBuffer)
    [qwen4] Tile288 dense cache ready (1.14 GiB mapped, 363 entries)
    [dflash] Loaded 5-layer DFlash2 drafter (block=8, win=2048, H=2048, Hq=16/2, D=128, rank=256, topk=16) | Q4=154.7 MiB
    [qwen4] DFlash 2 loaded from /Volumes/SamsungSSD/home-models/Qwen4-35B-A3B-DFlash2: 5 layers, block=8, causal=1, top_k=16
    [qwen4] tfc: 12 linear shapes, scratch 241.0/265.2 MiB, specialized in 53 ms
    [dflash] Specialized 26 offline TFC pipelines (H=2048, Hq=16/2, win=2048, causal=1, topk=16) in 6.5 ms
    [qwen4] ANE prefill: 120 packs (f16, 256 rows, sh, out) loaded in 1722 ms
    [mometal] Residency cap reached (16951.3 / 18402.5 MiB); leaving remaining direct-bound weights unpinned
    [qwen4] DFlash 2 draft head: Q4 MMA over 65536 (+33 special) rows
    [mometal] GPU: Apple M2 Pro (Apple8 | ~16 cores | ~200 GB/s | max working set 25.0 GB)
    [mometal] Model: qwen4 | 4-bit affine g64 (mlx), kv8 KV | layers=40 visits=0 | weights=18.16 GB (mmap) | load=17342.1 ms
    [mometal] Tokenizer loaded (248077 tokens) in 0.0 ms (overlapped)
    [mometal] GPU warmup complete in 412.5 ms
    """

    func testCountsOnlyStepsTheConfigurationProduces() {
        var configuration = EngineConfiguration()
        XCTAssertEqual(EngineLaunchProgress.applicableSteps(for: configuration).count, 8)
        configuration.dflashMode = .off
        XCTAssertEqual(EngineLaunchProgress.applicableSteps(for: configuration).count, 6)
        configuration.aneMode = .off
        XCTAssertEqual(EngineLaunchProgress.applicableSteps(for: configuration).count, 5)
    }

    func testRealStartupOutputCompletesEveryStep() {
        let configuration = EngineConfiguration()
        XCTAssertEqual(
            EngineLaunchProgress.completedSteps(in: realStartupOutput, configuration: configuration, after: 0),
            8
        )
    }

    func testPartialOutputStopsAtTheCurrentStep() {
        let configuration = EngineConfiguration()
        let lines = realStartupOutput.split(separator: "\n", omittingEmptySubsequences: false)
        let throughANE = lines.prefix(8).joined(separator: "\n")
        XCTAssertEqual(
            EngineLaunchProgress.completedSteps(in: throughANE, configuration: configuration, after: 0),
            3
        )
        XCTAssertEqual(
            EngineLaunchProgress.completedSteps(
                in: lines.prefix(11).joined(separator: "\n"),
                configuration: configuration,
                after: 3
            ),
            5
        )
    }

    func testMissingMarkerIsPassedOverWhenALaterOneAppears() {
        // A model without the tile cache never prints the first marker.
        var configuration = EngineConfiguration()
        configuration.dflashMode = .off
        let output = "[mometal] GPU: Apple M2 Pro\n[mometal] Model: qwen4\n"
        XCTAssertEqual(
            EngineLaunchProgress.completedSteps(in: output, configuration: configuration, after: 0),
            4
        )
    }

    func testProgressNeverMovesBackwards() {
        let configuration = EngineConfiguration()
        XCTAssertEqual(
            EngineLaunchProgress.completedSteps(in: "[tile-cache]\n", configuration: configuration, after: 5),
            5
        )
    }
}
