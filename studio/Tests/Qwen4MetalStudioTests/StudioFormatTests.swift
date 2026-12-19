import XCTest
@testable import Qwen4MetalStudio

final class StudioFormatTests: XCTestCase {
    func testDurationBelowOneSecondUsesMilliseconds() {
        XCTAssertEqual(StudioFormat.duration(milliseconds: 0), "0 ms")
        XCTAssertEqual(StudioFormat.duration(milliseconds: 312.4), "312 ms")
        XCTAssertEqual(StudioFormat.duration(milliseconds: 999.4), "999 ms")
    }

    func testDurationBelowOneMinuteUsesSeconds() {
        XCTAssertEqual(StudioFormat.duration(milliseconds: 999.6), "1.0 s")
        XCTAssertEqual(StudioFormat.duration(milliseconds: 1_234), "1.2 s")
        XCTAssertEqual(StudioFormat.duration(milliseconds: 59_900), "59.9 s")
    }

    func testDurationFromOneMinuteUsesMinutes() {
        XCTAssertEqual(StudioFormat.duration(milliseconds: 60_000), "1.0 min")
        XCTAssertEqual(StudioFormat.duration(milliseconds: 93_000), "1.6 min")
    }
}
