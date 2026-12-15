import XCTest
@testable import Qwen4MetalStudio

@MainActor
final class AppSettingsTests: XCTestCase {
    func testLanguageSwitchTranslatesKnownStrings() {
        StudioLocalization.shared.refresh(language: .chinese)
        XCTAssertEqual(L("Engine"), "引擎")
        XCTAssertNotEqual(L("Engine"), "Engine")
        XCTAssertEqual(L("Some Missing Key"), "Some Missing Key")

        StudioLocalization.shared.refresh(language: .english)
        XCTAssertEqual(L("Engine"), "Engine")
        XCTAssertEqual(L("Some Missing Key"), "Some Missing Key")
    }

    func testAppearanceAndLanguagePersist() {
        let suiteName = "test.appearance"
        UserDefaults().removePersistentDomain(forName: suiteName)

        let settings = AppSettings(defaults: UserDefaults(suiteName: suiteName)!)
        settings.setAppearance(.dark)
        settings.setLanguage(.chinese)

        let reloaded = AppSettings(defaults: UserDefaults(suiteName: suiteName)!)
        XCTAssertEqual(reloaded.appearance, .dark)
        XCTAssertEqual(reloaded.language, .chinese)

        UserDefaults().removePersistentDomain(forName: suiteName)
        StudioLocalization.shared.refresh(language: .english)
    }
}
