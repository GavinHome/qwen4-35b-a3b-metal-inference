import Combine
import SwiftUI

enum StudioAppearance: String, CaseIterable, Identifiable {
    case system, light, dark
    var id: Self { self }
    @MainActor var title: String {
        switch self {
        case .system: L("Follow System")
        case .light: L("Light")
        case .dark: L("Dark")
        }
    }
    var resolvedColorScheme: ColorScheme? {
        switch self {
        case .system: nil
        case .light: .light
        case .dark: .dark
        }
    }
    var systemImageName: String {
        switch self {
        case .system: "circle.lefthalf.filled"
        case .light: "sun.max"
        case .dark: "moon"
        }
    }
}

@MainActor
final class AppSettings: ObservableObject {
    static let appearanceKey = "app.appearance"
    static let languageKey = "app.language"

    @Published private(set) var appearance: StudioAppearance
    @Published private(set) var language: StudioLanguage

    private let defaults: UserDefaults

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        appearance = StudioAppearance(rawValue: defaults.string(forKey: Self.appearanceKey) ?? "") ?? .system
        language = StudioLanguage(rawValue: defaults.string(forKey: Self.languageKey) ?? "") ?? .system
        StudioLocalization.shared.refresh(language: language)
    }

    func setAppearance(_ value: StudioAppearance) {
        appearance = value
        defaults.set(value.rawValue, forKey: Self.appearanceKey)
    }

    func setLanguage(_ value: StudioLanguage) {
        language = value
        defaults.set(value.rawValue, forKey: Self.languageKey)
        StudioLocalization.shared.refresh(language: value)
    }
}
