import Foundation

enum StudioLanguage: String, CaseIterable, Identifiable {
    case system, english, chinese
    var id: Self { self }
    @MainActor var title: String {
        switch self {
        case .system: L("Follow System")
        case .english: "English"   // native name, never translated
        case .chinese: "中文"       // native name, never translated
        }
    }
}

@MainActor
final class StudioLocalization {
    static let shared = StudioLocalization()
    private(set) var isChinese = false

    func refresh(language: StudioLanguage) {
        switch language {
        case .chinese: isChinese = true
        case .english: isChinese = false
        case .system:
            let preferred = Locale.preferredLanguages.first ?? "en"
            isChinese = preferred.lowercased().hasPrefix("zh")
        }
    }
}

/// Returns the Chinese translation for a user-facing UI string, or the key
/// (which is the English text) when English or unavailable.
@MainActor
func L(_ key: String) -> String {
    guard StudioLocalization.shared.isChinese else { return key }
    return StudioStrings.zh[key] ?? key
}

enum StudioStrings {
    static let zh: [String: String] = [
        // App shell / sidebar
        "Follow System": "跟随系统",
        "Light": "浅色",
        "Dark": "深色",
        "Workspace": "工作区",
        "Engine": "引擎",
        "Model": "模型",
        "Models": "模型",
        "Chat": "对话",
        "Logs": "日志",
        "Settings": "设置",
        "Control local inference": "控制本地推理",
        "Manage weights and drafts": "管理权重与草稿模型",
        "Talk to Qwen4": "与 Qwen4 对话",
        "Inspect runtime output": "查看运行时输出",
        "Tune the launch profile": "调整启动配置",
        "Start Engine": "启动引擎",
        "Stop Engine": "停止引擎",
        "New Chat": "新对话",
        "Engine Settings": "引擎设置",
        "Stopped": "已停止",
        "Starting": "启动中",
        "Running": "运行中",
        "Stopping": "停止中",
        "Needs attention": "需要处理",

        // Dashboard
        "Local inference": "本地推理",
        "Launch, monitor, and control the native qwen4-metal4 server.": "启动、监控并控制原生 qwen4-metal4 服务器。",
        "Refresh": "刷新",
        "The launch profile changed while the engine was running. Restart to apply the new settings.": "引擎运行期间启动配置已更改，重启后生效。",
        "API status": "API 状态",
        "Unavailable": "不可用",
        "Waiting for /health": "等待 /health",
        "Loaded model": "已加载模型",
        "Architecture": "架构",
        "No health payload yet": "暂无健康检查数据",
        "Cached position": "已缓存位置",
        "Tokens already in the KV context": "已位于 KV 上下文中的 token 数",
        "Context capacity": "上下文容量",
        "%lld-bit KV cache": "%lld 位 KV 缓存",
        "Runtime statistics": "运行统计",
        "Decode": "解码",
        "Prefill": "预填充",
        "Draft acceptance": "草稿接受率",
        "Prompt tokens": "提示 token 数",
        "Generated tokens": "生成 token 数",
        "Active requests": "活跃请求数",
        "Start the engine to load runtime statistics.": "启动引擎后即可查看运行统计。",
        "This engine build does not expose /v1/stats.": "当前引擎版本未提供 /v1/stats。",
        "Health, model discovery, and chat remain fully functional.": "健康检查、模型发现与对话功能不受影响。",
        "Memory & process": "内存与进程",
        "Peak RSS": "峰值 RSS",
        "Phys footprint": "物理内存占用",
        "GPU allocated": "GPU 已分配",
        "KV cache": "KV 缓存",
        "Mapped weights": "已映射权重",
        "Uptime": "运行时长",
        "Launch profile": "启动配置",
        "%lld-bit KV": "%lld 位 KV",
        "DFlash off": "DFlash 已关闭",
        "GPU only": "仅 GPU",
        "ANE auto": "ANE 自动",
        "Bind address": "绑定地址",
        "Strict math": "严格数学",
        "Enabled": "已启用",
        "Disabled": "已禁用",
        "Manage Models": "管理模型",
        "View Logs": "查看日志",
        "Restart": "重启",
        "Stop": "停止",
        "OpenAI-compatible API at %@": "OpenAI 兼容 API：%@",
        "Last run": "上次运行",
        "Last run at %@": "上次运行于 %@",
        "From the last engine run": "来自上次引擎运行",
        "Showing statistics from the last engine run at %@.": "显示上次引擎运行（%@）的统计数据。",

        // Models
        "Local library": "本地模型库",
        "Download": "下载",
        "Rescan": "重新扫描",
        "%lld discovered": "已发现 %lld 个",
        "%lld ready": "%lld 个就绪",
        "Scanning local models": "正在扫描本地模型",
        "Reading config.json files and validating safetensors shards.": "正在读取 config.json 并校验 safetensors 分片。",
        "No models found": "未找到模型",
        "Choose Folder in Finder": "在 Finder 中选择文件夹",
        "Permanently delete local model files?": "确定永久删除本地模型文件？",
        "Delete %@": "删除 %@",
        "Cancel": "取消",
        "This permanently removes %@ of local model files from %@. This cannot be undone.": "将从 %@ 永久移除 %@ 的本地模型文件。此操作无法撤销。",
        "Reveal in Finder": "在 Finder 中显示",
        "Copy Path": "拷贝路径",
        "Delete Model Files…": "删除模型文件…",
        "Use Model": "使用模型",
        "Use Draft": "使用草稿",
        "%@ is now the main model. Its remembered settings were applied.": "%@ 已成为主模型，其记忆的设置已应用。",
        "Open Engine": "打开引擎",
        "Selected through Settings": "通过设置页选择",
        "Repair the files to use this model": "请先修复文件再使用该模型",
        "%lld safetensors shard": "%lld 个 safetensors 分片",
        "%lld safetensors shards": "%lld 个 safetensors 分片",
        "Other": "其他",

        // Model completeness
        "Ready": "就绪",
        "Missing weights": "缺少权重",
        "Empty weights": "权重为空",
        "Missing shards": "缺少分片",
        "Invalid config": "配置无效",
        "Invalid index": "索引无效",
        "Incomplete download": "下载未完成",
        "Config and safetensors weights are present.": "配置与 safetensors 权重齐备。",
        "No .safetensors files were found in this folder.": "该文件夹中未找到 .safetensors 文件。",
        "At least one safetensors file has zero bytes.": "至少有一个 safetensors 文件为 0 字节。",
        "Missing %lld indexed shard.": "缺少 %lld 个索引分片。",
        "Missing %lld indexed shards.": "缺少 %lld 个索引分片。",
        "config.json could not be parsed.": "config.json 无法解析。",
        "model.safetensors.index.json could not be parsed.": "model.safetensors.index.json 无法解析。",
        "Hugging Face left an .incomplete marker in this folder.": "该文件夹中存在 Hugging Face 遗留的 .incomplete 标记。",

        // Chat
        "OpenAI compatible": "OpenAI 兼容",
        "A native streaming workspace for the local Qwen4 server.": "本地 Qwen4 服务器的原生流式对话工作区。",
        "The local API is not reachable. Start the engine or check the configured port.": "本地 API 无法连接，请启动引擎或检查所配置的端口。",
        "Start a local conversation": "开始本地对话",
        "Messages stream directly from qwen4-metal4. No cloud service or third-party client is involved.": "消息直接从 qwen4-metal4 流式返回，不涉及任何云服务或第三方客户端。",
        "SSE streaming": "SSE 流式传输",
        "Loopback only": "仅本地回环",
        "Reasoning": "思考过程",
        "Waiting for the first token…": "等待首个 token…",
        "Message Qwen4…": "向 Qwen4 发送消息…",
        "Stop streaming": "停止流式输出",
        "Send (Command-Return)": "发送（Command-Return）",

        // Logs
        "Runtime output": "运行时输出",
        "Incrementally captured stdout and stderr, bounded to the most recent 10,000 lines.": "增量捕获 stdout 与 stderr，最多保留最近 10,000 行。",
        "Clear": "清空",
        "Export…": "导出…",
        "Filter messages": "筛选消息",
        "Level": "级别",
        "All levels": "全部级别",
        "Debug": "调试",
        "Info": "信息",
        "Success": "成功",
        "Warnings": "警告",
        "Errors": "错误",
        "Follow": "跟随",
        "No matching log lines": "没有匹配的日志行",
        "Engine and Studio events will appear here.": "引擎与 Studio 事件将显示在这里。",
        "Try a different search term or log level.": "请尝试其他搜索词或日志级别。",
        "Export Studio Logs": "导出 Studio 日志",

        // Download sheet
        "Source": "来源",
        "Download from": "下载自",
        "namespace/model": "命名空间/模型",
        "Local folder name": "本地文件夹名称",
        "Kind": "类型",
        "Main model": "主模型",
        "Draft": "草稿",
        "Authentication": "认证",
        "Hugging Face token (optional)": "Hugging Face token（可选）",
        "The token is passed only through HF_TOKEN for this download and is never saved or logged.": "该 token 仅通过 HF_TOKEN 传递给本次下载，不会被保存或记录。",
        "Command line tools": "命令行工具",
        "Hugging Face uses `hf download`; ModelScope uses `modelscope download`. Studio searches PATH, explicit CLI path environment variables, ~/.local/bin, ~/bin, Homebrew, and conda locations. Install with: python3 -m pip install --user -U 'huggingface_hub[cli]'  or  python3 -m pip install --user -U modelscope": "Hugging Face 使用 `hf download`；ModelScope 使用 `modelscope download`。Studio 会在 PATH、显式 CLI 路径环境变量、~/.local/bin、~/bin、Homebrew 以及 conda 环境中搜索。安装方式：python3 -m pip install --user -U 'huggingface_hub[cli]' 或 python3 -m pip install --user -U modelscope。",
        "Done": "完成",
        "Start Download": "开始下载",
        "DOWNLOAD MODEL": "下载模型",
        "Add to your local library": "添加到本地模型库",
        "Download directly into the resolved models directory used by Studio.": "直接下载到 Studio 所使用的模型目录中。",
        "Open Folder": "打开文件夹",
        "Use Model becomes available after the downloaded files are recognized as a ready model of the selected kind.": "当下载的文件被识别为所选类型的就绪模型后，“使用模型”才可用。",

        // Settings
        "App preferences": "应用偏好",
        "Appearance, language, and the engine launch profile.": "外观、语言与引擎启动配置。",
        "General": "通用",
        "Appearance": "外观",
        "Models folder": "模型文件夹",
        "No model selected": "未选择模型",
        "Coding Agents": "编码工具",
        "Launch with the local model": "使用本地模型启动",
        "Start the engine first.": "请先启动引擎。",
        "Not installed": "未安装",
        "Install guide": "安装指引",
        "Install %@": "安装 %@",
        "%@ is not installed. Install it, then relaunch Studio.": "尚未安装 %@。安装后重新打开 Studio。",
        "No install command is listed here; see the project's website.": "这里没有列出安装命令，请查看项目网站。",
        "Open Website": "打开网站",
        "Studio cannot launch %@ yet.": "Studio 暂不支持启动 %@。",
        "Copy": "拷贝",
        "OK": "好",
        "This Mac runs macOS %@. Qwen4 Metal Studio needs macOS 15 or later.": "这台 Mac 运行的是 macOS %@。Qwen4 Metal Studio 需要 macOS 15 或更高版本。",
        "This Mac has an Intel processor. The engine needs Apple Silicon.": "这台 Mac 使用 Intel 处理器。引擎需要 Apple Silicon 芯片。",
        "The engine executable was not found. Use the packaged app, or build qwen4-metal4 and point QWEN4_METAL_ENGINE at it.": "找不到引擎可执行文件。请使用打包好的应用，或自行编译 qwen4-metal4 后通过环境变量 QWEN4_METAL_ENGINE 指定路径。",
        "This Mac has %lld GB of memory. The 4-bit model needs about 21 GB of unified memory and may not run here.": "这台 Mac 的内存是 %lld GB。4-bit 模型运行时约占 21 GB 统一内存，在这台机器上可能无法运行。",
        "Model downloads need the Hugging Face or ModelScope command-line tool. Install one of them, then relaunch Studio:": "下载模型需要 Hugging Face 或 ModelScope 的命令行工具。安装其中任意一个后重新打开 Studio：",
        "The selected model is not in the Models folder; selection cleared.": "所选模型不在当前模型文件夹中，已清除选择。",
        "Scanned for local models; new downloads are saved here.": "在此扫描本地模型，新下载的模型也保存到这里。",
        "Change…": "更改…",
        "Choose a Models Folder": "选择模型文件夹",
        "Models folder set to %@.": "模型文件夹已设置为 %@。",
        "Loading tile cache": "加载 Tile 缓存",
        "Loading DFlash 2 draft": "加载 DFlash 2 草稿模型",
        "Preparing ANE prefill": "准备 ANE prefill",
        "Building draft head": "构建草稿头",
        "Detecting GPU": "检测 GPU",
        "Loading model weights": "加载模型权重",
        "Loading tokenizer": "加载分词器",
        "Warming up": "预热",
        "%lld of %lld steps": "%lld / %lld 步",
        "Starting %@" : "正在启动 %@",
        "The first start of a model prepares the GPU and can take a while. Other controls are unavailable until the engine is ready.": "模型首次启动需要准备 GPU，可能需要一段时间。引擎就绪前其他操作暂不可用。",
        "Engine is getting ready.": "引擎正在准备中。",
        "Language": "语言",
        "Appearance and language apply immediately.": "外观与语言设置立即生效。",
        "Restart the engine to apply the updated launch profile.": "请重启引擎以应用更新后的启动配置。",
        "Engine executable": "引擎可执行文件",
        "Discovered automatically. Set the QWEN4_METAL_ENGINE environment variable to override the search order.": "引擎路径自动发现。设置 QWEN4_METAL_ENGINE 环境变量可覆盖搜索顺序。",
        "Generate a random API key": "生成随机 API 密钥",
        "API port": "API 端口",
        "Port": "端口",
        "API key": "API 密钥",
        "Optional": "可选",
        "CORS origin": "CORS 来源",
        "Optional, e.g. *": "可选，例如 *",
        "Keep engine warm": "保持引擎常驻",
        "Engine system": "引擎系统",
        "The server binds to 127.0.0.1 only. The API key is stored in Keychain and excluded from the launch profile.": "服务器仅绑定 127.0.0.1。API 密钥保存在钥匙串中，不会写入启动配置。",
        "Model folder": "模型文件夹",
        "Model name": "模型名称",
        "Defaults to folder name": "默认使用文件夹名称",
        "Preset": "预设",
        "Apply Preset": "应用预设",
        "Context length": "上下文长度",
        "KV precision": "KV 精度",
        "Sparse KV budget": "稀疏 KV 预算",
        "Exact dense": "精确稠密",
        "These model settings are remembered per model folder and reapplied automatically when you select it in Models.": "这些模型设置会按模型文件夹分别记忆，并在“模型”页选择该模型时自动重新应用。",
        "Balanced": "均衡",
        "Long context": "长上下文",
        "Precision": "精度优先",
        "DFlash 2, ANE auto, KV8": "DFlash 2、ANE 自动、KV8",
        "128K context with KV4": "128K 上下文（KV4）",
        "Disable ANE prefill": "禁用 ANE 预填充",
        "KV16 and strict math": "KV16 与严格数学",
        "Speculative decoding": "投机解码",
        "Draft folder": "草稿文件夹",
        "MTP folder": "MTP 文件夹",
        "MTP depth": "MTP 深度",
        "Auto": "自动",
        "Off": "关闭",
        "Custom folder": "自定义文件夹",
        "Loop adapter": "循环适配器",
        "Loop adapter folder": "循环适配器文件夹",
        "Loop depth": "循环深度",
        "Adapter default": "适配器默认值",
        "Prompt-lookup drafting (PLD)": "提示查找草稿（PLD）",
        "Neural Engine": "神经网络引擎",
        "ANE prefill": "ANE 预填充",
        "ANE models folder": "ANE 模型文件夹",
        "ANE tag": "ANE 标签",
        "ANE single-copy share": "ANE 单拷贝共享",
        "Disk prefix cache": "磁盘前缀缓存",
        "Cache folder": "缓存文件夹",
        "Max disk cache": "磁盘缓存上限",
        "Unlimited": "无限制",
        "Min cache tokens": "最少缓存 token 数",
        "Leave the cache folder empty to keep the prefix cache memory-only.": "将缓存文件夹留空可使前缀缓存仅存于内存。",
        "Storage": "存储",
        "Defaults suite": "Defaults 套件",
        "Models directory": "模型目录",
        "Log capacity": "日志容量",
        "lines": "行",
        "Restore Defaults": "恢复默认设置",
        "Choose…": "选择…",
        "Choose a Model Folder": "选择模型文件夹",
        "Choose qwen4-metal4": "选择 qwen4-metal4",

        // Single page (v6/v7)
        "Models on This Mac": "本机上的模型",
        "%lld available": "%lld 个可用",
        "No models on this Mac": "本机还没有模型",
        "Download a Qwen4 checkpoint into %@, or pick one of the suggestions below.": "将 Qwen4 检查点下载到 %@，或选择下方的推荐模型。",
        "Available to Download": "可下载的模型",
        "Download Another Model…": "下载其他模型…",
        "Open in Finder…": "在 Finder 中打开…",
        "Engine Options": "引擎选项",
        "Advanced": "高级",
        "KV grows lazily from 4096 tokens": "KV 缓存从 4096 token 起按需增长",
        "KV cache precision": "KV 缓存精度",
        "(default)": "（默认）",
        "DFlash 2 speculative decoding": "DFlash 2 投机解码",
        "5-layer drafter · block=8 · top-k 16": "5 层草稿模型 · block=8 · top-k 16",
        "CoreML input projections · f16 packs": "CoreML 输入投影 · f16 权重包",
        "MTLMathModeSafe · lossless DFlash 2 on M1–M4": "MTLMathModeSafe · M1–M4 上 DFlash 2 无损",
        "Quest sparse KV": "Quest 稀疏 KV",
        "Suffix cache folder": "后缀缓存文件夹",
        "Leave empty to keep the prefix cache memory-only.": "留空则前缀缓存仅存于内存。",
        "Follow tail": "跟随末尾",
        "Export": "导出",
        "%lld lines": "%lld 行",
        "Accept": "接受率",
        "Downloading": "下载中",
        "Downloading… %lld%%": "下载中… %lld%%",
        "Running · PID %lld": "运行中 · PID %lld",
        "Port %lld": "端口 %lld",
        "Uptime %@": "运行时长 %@",
        "Not running": "未运行",
        "Copy Base URL": "拷贝 Base URL",
        "Copied": "已拷贝",
    ]
}

@MainActor
extension ModelCompleteness {
    /// Localized display title for the completeness state.
    var localizedTitle: String {
        L(title)
    }

    /// Localized detail text; the shard-count case is rebuilt with a format
    /// key so the number stays interpolated in both languages.
    var localizedDetail: String {
        switch self {
        case .ready:
            L("Config and safetensors weights are present.")
        case .missingWeights:
            L("No .safetensors files were found in this folder.")
        case .emptyWeights:
            L("At least one safetensors file has zero bytes.")
        case .missingShards(let names):
            names.count == 1
                ? String(format: L("Missing %lld indexed shard."), names.count)
                : String(format: L("Missing %lld indexed shards."), names.count)
        case .invalidConfig:
            L("config.json could not be parsed.")
        case .invalidIndex:
            L("model.safetensors.index.json could not be parsed.")
        case .incompleteDownload:
            L("Hugging Face left an .incomplete marker in this folder.")
        }
    }
}
