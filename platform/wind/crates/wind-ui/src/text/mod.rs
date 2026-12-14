//! 文本渲染后端
//!
//! 与 Go 版本 `wind_input/internal/ui/text_drawer*.go` 对齐。

pub mod dwrite;
pub mod font_name;

// 按脚本切字体段的纯逻辑（不依赖任何平台 API），已迁入 wind-scene，原路径再导出。
pub use wind_scene::text::script;

// 配置字体名 → 渲染端 family 的判定顺序（纯逻辑，平台能力以闭包注入），同上理由。
pub mod font_resolve;

// macOS：CoreText 真字形后端，提供与 dwrite 同契约的 TextRenderer（dwrite.rs 在
// target_os="macos" 下 re-export 它），让候选窗在 mac 上渲染真实汉字（非 mock 桩）。
#[cfg(target_os = "macos")]
pub mod coretext;

// Linux 外部宿主形态（linux-host）：fontconfig + ttf-parser 的真字形后端，同上由 dwrite.rs
// re-export。不开该 feature 时 Linux 仍是 mock（`mock_text`），开发机测试数值确定。
#[cfg(all(target_os = "linux", feature = "linux-host"))]
pub mod linux;

#[cfg(test)]
mod script_tests {
    use super::script::ScriptClass;

    const FONT_SCRIPT_KEYS: &[&str] = &[
        "latin", "greek", "cyrillic", "cjk", "emoji", "digits", "punct",
    ];

    #[test]
    fn script_class_keys_match_config_registry() {
        let mine: Vec<&str> = ScriptClass::ALL.iter().map(|c| c.key()).collect();
        assert_eq!(mine, FONT_SCRIPT_KEYS);
        for k in FONT_SCRIPT_KEYS {
            assert!(
                ScriptClass::from_key(k).is_some(),
                "注册表键 {k} 解析不出类别"
            );
        }
    }
}
