//! Stable GUIDs and language profile metadata for `tiger-mixed-ime` on Windows TSF.

#[cfg(windows)]
use windows::core::GUID;

/// Primary language ID: Simplified Chinese (`zh-CN`, `0x0804`).
pub const LANGID_ZH_CN: u16 = 0x0804;

/// Human-readable description shown in Windows Language Bar & Settings.
pub const SERVICE_DISPLAY_NAME: &str = "tiger-mixed-ime";

/// Braced string form of `CLSID_TIGER_TEXT_SERVICE` for COM registry registration.
pub const CLSID_TIGER_TEXT_SERVICE_STR: &str = "{A7C4E910-5B32-4D8A-9F11-7E2C604B3A01}";

/// Braced string form of `GUID_PROFILE_TIGER_ZH_CN`.
pub const GUID_PROFILE_TIGER_ZH_CN_STR: &str = "{A7C4E910-5B32-4D8A-9F11-7E2C604B3A02}";

/// `InstallLayoutOrTip` descriptor (`<LangID>:{CLSID}{GUID_PROFILE}`) for `input.dll`.
pub fn layout_or_tip_descriptor() -> String {
    format!(
        "{LANGID_ZH_CN:04x}:{CLSID_TIGER_TEXT_SERVICE_STR}{GUID_PROFILE_TIGER_ZH_CN_STR}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_or_tip_descriptor_has_expected_tsf_format() {
        assert_eq!(
            layout_or_tip_descriptor(),
            "0804:{A7C4E910-5B32-4D8A-9F11-7E2C604B3A01}{A7C4E910-5B32-4D8A-9F11-7E2C604B3A02}"
        );
    }
}

/// COM CLSID for `TigerTextService`.
#[cfg(windows)]
pub const CLSID_TIGER_TEXT_SERVICE: GUID =
    GUID::from_u128(0xA7C4E910_5B32_4D8A_9F11_7E2C604B3A01);

/// TSF Language Profile GUID (`zh-CN`, `0x0804`).
#[cfg(windows)]
pub const GUID_PROFILE_TIGER_ZH_CN: GUID =
    GUID::from_u128(0xA7C4E910_5B32_4D8A_9F11_7E2C604B3A02);

/// Display attribute GUID: active (unfrozen) Chinese composition span.
#[cfg(windows)]
pub const GUID_DISPLAY_ATTR_INPUT: GUID =
    GUID::from_u128(0xA7C4E910_5B32_4D8A_9F11_7E2C604B3A11);

/// Display attribute GUID: Chime-frozen prefix span.
#[cfg(windows)]
pub const GUID_DISPLAY_ATTR_FROZEN: GUID =
    GUID::from_u128(0xA7C4E910_5B32_4D8A_9F11_7E2C604B3A12);

/// Display attribute GUID: inline English span (`en_auto`, `en_cap`, `en_verbatim`).
#[cfg(windows)]
pub const GUID_DISPLAY_ATTR_ENGLISH: GUID =
    GUID::from_u128(0xA7C4E910_5B32_4D8A_9F11_7E2C604B3A13);

/// Display attribute GUID: backtick Pinyin reverse-lookup span.
#[cfg(windows)]
pub const GUID_DISPLAY_ATTR_LOOKUP: GUID =
    GUID::from_u128(0xA7C4E910_5B32_4D8A_9F11_7E2C604B3A14);

/// TSF UIElement GUID for `TigerCandidateListUIElement` (`ITfUIElement::GetGUID`).
#[cfg(windows)]
pub const GUID_UIELEMENT_CANDIDATE_LIST: GUID =
    GUID::from_u128(0xA7C4E910_5B32_4D8A_9F11_7E2C604B3A21);
