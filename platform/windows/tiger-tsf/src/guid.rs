#[cfg(windows)]
use windows::core::GUID;

pub const LANGID_ZH_CN: u16 = 0x0804;
pub const SERVICE_DISPLAY_NAME: &str = "tiger-mixed-ime";
pub const CLSID_TIGER_TEXT_SERVICE_STR: &str = "{A7C4E910-5B32-4D8A-9F11-7E2C604B3A01}";
pub const GUID_PROFILE_TIGER_ZH_CN_STR: &str = "{A7C4E910-5B32-4D8A-9F11-7E2C604B3A02}";

pub fn layout_or_tip_descriptor() -> String {
    format!("{LANGID_ZH_CN:04x}:{CLSID_TIGER_TEXT_SERVICE_STR}{GUID_PROFILE_TIGER_ZH_CN_STR}")
}

#[cfg(windows)]
pub const CLSID_TIGER_TEXT_SERVICE: GUID =
    GUID::from_u128(0xA7C4E910_5B32_4D8A_9F11_7E2C604B3A01);

#[cfg(windows)]
pub const GUID_PROFILE_TIGER_ZH_CN: GUID =
    GUID::from_u128(0xA7C4E910_5B32_4D8A_9F11_7E2C604B3A02);

#[cfg(windows)]
pub const GUID_UIELEMENT_CANDIDATE_LIST: GUID =
    GUID::from_u128(0xA7C4E910_5B32_4D8A_9F11_7E2C604B3A21);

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
