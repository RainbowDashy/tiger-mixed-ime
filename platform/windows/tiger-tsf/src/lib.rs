//! Pure-Rust Windows Text Services Framework (TSF) COM DLL for `tiger-mixed-ime`.

pub mod client;
pub mod guid;
pub mod key_map;

#[cfg(windows)]
pub mod tsf;
#[cfg(windows)]
pub mod ui_element;

#[cfg(windows)]
mod com_dll {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};

    use windows::core::{implement, s, w, IUnknown, Interface, Result, GUID, HRESULT, PCWSTR};
    use windows::Win32::Foundation::{
        BOOL, CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_FAIL, E_INVALIDARG, FreeLibrary,
        HMODULE, S_FALSE, S_OK, TRUE,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, IClassFactory, IClassFactory_Impl,
        CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED,
    };
    use windows::Win32::System::LibraryLoader::{GetModuleFileNameW, GetProcAddress, LoadLibraryW};
    use windows::Win32::System::Registry::{
        RegCloseKey, RegCreateKeyExW, RegDeleteTreeW, RegSetValueExW, HKEY, HKEY_CURRENT_USER,
        HKEY_LOCAL_MACHINE, KEY_WRITE, REG_OPTION_NON_VOLATILE, REG_SZ,
    };
    use windows::Win32::System::SystemServices::DLL_PROCESS_ATTACH;
    use windows::Win32::UI::TextServices::{
        CLSID_TF_CategoryMgr, CLSID_TF_InputProcessorProfiles, GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
        GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT, GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
        GUID_TFCAT_TIPCAP_UIELEMENTENABLED, GUID_TFCAT_TIP_KEYBOARD, ITfCategoryMgr,
        ITfInputProcessorProfileMgr,
    };

    use crate::guid::{
        layout_or_tip_descriptor, CLSID_TIGER_TEXT_SERVICE, CLSID_TIGER_TEXT_SERVICE_STR,
        GUID_PROFILE_TIGER_ZH_CN, LANGID_ZH_CN, SERVICE_DISPLAY_NAME,
    };
    use crate::tsf::TigerTextService;

    static DLL_INSTANCE: AtomicIsize = AtomicIsize::new(0);
    static SERVER_LOCKS: AtomicUsize = AtomicUsize::new(0);

    const TSF_CATEGORIES: &[GUID] = &[
        GUID_TFCAT_TIP_KEYBOARD,
        GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
        GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
        GUID_TFCAT_TIPCAP_UIELEMENTENABLED,
        GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
    ];

    /// Standard DLL entry point capturing our `HMODULE` for `DllRegisterServer`.
    #[no_mangle]
    pub extern "system" fn DllMain(
        hinst_dll: HMODULE,
        fdw_reason: u32,
        _lpv_reserved: *mut c_void,
    ) -> BOOL {
        if fdw_reason == DLL_PROCESS_ATTACH {
            DLL_INSTANCE.store(hinst_dll.0 as isize, Ordering::SeqCst);
        }
        TRUE
    }

    #[implement(IClassFactory)]
    struct TigerClassFactory;

    impl IClassFactory_Impl for TigerClassFactory_Impl {
        fn CreateInstance(
            &self,
            punkouter: Option<&IUnknown>,
            riid: *const GUID,
            ppvobject: *mut *mut c_void,
        ) -> Result<()> {
            if ppvobject.is_null() || riid.is_null() {
                return Err(E_INVALIDARG.into());
            }
            unsafe {
                *ppvobject = std::ptr::null_mut();
            }
            if punkouter.is_some() {
                return Err(CLASS_E_NOAGGREGATION.into());
            }

            let service: IUnknown = TigerTextService::new().into();
            unsafe { service.query(riid, ppvobject).ok() }
        }

        fn LockServer(&self, flock: BOOL) -> Result<()> {
            if flock.as_bool() {
                SERVER_LOCKS.fetch_add(1, Ordering::SeqCst);
            } else {
                SERVER_LOCKS.fetch_sub(1, Ordering::SeqCst);
            }
            Ok(())
        }
    }

    /// Standard COM export returning `IClassFactory` for `CLSID_TIGER_TEXT_SERVICE`.
    #[no_mangle]
    pub unsafe extern "system" fn DllGetClassObject(
        rclsid: *const GUID,
        riid: *const GUID,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if rclsid.is_null() || riid.is_null() || ppv.is_null() {
            return E_INVALIDARG;
        }
        *ppv = std::ptr::null_mut();
        if *rclsid != CLSID_TIGER_TEXT_SERVICE {
            return CLASS_E_CLASSNOTAVAILABLE;
        }
        let factory: IUnknown = TigerClassFactory.into();
        factory.query(riid, ppv)
    }

    /// Standard COM export allowing Windows to unload the DLL when unused.
    #[no_mangle]
    pub extern "system" fn DllCanUnloadNow() -> HRESULT {
        if SERVER_LOCKS.load(Ordering::SeqCst) == 0 {
            S_OK
        } else {
            S_FALSE
        }
    }

    /// Register COM CLSID (`HKLM` with `HKCU` fallback) + TSF Profile & Categories.
    #[no_mangle]
    pub unsafe extern "system" fn DllRegisterServer() -> HRESULT {
        let Some(dll_path) = current_dll_path() else {
            return E_FAIL;
        };

        // Write COM InprocServer32 under HKLM (elevated) or fall back to HKCU (per-user).
        if register_com_clsid(HKEY_LOCAL_MACHINE, &dll_path).is_err()
            && register_com_clsid(HKEY_CURRENT_USER, &dll_path).is_err()
        {
            return E_FAIL;
        }

        let com_init = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
        let tsf_res = register_tsf_profile_and_categories(&dll_path);
        if com_init {
            CoUninitialize();
        }

        match tsf_res {
            Ok(()) => S_OK,
            Err(e) => e.code(),
        }
    }

    /// Unregister TSF Categories & Profile and remove COM CLSID registry entries.
    #[no_mangle]
    pub unsafe extern "system" fn DllUnregisterServer() -> HRESULT {
        let com_init = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
        let _ = unregister_tsf_profile_and_categories();
        if com_init {
            CoUninitialize();
        }

        let _ = unregister_com_clsid(HKEY_LOCAL_MACHINE);
        let _ = unregister_com_clsid(HKEY_CURRENT_USER);
        S_OK
    }

    fn current_dll_path() -> Option<String> {
        let raw = DLL_INSTANCE.load(Ordering::SeqCst);
        let hmod = HMODULE(raw as *mut c_void);
        let mut buf = [0u16; 1024];
        let len = unsafe { GetModuleFileNameW(hmod, &mut buf) } as usize;
        if len == 0 {
            return None;
        }
        Some(String::from_utf16_lossy(&buf[..len]))
    }

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn set_reg_sz(hkey: HKEY, name: Option<&str>, value: &str) -> Result<()> {
        let name_w = name.map(to_wide_nul);
        let name_ptr = match &name_w {
            Some(v) => PCWSTR(v.as_ptr()),
            None => PCWSTR::null(),
        };
        let val_w = to_wide_nul(value);
        let bytes = unsafe {
            std::slice::from_raw_parts(val_w.as_ptr() as *const u8, val_w.len() * 2)
        };
        unsafe { RegSetValueExW(hkey, name_ptr, 0, REG_SZ, Some(bytes)).ok() }
    }

    fn register_com_clsid(root: HKEY, dll_path: &str) -> Result<()> {
        let clsid_subkey = to_wide_nul(&format!(
            "SOFTWARE\\Classes\\CLSID\\{CLSID_TIGER_TEXT_SERVICE_STR}"
        ));
        let inproc_subkey = to_wide_nul(&format!(
            "SOFTWARE\\Classes\\CLSID\\{CLSID_TIGER_TEXT_SERVICE_STR}\\InprocServer32"
        ));

        let mut hkey_clsid = HKEY::default();
        unsafe {
            RegCreateKeyExW(
                root,
                PCWSTR(clsid_subkey.as_ptr()),
                0,
                None,
                REG_OPTION_NON_VOLATILE,
                KEY_WRITE,
                None,
                &mut hkey_clsid,
                None,
            )
            .ok()?;
        }
        let res1 = set_reg_sz(hkey_clsid, None, SERVICE_DISPLAY_NAME);
        unsafe {
            let _ = RegCloseKey(hkey_clsid);
        }
        res1?;

        let mut hkey_inproc = HKEY::default();
        unsafe {
            RegCreateKeyExW(
                root,
                PCWSTR(inproc_subkey.as_ptr()),
                0,
                None,
                REG_OPTION_NON_VOLATILE,
                KEY_WRITE,
                None,
                &mut hkey_inproc,
                None,
            )
            .ok()?;
        }
        let res2 = set_reg_sz(hkey_inproc, None, dll_path)
            .and_then(|_| set_reg_sz(hkey_inproc, Some("ThreadingModel"), "Apartment"));
        unsafe {
            let _ = RegCloseKey(hkey_inproc);
        }
        res2
    }

    fn unregister_com_clsid(root: HKEY) -> Result<()> {
        let clsid_subkey = to_wide_nul(&format!(
            "SOFTWARE\\Classes\\CLSID\\{CLSID_TIGER_TEXT_SERVICE_STR}"
        ));
        unsafe { RegDeleteTreeW(root, PCWSTR(clsid_subkey.as_ptr())).ok() }
    }

    unsafe fn register_tsf_profile_and_categories(dll_path: &str) -> Result<()> {
        let profile_mgr: ITfInputProcessorProfileMgr =
            CoCreateInstance(&CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER)?;
        let desc_u16: Vec<u16> = SERVICE_DISPLAY_NAME.encode_utf16().collect();
        let icon_u16: Vec<u16> = dll_path.encode_utf16().collect();

        profile_mgr.RegisterProfile(
            &CLSID_TIGER_TEXT_SERVICE,
            LANGID_ZH_CN,
            &GUID_PROFILE_TIGER_ZH_CN,
            &desc_u16,
            &icon_u16,
            0,
            None,
            0,
            true,
            0,
        )?;

        let cat_mgr: ITfCategoryMgr =
            CoCreateInstance(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER)?;
        for cat in TSF_CATEGORIES {
            cat_mgr.RegisterCategory(
                &CLSID_TIGER_TEXT_SERVICE,
                cat,
                &CLSID_TIGER_TEXT_SERVICE,
            )?;
        }

        // Best-effort enablement in the active user's language bar so `Win + Space`
        // immediately lists `tiger-mixed-ime` without manual Windows Settings steps.
        let _ = call_install_layout_or_tip(0);
        Ok(())
    }

    unsafe fn unregister_tsf_profile_and_categories() -> Result<()> {
        const ILOT_UNINSTALL: u32 = 0x0000_0001;
        let _ = call_install_layout_or_tip(ILOT_UNINSTALL);

        if let Ok(cat_mgr) =
            CoCreateInstance::<_, ITfCategoryMgr>(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER)
        {
            for cat in TSF_CATEGORIES {
                let _ = cat_mgr.UnregisterCategory(
                    &CLSID_TIGER_TEXT_SERVICE,
                    cat,
                    &CLSID_TIGER_TEXT_SERVICE,
                );
            }
        }

        if let Ok(profile_mgr) = CoCreateInstance::<_, ITfInputProcessorProfileMgr>(
            &CLSID_TF_InputProcessorProfiles,
            None,
            CLSCTX_INPROC_SERVER,
        ) {
            let _ = profile_mgr.UnregisterProfile(
                &CLSID_TIGER_TEXT_SERVICE,
                LANGID_ZH_CN,
                &GUID_PROFILE_TIGER_ZH_CN,
                0,
            );
        }
        Ok(())
    }

    /// Dynamically invoke `input.dll!InstallLayoutOrTip` to add or remove the
    /// `tiger-mixed-ime` TSF profile from the current user's enabled input methods.
    unsafe fn call_install_layout_or_tip(flags: u32) -> bool {
        type InstallLayoutOrTipFn = unsafe extern "system" fn(PCWSTR, u32) -> BOOL;

        let Ok(input_dll) = LoadLibraryW(w!("input.dll")) else {
            return false;
        };
        let ok = if let Some(proc_addr) = GetProcAddress(input_dll, s!("InstallLayoutOrTip")) {
            let func: InstallLayoutOrTipFn = std::mem::transmute(proc_addr);
            let tip_w = to_wide_nul(&layout_or_tip_descriptor());
            func(PCWSTR(tip_w.as_ptr()), flags).as_bool()
        } else {
            false
        };
        let _ = FreeLibrary(input_dll);
        ok
    }
}
