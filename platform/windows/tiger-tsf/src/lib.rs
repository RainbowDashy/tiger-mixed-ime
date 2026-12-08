use std::sync::atomic::{AtomicUsize, Ordering};

pub mod client;
#[cfg(windows)]
pub(crate) mod com;
#[cfg(windows)]
pub(crate) mod composition;
pub mod guid;
pub mod key_map;

#[cfg(windows)]
pub mod tsf;
#[cfg(windows)]
pub mod ui_element;

/// Unified pin counter covering all live COM objects, active TSF sessions, and balanced
/// `IClassFactory::LockServer` locks so `can_unload_dll()` has no split-atomic TOCTOU window.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) static DLL_PIN_COUNT: AtomicUsize = AtomicUsize::new(0);
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) static SERVER_LOCKS: AtomicUsize = AtomicUsize::new(0);

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn acquire_dll_pin() {
    DLL_PIN_COUNT.fetch_add(1, Ordering::AcqRel);
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn release_dll_pin() {
    let _ = DLL_PIN_COUNT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
        Some(n.saturating_sub(1))
    });
}

/// RAII guard tracking active TSF `Activate`/`Deactivate` sessions as a secondary defensive
/// safeguard so `DllCanUnloadNow` never returns `S_OK` while any TSF session is still active.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) struct ActiveSessionGuard(());

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
impl ActiveSessionGuard {
    pub(crate) fn new() -> Self {
        acquire_dll_pin();
        Self(())
    }
}

impl Drop for ActiveSessionGuard {
    fn drop(&mut self) {
        release_dll_pin();
    }
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn update_server_lock(lock: bool) {
    if lock {
        // Increment unified pin count BEFORE `SERVER_LOCKS` so concurrent `LockServer(FALSE)`
        // never observes a lock without a corresponding pin.
        acquire_dll_pin();
        SERVER_LOCKS.fetch_add(1, Ordering::AcqRel);
    } else if SERVER_LOCKS
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
        .is_ok()
    {
        release_dll_pin();
    }
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn can_unload_dll() -> bool {
    DLL_PIN_COUNT.load(Ordering::Acquire) == 0 && !tiger_candwin::has_registered_window_class()
}

#[cfg(windows)]
mod com_dll {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};

    use windows::core::{s, w, IUnknown, Interface, Result, GUID, HRESULT, PCWSTR};
    use windows::Win32::Foundation::{
        BOOL, CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_FAIL, E_INVALIDARG, E_POINTER,
        FreeLibrary, HMODULE, S_FALSE, S_OK, TRUE,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, IClassFactory, IClassFactory_Impl,
        IClassFactory_Vtbl, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED,
    };
    use windows::Win32::System::LibraryLoader::{
        GetModuleFileNameW, GetModuleHandleExW, GetProcAddress, LoadLibraryW,
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_PIN,
    };
    use windows::Win32::System::Registry::{
        RegCloseKey, RegCreateKeyExW, RegDeleteTreeW, RegSetValueExW, HKEY, HKEY_CURRENT_USER,
        HKEY_LOCAL_MACHINE, KEY_WRITE, REG_OPTION_NON_VOLATILE, REG_SZ,
    };
    use windows::Win32::System::SystemServices::DLL_PROCESS_ATTACH;
    use windows::Win32::UI::TextServices::{
        CLSID_TF_CategoryMgr, CLSID_TF_InputProcessorProfiles, GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
        GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT, GUID_TFCAT_TIPCAP_UIELEMENTENABLED,
        GUID_TFCAT_TIP_KEYBOARD, ITfCategoryMgr, ITfInputProcessorProfileMgr,
    };

    use crate::guid::{
        layout_or_tip_descriptor, CLSID_TIGER_TEXT_SERVICE, CLSID_TIGER_TEXT_SERVICE_STR,
        GUID_PROFILE_TIGER_ZH_CN, LANGID_ZH_CN, SERVICE_DISPLAY_NAME,
    };
    use crate::tsf::TigerTextService;
    use crate::{can_unload_dll, update_server_lock};

    static DLL_INSTANCE: AtomicIsize = AtomicIsize::new(0);
    static MODULE_PINNED: AtomicBool = AtomicBool::new(false);

    /// Pin `tiger_tsf.dll` in host processes once instantiated via COM as defense-in-depth against
    /// TSF (`msctf.dll`) holding cross-thread references during `CoFreeUnusedLibraries`. Upgrades
    /// remain seamless because `tiger-mixed-ime.iss` renames locked DLLs aside (`PrepareLockedFile`).
    fn pin_current_module_once() {
        if !MODULE_PINNED.swap(true, Ordering::AcqRel) {
            let mut pinned = HMODULE::default();
            let addr = DllGetClassObject as *const () as *const u16;
            let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN;
            if unsafe { GetModuleHandleExW(flags, PCWSTR(addr), &mut pinned) }.is_err() {
                MODULE_PINNED.store(false, Ordering::Release);
            }
        }
    }

    const TSF_CATEGORIES: &[GUID] = &[
        GUID_TFCAT_TIP_KEYBOARD,
        GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
        GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
        GUID_TFCAT_TIPCAP_UIELEMENTENABLED,
    ];

    #[no_mangle]
    pub extern "system" fn DllMain(hinst_dll: HMODULE, fdw_reason: u32, _: *mut c_void) -> BOOL {
        if fdw_reason == DLL_PROCESS_ATTACH {
            DLL_INSTANCE.store(hinst_dll.0 as isize, Ordering::SeqCst);
        }
        TRUE
    }

    struct TigerClassFactory;

    crate::sta_com_object! {
        struct TigerClassFactory => TigerClassFactory_Impl {
            0: IClassFactory => IClassFactory_Vtbl, -1;
        }
    }

    impl IClassFactory_Impl for TigerClassFactory_Impl {
        fn CreateInstance(
            &self,
            punkouter: Option<&IUnknown>,
            riid: *const GUID,
            ppvobject: *mut *mut c_void,
        ) -> Result<()> {
            if ppvobject.is_null() {
                return Err(E_POINTER.into());
            }
            unsafe { *ppvobject = std::ptr::null_mut() };
            if riid.is_null() {
                return Err(E_INVALIDARG.into());
            }
            if punkouter.is_some() {
                return Err(CLASS_E_NOAGGREGATION.into());
            }
            let service: IUnknown = TigerTextService::new().into();
            unsafe { service.query(riid, ppvobject).ok() }
        }

        fn LockServer(&self, flock: BOOL) -> Result<()> {
            update_server_lock(flock.as_bool());
            Ok(())
        }
    }

    #[no_mangle]
    pub unsafe extern "system" fn DllGetClassObject(
        rclsid: *const GUID,
        riid: *const GUID,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if ppv.is_null() {
            return E_POINTER;
        }
        *ppv = std::ptr::null_mut();
        if rclsid.is_null() || riid.is_null() {
            return E_INVALIDARG;
        }
        if *rclsid != CLSID_TIGER_TEXT_SERVICE {
            return CLASS_E_CLASSNOTAVAILABLE;
        }
        pin_current_module_once();
        let factory: IUnknown = TigerClassFactory.into();
        factory.query(riid, ppv)
    }

    #[no_mangle]
    pub extern "system" fn DllCanUnloadNow() -> HRESULT {
        if can_unload_dll() { S_OK } else { S_FALSE }
    }

    #[no_mangle]
    pub unsafe extern "system" fn DllRegisterServer() -> HRESULT {
        let Some(dll_path) = current_dll_path() else { return E_FAIL };
        if register_com_clsid(HKEY_LOCAL_MACHINE, &dll_path).is_err()
            && register_com_clsid(HKEY_CURRENT_USER, &dll_path).is_err()
        {
            return E_FAIL;
        }
        let com_init = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
        let tsf_res = register_tsf_profile_and_categories(&dll_path);
        if com_init { CoUninitialize(); }
        tsf_res.map_or_else(|e| e.code(), |()| S_OK)
    }

    #[no_mangle]
    pub unsafe extern "system" fn DllUnregisterServer() -> HRESULT {
        let com_init = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
        let _ = unregister_tsf_profile_and_categories();
        if com_init { CoUninitialize(); }
        let _ = unregister_com_clsid(HKEY_LOCAL_MACHINE);
        let _ = unregister_com_clsid(HKEY_CURRENT_USER);
        S_OK
    }

    fn current_dll_path() -> Option<String> {
        let hmod = HMODULE(DLL_INSTANCE.load(Ordering::SeqCst) as *mut c_void);
        let mut buf = [0u16; 1024];
        let len = unsafe { GetModuleFileNameW(hmod, &mut buf) } as usize;
        (len > 0).then(|| String::from_utf16_lossy(&buf[..len]))
    }

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn set_reg_sz(hkey: HKEY, name: Option<&str>, value: &str) -> Result<()> {
        let name_w = name.map(to_wide_nul);
        let name_ptr = name_w.as_ref().map_or(PCWSTR::null(), |v| PCWSTR(v.as_ptr()));
        let val_w = to_wide_nul(value);
        let bytes = unsafe { std::slice::from_raw_parts(val_w.as_ptr() as *const u8, val_w.len() * 2) };
        unsafe { RegSetValueExW(hkey, name_ptr, 0, REG_SZ, Some(bytes)).ok() }
    }

    fn with_reg_key<F: FnOnce(HKEY) -> Result<()>>(root: HKEY, subkey: &str, f: F) -> Result<()> {
        let sub_w = to_wide_nul(subkey);
        let mut hkey = HKEY::default();
        unsafe {
            RegCreateKeyExW(
                root, PCWSTR(sub_w.as_ptr()), 0, None, REG_OPTION_NON_VOLATILE, KEY_WRITE, None,
                &mut hkey, None,
            ).ok()?;
        }
        let res = f(hkey);
        let _ = unsafe { RegCloseKey(hkey) };
        res
    }

    fn register_com_clsid(root: HKEY, dll_path: &str) -> Result<()> {
        let base = format!("SOFTWARE\\Classes\\CLSID\\{CLSID_TIGER_TEXT_SERVICE_STR}");
        with_reg_key(root, &base, |k| set_reg_sz(k, None, SERVICE_DISPLAY_NAME))?;
        with_reg_key(root, &format!("{base}\\InprocServer32"), |k| {
            set_reg_sz(k, None, dll_path)?;
            set_reg_sz(k, Some("ThreadingModel"), "Apartment")
        })
    }

    fn unregister_com_clsid(root: HKEY) -> Result<()> {
        let sub = to_wide_nul(&format!("SOFTWARE\\Classes\\CLSID\\{CLSID_TIGER_TEXT_SERVICE_STR}"));
        unsafe { RegDeleteTreeW(root, PCWSTR(sub.as_ptr())).ok() }
    }

    unsafe fn register_tsf_profile_and_categories(dll_path: &str) -> Result<()> {
        let profile_mgr: ITfInputProcessorProfileMgr =
            CoCreateInstance(&CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER)?;
        let desc_u16: Vec<u16> = SERVICE_DISPLAY_NAME.encode_utf16().collect();
        let icon_u16: Vec<u16> = dll_path.encode_utf16().collect();
        profile_mgr.RegisterProfile(
            &CLSID_TIGER_TEXT_SERVICE, LANGID_ZH_CN, &GUID_PROFILE_TIGER_ZH_CN, &desc_u16,
            &icon_u16, 0, None, 0, true, 0,
        )?;

        let cat_mgr: ITfCategoryMgr =
            CoCreateInstance(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER)?;
        for cat in TSF_CATEGORIES {
            cat_mgr.RegisterCategory(&CLSID_TIGER_TEXT_SERVICE, cat, &CLSID_TIGER_TEXT_SERVICE)?;
        }
        let _ = call_install_layout_or_tip(0);
        Ok(())
    }

    unsafe fn unregister_tsf_profile_and_categories() -> Result<()> {
        let _ = call_install_layout_or_tip(0x0000_0001);
        if let Ok(cat_mgr) =
            CoCreateInstance::<_, ITfCategoryMgr>(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER)
        {
            for cat in TSF_CATEGORIES {
                let _ = cat_mgr.UnregisterCategory(&CLSID_TIGER_TEXT_SERVICE, cat, &CLSID_TIGER_TEXT_SERVICE);
            }
        }
        if let Ok(profile_mgr) = CoCreateInstance::<_, ITfInputProcessorProfileMgr>(
            &CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER,
        ) {
            let _ = profile_mgr.UnregisterProfile(
                &CLSID_TIGER_TEXT_SERVICE, LANGID_ZH_CN, &GUID_PROFILE_TIGER_ZH_CN, 0,
            );
        }
        Ok(())
    }

    unsafe fn call_install_layout_or_tip(flags: u32) -> bool {
        type InstallLayoutOrTipFn = unsafe extern "system" fn(PCWSTR, u32) -> BOOL;
        let Ok(input_dll) = LoadLibraryW(w!("input.dll")) else { return false };
        let ok = GetProcAddress(input_dll, s!("InstallLayoutOrTip")).is_some_and(|proc_addr| {
            let func: InstallLayoutOrTipFn = std::mem::transmute(proc_addr);
            let tip_w = to_wide_nul(&layout_or_tip_descriptor());
            func(PCWSTR(tip_w.as_ptr()), flags).as_bool()
        });
        let _ = FreeLibrary(input_dll);
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static UNLOAD_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn unified_dll_pin_count_and_saturating_server_locks_gate_unload() {
        let _lock = UNLOAD_TEST_LOCK.lock().unwrap();
        DLL_PIN_COUNT.store(0, Ordering::SeqCst);
        SERVER_LOCKS.store(0, Ordering::SeqCst);
        assert!(can_unload_dll());

        // Unbalanced LockServer(FALSE) must saturate at 0 without decrementing object/session pins.
        update_server_lock(false);
        assert_eq!(SERVER_LOCKS.load(Ordering::Acquire), 0);
        assert_eq!(DLL_PIN_COUNT.load(Ordering::Acquire), 0);
        assert!(can_unload_dll());

        // Pin held by a COM object + LockServer(TRUE) -> LockServer(FALSE) x2 must keep object pin intact.
        acquire_dll_pin();
        assert_eq!(DLL_PIN_COUNT.load(Ordering::Acquire), 1);
        assert!(!can_unload_dll());

        update_server_lock(true);
        assert_eq!(SERVER_LOCKS.load(Ordering::Acquire), 1);
        assert_eq!(DLL_PIN_COUNT.load(Ordering::Acquire), 2);
        // Simulate factory Release after LockServer(TRUE): unified counter transitions 2 -> 1 (never 0).
        release_dll_pin();
        assert_eq!(DLL_PIN_COUNT.load(Ordering::Acquire), 1);
        assert!(!can_unload_dll());

        update_server_lock(false);
        assert_eq!(SERVER_LOCKS.load(Ordering::Acquire), 0);
        assert_eq!(DLL_PIN_COUNT.load(Ordering::Acquire), 0);
        assert!(can_unload_dll());

        {
            let s = ActiveSessionGuard::new();
            assert_eq!(DLL_PIN_COUNT.load(Ordering::Acquire), 1);
            assert!(!can_unload_dll());
            // Extra LockServer(FALSE) while session active must not drop session's pin.
            update_server_lock(false);
            assert_eq!(DLL_PIN_COUNT.load(Ordering::Acquire), 1);
            assert!(!can_unload_dll());
            drop(s);
        }
        assert_eq!(DLL_PIN_COUNT.load(Ordering::Acquire), 0);
        assert!(can_unload_dll());
    }
}
