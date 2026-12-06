//! COM implementation of the Windows Text Services Framework (TSF) text service
//! (`ITfTextInputProcessorEx`, `ITfKeyEventSink`, `ITfCompositionSink`, `ITfEditSession`).

#![cfg(windows)]

use std::cell::RefCell;
use std::rc::Rc;

use tiger_candwin::{CandWinLayout, CandWinTheme, CandidatePopup};
use tiger_types::{InputMode, SessionSnapshot};
use windows::core::{implement, IUnknownImpl, Interface, Result, GUID};
use windows::Win32::Foundation::{BOOL, FALSE, LPARAM, RECT, TRUE, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleFileNameW;
use windows::Win32::UI::TextServices::{
    ITfComposition, ITfCompositionSink, ITfCompositionSink_Impl, ITfContext,
    ITfContextComposition, ITfEditSession, ITfEditSession_Impl, ITfInsertAtSelection,
    ITfKeyEventSink, ITfKeyEventSink_Impl, ITfKeystrokeMgr, ITfTextInputProcessorEx,
    ITfTextInputProcessorEx_Impl, ITfTextInputProcessor_Impl, ITfThreadMgr,
    INSERT_TEXT_AT_SELECTION_FLAGS, TF_ES_ASYNCDONTCARE, TF_ES_READWRITE, TF_IAS_QUERYONLY,
};

use crate::client::DaemonBridge;
use crate::key_map::{map_virtual_key, query_modifiers};

/// Shared mutable state for a single STA-thread `TigerTextService` instance.
struct ServiceState {
    thread_mgr: Option<ITfThreadMgr>,
    client_id: u32,
    composition: Option<ITfComposition>,
    bridge: DaemonBridge,
    candwin: Option<CandidatePopup>,
    is_composing: bool,
}

impl ServiceState {
    fn new() -> Self {
        let app_id = current_host_exe_name();
        Self {
            thread_mgr: None,
            client_id: 0,
            composition: None,
            bridge: DaemonBridge::new(app_id),
            candwin: None,
            is_composing: false,
        }
    }

    fn hide_popup(&mut self) {
        if let Some(popup) = self.candwin.as_mut() {
            popup.hide();
        }
    }

    fn update_popup(&mut self, x: i32, y: i32, snapshot: &SessionSnapshot) {
        if !CandWinLayout::should_show(snapshot) {
            self.hide_popup();
            return;
        }
        if self.candwin.is_none() {
            self.candwin = CandidatePopup::new(CandWinTheme::dark_default()).ok();
        }
        if let Some(popup) = self.candwin.as_mut() {
            popup.update_and_show(x, y, snapshot);
        }
    }
}

/// Pure-Rust Windows TSF text service COM object.
#[implement(ITfTextInputProcessorEx, ITfKeyEventSink, ITfCompositionSink)]
pub struct TigerTextService {
    state: Rc<RefCell<ServiceState>>,
}

impl Default for TigerTextService {
    fn default() -> Self {
        Self::new()
    }
}

impl TigerTextService {
    pub fn new() -> Self {
        Self {
            state: Rc::new(RefCell::new(ServiceState::new())),
        }
    }
}

impl ITfTextInputProcessor_Impl for TigerTextService_Impl {
    fn Activate(&self, ptim: Option<&ITfThreadMgr>, tid: u32) -> Result<()> {
        self.ActivateEx(ptim, tid, 0)
    }

    fn Deactivate(&self) -> Result<()> {
        let mut st = self.state.borrow_mut();
        if let Some(tm) = st.thread_mgr.take() {
            if let Ok(keystroke_mgr) = tm.cast::<ITfKeystrokeMgr>() {
                unsafe {
                    let _ = keystroke_mgr.UnadviseKeyEventSink(st.client_id);
                }
            }
        }
        st.composition = None;
        st.is_composing = false;
        st.hide_popup();
        st.candwin = None;
        st.bridge.destroy_session();
        Ok(())
    }
}

impl ITfTextInputProcessorEx_Impl for TigerTextService_Impl {
    fn ActivateEx(&self, ptim: Option<&ITfThreadMgr>, tid: u32, _dwflags: u32) -> Result<()> {
        let Some(tm) = ptim else {
            return Ok(());
        };

        {
            let mut st = self.state.borrow_mut();
            st.thread_mgr = Some(tm.clone());
            st.client_id = tid;
            st.composition = None;
            st.is_composing = false;
        }

        if let Ok(keystroke_mgr) = tm.cast::<ITfKeystrokeMgr>() {
            let sink: ITfKeyEventSink = self.to_interface();
            unsafe {
                keystroke_mgr.AdviseKeyEventSink(tid, &sink, true)?;
            }
        }
        Ok(())
    }
}

impl ITfKeyEventSink_Impl for TigerTextService_Impl {
    fn OnSetFocus(&self, fforeground: BOOL) -> Result<()> {
        if !fforeground.as_bool() {
            self.state.borrow_mut().hide_popup();
        }
        Ok(())
    }

    fn OnTestKeyDown(
        &self,
        _pic: Option<&ITfContext>,
        wparam: WPARAM,
        _lparam: LPARAM,
    ) -> Result<BOOL> {
        let st = self.state.borrow();
        if !st.bridge.can_attempt_call() {
            return Ok(FALSE);
        }
        let mods = query_modifiers();
        let wants = map_virtual_key(wparam.0, mods, st.is_composing).is_some();
        Ok(if wants { TRUE } else { FALSE })
    }

    fn OnKeyDown(
        &self,
        pic: Option<&ITfContext>,
        wparam: WPARAM,
        _lparam: LPARAM,
    ) -> Result<BOOL> {
        let Some(context) = pic else {
            return Ok(FALSE);
        };

        let mods = query_modifiers();
        let (action, client_id) = {
            let st = self.state.borrow();
            let Some(action) = map_virtual_key(wparam.0, mods, st.is_composing) else {
                return Ok(FALSE);
            };
            (action, st.client_id)
        };

        let snapshot = {
            let mut st = self.state.borrow_mut();
            st.bridge.process_key(action, false)
        };

        // Graceful passthrough if tiger-mixed-ime-daemon is not running.
        let Some(snapshot) = snapshot else {
            return Ok(FALSE);
        };

        let comp_sink: ITfCompositionSink = self.to_interface();
        let session: ITfEditSession = CompositionEditSession {
            state: Rc::clone(&self.state),
            context: context.clone(),
            comp_sink,
            snapshot,
        }
        .into();

        unsafe {
            let _ = context.RequestEditSession(
                client_id,
                &session,
                TF_ES_ASYNCDONTCARE | TF_ES_READWRITE,
            );
        }

        Ok(TRUE)
    }

    fn OnTestKeyUp(
        &self,
        _pic: Option<&ITfContext>,
        _wparam: WPARAM,
        _lparam: LPARAM,
    ) -> Result<BOOL> {
        Ok(FALSE)
    }

    fn OnKeyUp(
        &self,
        _pic: Option<&ITfContext>,
        _wparam: WPARAM,
        _lparam: LPARAM,
    ) -> Result<BOOL> {
        Ok(FALSE)
    }

    fn OnPreservedKey(&self, _pic: Option<&ITfContext>, _rguid: *const GUID) -> Result<BOOL> {
        Ok(FALSE)
    }
}

impl ITfCompositionSink_Impl for TigerTextService_Impl {
    fn OnCompositionTerminated(
        &self,
        _ecwrite: u32,
        _pcomposition: Option<&ITfComposition>,
    ) -> Result<()> {
        let mut st = self.state.borrow_mut();
        st.composition = None;
        st.is_composing = false;
        st.hide_popup();
        Ok(())
    }
}

/// Edit session applying `SessionSnapshot` (committed text or preedit string)
/// to the active TSF document context and syncing the candidate popup position.
#[implement(ITfEditSession)]
struct CompositionEditSession {
    state: Rc<RefCell<ServiceState>>,
    context: ITfContext,
    comp_sink: ITfCompositionSink,
    snapshot: SessionSnapshot,
}

impl ITfEditSession_Impl for CompositionEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        let mut st = self.state.borrow_mut();

        let preedit_text = compose_preedit_text(&self.snapshot);
        let committed_text = self.snapshot.committed.as_deref();
        let has_preedit = !preedit_text.is_empty() && self.snapshot.mode != InputMode::Idle;

        // 1. Handle committed text (Space / Enter / digit selection / smart punctuation).
        if let Some(committed) = committed_text {
            if !committed.is_empty() {
                if let Some(comp) = st.composition.take() {
                    if let Ok(range) = unsafe { comp.GetRange() } {
                        let utf16: Vec<u16> = committed.encode_utf16().collect();
                        unsafe {
                            let _ = range.SetText(ec, 0, &utf16);
                        }
                    }
                    unsafe {
                        let _ = comp.EndComposition(ec);
                    }
                } else if let Ok(insert) = self.context.cast::<ITfInsertAtSelection>() {
                    let utf16: Vec<u16> = committed.encode_utf16().collect();
                    unsafe {
                        let _ = insert.InsertTextAtSelection(
                            ec,
                            INSERT_TEXT_AT_SELECTION_FLAGS(0),
                            &utf16,
                        );
                    }
                }
            }
        }

        // 2. Update or end active composition range for preedit display.
        if has_preedit {
            if st.composition.is_none() {
                if let (Ok(insert), Ok(ctx_comp)) = (
                    self.context.cast::<ITfInsertAtSelection>(),
                    self.context.cast::<ITfContextComposition>(),
                ) {
                    if let Ok(range) =
                        unsafe { insert.InsertTextAtSelection(ec, TF_IAS_QUERYONLY, &[]) }
                    {
                        if let Ok(comp) = unsafe {
                            ctx_comp.StartComposition(ec, &range, &self.comp_sink)
                        } {
                            st.composition = Some(comp);
                        }
                    }
                }
            }

            let mut popup_pos = (160i32, 160i32);
            if let Some(comp) = &st.composition {
                if let Ok(range) = unsafe { comp.GetRange() } {
                    let utf16: Vec<u16> = preedit_text.encode_utf16().collect();
                    unsafe {
                        let _ = range.SetText(ec, 0, &utf16);
                    }
                    if let Ok(view) = unsafe { self.context.GetActiveView() } {
                        let mut rc = RECT::default();
                        let mut clipped = FALSE;
                        if unsafe { view.GetTextExt(ec, &range, &mut rc, &mut clipped) }.is_ok() {
                            popup_pos = (rc.left, rc.bottom + 4);
                        }
                    }
                }
            }

            st.is_composing = true;
            st.update_popup(popup_pos.0, popup_pos.1, &self.snapshot);
        } else {
            if let Some(comp) = st.composition.take() {
                if committed_text.is_none() {
                    if let Ok(range) = unsafe { comp.GetRange() } {
                        unsafe {
                            let _ = range.SetText(ec, 0, &[]);
                        }
                    }
                }
                unsafe {
                    let _ = comp.EndComposition(ec);
                }
            }
            st.is_composing = false;
            st.hide_popup();
        }

        Ok(())
    }
}

/// Concatenate structured preedit segments into an inline composition string.
fn compose_preedit_text(snapshot: &SessionSnapshot) -> String {
    if !snapshot.preedit_segments.is_empty() {
        let mut out = String::new();
        for seg in &snapshot.preedit_segments {
            out.push_str(&seg.display);
        }
        out
    } else {
        snapshot.raw_display.clone()
    }
}

/// Detect the current host executable basename (e.g. `Code.exe`, `WindowsTerminal.exe`)
/// so `tiger-mixed-ime-daemon` can apply per-app language profiles.
fn current_host_exe_name() -> Option<String> {
    let mut buf = [0u16; 260];
    let len = unsafe { GetModuleFileNameW(None, &mut buf) } as usize;
    if len == 0 {
        return None;
    }
    let path = String::from_utf16_lossy(&buf[..len]);
    path.rsplit(['\\', '/']).next().map(|s| s.to_string())
}
