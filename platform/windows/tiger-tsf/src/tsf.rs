//! COM implementation of the Windows Text Services Framework (TSF) text service
//! (`ITfTextInputProcessorEx`, `ITfKeyEventSink`, `ITfCompositionSink`, `ITfEditSession`).

#![cfg(windows)]

use std::cell::RefCell;
use std::rc::{Rc, Weak};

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

/// Polling interval (ms) for fetching completed background Stage-2 neural refinements.
const REFINED_POLL_INTERVAL_MS: u32 = 12;
/// Safety cap on consecutive empty poll ticks (~1.5s) before stopping the timer.
const MAX_REFINED_POLL_TICKS: u16 = 125;

/// Shared mutable state for a single STA-thread `TigerTextService` instance.
struct ServiceState {
    thread_mgr: Option<ITfThreadMgr>,
    client_id: u32,
    composition: Option<ITfComposition>,
    bridge: DaemonBridge,
    candwin: Option<CandidatePopup>,
    is_composing: bool,
    latest_revision: u64,
    pending_neural_revision: Option<u64>,
    pending_poll_ticks: u16,
    last_context: Option<ITfContext>,
    last_comp_sink: Option<ITfCompositionSink>,
    last_popup_pos: (i32, i32),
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
            latest_revision: 0,
            pending_neural_revision: None,
            pending_poll_ticks: 0,
            last_context: None,
            last_comp_sink: None,
            last_popup_pos: (160, 160),
        }
    }

    fn stop_poll_timer(&mut self) {
        if let Some(popup) = self.candwin.as_mut() {
            popup.stop_poll_timer();
        }
    }

    fn start_poll_timer(&mut self) {
        if let Some(popup) = self.candwin.as_mut() {
            popup.start_poll_timer(REFINED_POLL_INTERVAL_MS);
        }
    }

    fn clear_pending_refinement(&mut self) {
        self.pending_neural_revision = None;
        self.pending_poll_ticks = 0;
        self.stop_poll_timer();
    }

    fn hide_popup(&mut self) {
        self.clear_pending_refinement();
        if let Some(popup) = self.candwin.as_mut() {
            popup.hide();
        }
    }

    fn update_popup(
        &mut self,
        x: i32,
        y: i32,
        snapshot: &SessionSnapshot,
        state_rc: &Rc<RefCell<ServiceState>>,
    ) {
        self.last_popup_pos = (x, y);
        if !CandWinLayout::should_show(snapshot) {
            self.hide_popup();
            return;
        }
        if self.candwin.is_none() {
            if let Ok(mut popup) = CandidatePopup::new(CandWinTheme::dark_default()) {
                let weak = Rc::downgrade(state_rc);
                popup.set_poll_timer_callback(move || {
                    on_refined_poll_tick(&weak);
                });
                self.candwin = Some(popup);
            }
        }
        if let Some(popup) = self.candwin.as_mut() {
            popup.update_and_show(x, y, snapshot);
        }
    }
}

/// STA-thread timer callback polling `tiger-mixed-ime-daemon` for completed Stage-2 refinement.
fn on_refined_poll_tick(weak_state: &Weak<RefCell<ServiceState>>) {
    let Some(state_rc) = weak_state.upgrade() else {
        return;
    };

    let edit_request = {
        let Ok(mut st) = state_rc.try_borrow_mut() else {
            return;
        };
        let Some(rev) = st.pending_neural_revision else {
            st.stop_poll_timer();
            return;
        };
        if !st.is_composing || st.latest_revision != rev {
            st.clear_pending_refinement();
            return;
        }
        st.pending_poll_ticks = st.pending_poll_ticks.saturating_add(1);
        if st.pending_poll_ticks > MAX_REFINED_POLL_TICKS {
            st.clear_pending_refinement();
            return;
        }

        let Some(refined) = st.bridge.poll_refined(rev) else {
            return;
        };

        st.clear_pending_refinement();
        if refined.revision != st.latest_revision {
            return;
        }

        let (x, y) = st.last_popup_pos;
        st.update_popup(x, y, &refined, &state_rc);

        match (st.last_context.clone(), st.last_comp_sink.clone()) {
            (Some(context), Some(comp_sink)) => Some((st.client_id, context, comp_sink, refined)),
            _ => None,
        }
    };

    // Request the inline preedit update strictly after dropping `state_rc`'s mutable borrow.
    if let Some((client_id, context, comp_sink, snapshot)) = edit_request {
        let session: ITfEditSession = CompositionEditSession {
            state: Rc::clone(&state_rc),
            context: context.clone(),
            comp_sink,
            snapshot,
            is_refinement: true,
        }
        .into();

        unsafe {
            let _ = context.RequestEditSession(
                client_id,
                &session,
                TF_ES_ASYNCDONTCARE | TF_ES_READWRITE,
            );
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
        st.last_context = None;
        st.last_comp_sink = None;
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

        let comp_sink: ITfCompositionSink = self.to_interface();
        let snapshot = {
            let mut st = self.state.borrow_mut();
            let snap = st.bridge.process_key_fast(action, false);
            if let Some(ref s) = snap {
                st.latest_revision = s.revision;
                st.last_context = Some(context.clone());
                st.last_comp_sink = Some(comp_sink.clone());
                if s.neural_pending {
                    st.pending_neural_revision = Some(s.revision);
                    st.pending_poll_ticks = 0;
                } else {
                    st.clear_pending_refinement();
                }
            }
            snap
        };

        // Graceful passthrough if tiger-mixed-ime-daemon is not running.
        let Some(snapshot) = snapshot else {
            return Ok(FALSE);
        };

        let session: ITfEditSession = CompositionEditSession {
            state: Rc::clone(&self.state),
            context: context.clone(),
            comp_sink,
            snapshot,
            is_refinement: false,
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
    is_refinement: bool,
}

impl ITfEditSession_Impl for CompositionEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        let mut st = self.state.borrow_mut();

        if self.is_refinement
            && (!st.is_composing || st.latest_revision != self.snapshot.revision)
        {
            return Ok(());
        }

        let preedit_text = compose_preedit_text(&self.snapshot);
        let committed_text = if self.is_refinement {
            None
        } else {
            self.snapshot.committed.as_deref()
        };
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
            st.update_popup(popup_pos.0, popup_pos.1, &self.snapshot, &self.state);
            if self.snapshot.neural_pending
                && st.pending_neural_revision == Some(self.snapshot.revision)
            {
                st.start_poll_timer();
            } else {
                st.stop_poll_timer();
            }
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
