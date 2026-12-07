//! COM implementation of the Windows Text Services Framework (TSF) text service
//! (`ITfTextInputProcessorEx`, `ITfKeyEventSink`, `ITfCompositionSink`, `ITfTextLayoutSink`,
//! `ITfUIElementMgr` / `ITfCandidateListUIElement`, and `ITfEditSession`).

#![cfg(windows)]

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use tiger_candwin::{CandWinLayout, CandWinTheme, CandidatePopup, ScreenRect};
use tiger_types::{InputMode, KeyAction, SessionSnapshot};
use windows::core::{implement, IUnknown, IUnknownImpl, Interface, Result, GUID};
use windows::Win32::Foundation::{BOOL, FALSE, HWND, LPARAM, POINT, RECT, TRUE, WPARAM};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::System::Threading::GetCurrentProcessId;
use windows::Win32::UI::Input::KeyboardAndMouse::GetFocus;
use windows::Win32::UI::TextServices::{
    ITfComposition, ITfCompositionSink, ITfCompositionSink_Impl, ITfContext,
    ITfContextComposition, ITfContextView, ITfEditSession, ITfEditSession_Impl,
    ITfInsertAtSelection, ITfKeyEventSink, ITfKeyEventSink_Impl, ITfKeystrokeMgr, ITfRange,
    ITfSource, ITfTextInputProcessorEx, ITfTextInputProcessorEx_Impl, ITfTextInputProcessor_Impl,
    ITfTextLayoutSink, ITfTextLayoutSink_Impl, ITfThreadMgr, ITfUIElement,
    ITfCandidateListUIElementBehavior, ITfUIElementMgr, TfLayoutCode,
    INSERT_TEXT_AT_SELECTION_FLAGS, TF_ANCHOR_START, TF_ES_ASYNCDONTCARE, TF_ES_READ,
    TF_ES_READWRITE, TF_IAS_QUERYONLY, TF_INVALID_COOKIE,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetAncestor, GetForegroundWindow, GetGUIThreadInfo, GetWindowRect, GetWindowThreadProcessId,
    IsWindow, GA_ROOT, GUITHREADINFO,
};

use crate::client::DaemonBridge;
use crate::key_map::{map_virtual_key, query_modifiers};
use crate::ui_element::{CandidateUiAction, CandidateUiData, TigerCandidateListUIElement};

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
    mode: InputMode,
    latest_revision: u64,
    pending_neural_revision: Option<u64>,
    pending_poll_ticks: u16,
    last_context: Option<ITfContext>,
    last_comp_sink: Option<ITfCompositionSink>,
    last_snapshot: Option<SessionSnapshot>,
    last_anchor_rect: ScreenRect,
    last_owner_hwnd: Option<HWND>,
    layout_sink_context: Option<ITfContext>,
    layout_sink_cookie: u32,
    // TSF UIElement state for UI-less / UWP / Immersive hosts (Start Menu, SearchHost, games).
    ui_data: Rc<RefCell<CandidateUiData>>,
    ui_action_cb: Rc<RefCell<Option<Box<dyn FnMut(CandidateUiAction)>>>>,
    ui_element: Option<ITfUIElement>,
    ui_element_id: Option<u32>,
    host_renders_ui: bool,
}

impl ServiceState {
    fn new() -> Self {
        Self {
            thread_mgr: None,
            client_id: 0,
            composition: None,
            bridge: DaemonBridge::new(),
            candwin: None,
            is_composing: false,
            mode: InputMode::Idle,
            latest_revision: 0,
            pending_neural_revision: None,
            pending_poll_ticks: 0,
            last_context: None,
            last_comp_sink: None,
            last_snapshot: None,
            last_anchor_rect: ScreenRect::from_point(160, 160),
            last_owner_hwnd: None,
            layout_sink_context: None,
            layout_sink_cookie: TF_INVALID_COOKIE,
            ui_data: Rc::new(RefCell::new(CandidateUiData::default())),
            ui_action_cb: Rc::new(RefCell::new(None)),
            ui_element: None,
            ui_element_id: None,
            host_renders_ui: false,
        }
    }

    fn stop_poll_timer(&mut self) {
        if let Some(popup) = self.candwin.as_mut() {
            popup.stop_poll_timer();
        }
    }

    fn ensure_popup_created(
        &mut self,
        owner: Option<HWND>,
        state_rc: &Rc<RefCell<ServiceState>>,
    ) {
        if self.candwin.is_none() {
            if let Ok(mut popup) = CandidatePopup::new_with_owner(CandWinTheme::dark_default(), owner)
            {
                let weak = Rc::downgrade(state_rc);
                popup.set_poll_timer_callback(move || {
                    on_refined_poll_tick(&weak);
                });
                self.candwin = Some(popup);
            }
        }
    }

    fn start_poll_timer(&mut self, state_rc: &Rc<RefCell<ServiceState>>) {
        let owner = self.last_owner_hwnd;
        self.ensure_popup_created(owner, state_rc);
        if let Some(popup) = self.candwin.as_mut() {
            popup.start_poll_timer(REFINED_POLL_INTERVAL_MS);
        }
    }

    fn clear_pending_refinement(&mut self) {
        self.pending_neural_revision = None;
        self.pending_poll_ticks = 0;
        self.stop_poll_timer();
    }

    fn hide_native_popup(&mut self) {
        self.clear_pending_refinement();
        if let Some(popup) = self.candwin.as_mut() {
            popup.hide();
        }
    }

    fn show_native_popup(
        &mut self,
        anchor: ScreenRect,
        owner: Option<HWND>,
        snapshot: &SessionSnapshot,
        state_rc: &Rc<RefCell<ServiceState>>,
    ) {
        self.last_anchor_rect = anchor;
        if owner.is_some() {
            self.last_owner_hwnd = owner;
        }
        if !CandWinLayout::should_show(snapshot) {
            self.hide_native_popup();
            return;
        }
        self.ensure_popup_created(self.last_owner_hwnd, state_rc);
        if let Some(popup) = self.candwin.as_mut() {
            popup.update_and_show_for_anchor(anchor, self.last_owner_hwnd, snapshot);
        }
    }

    fn ensure_ui_element(&mut self, state_rc: &Rc<RefCell<ServiceState>>) -> ITfUIElement {
        if let Some(elem) = &self.ui_element {
            return elem.clone();
        }
        {
            let weak = Rc::downgrade(state_rc);
            *self.ui_action_cb.borrow_mut() = Some(Box::new(move |action| {
                on_ui_element_action(&weak, action);
            }));
        }
        let elem_behavior: ITfCandidateListUIElementBehavior = TigerCandidateListUIElement::new(
            Rc::clone(&self.ui_data),
            Rc::clone(&self.ui_action_cb),
        )
        .into();
        let elem: ITfUIElement = elem_behavior.into();
        self.ui_element = Some(elem.clone());
        elem
    }

    fn unadvise_layout_sink(&mut self) {
        if let Some(ctx) = self.layout_sink_context.take() {
            let cookie = std::mem::replace(&mut self.layout_sink_cookie, TF_INVALID_COOKIE);
            if cookie != TF_INVALID_COOKIE {
                if let Ok(source) = ctx.cast::<ITfSource>() {
                    unsafe {
                        let _ = source.UnadviseSink(cookie);
                    }
                }
            }
        }
    }

    fn ensure_layout_sink(&mut self, context: &ITfContext, sink: &IUnknown) {
        let same_ctx = self
            .layout_sink_context
            .as_ref()
            .is_some_and(|existing| existing.as_raw() == context.as_raw());
        if same_ctx && self.layout_sink_cookie != TF_INVALID_COOKIE {
            return;
        }
        self.unadvise_layout_sink();
        if let Ok(source) = context.cast::<ITfSource>() {
            if let Ok(cookie) = unsafe { source.AdviseSink(&ITfTextLayoutSink::IID, sink) } {
                self.layout_sink_context = Some(context.clone());
                self.layout_sink_cookie = cookie;
            }
        }
    }
}

/// Sync the active candidate list with TSF's `ITfUIElementMgr` while `state_rc` is NOT borrowed
/// (preventing any re-entrant borrow conflict if a host sink inspects our UIElement synchronously).
///
/// Returns `true` if our own Win32/D2D `CandidatePopup` should be displayed, or `false` if the
/// host (e.g. Start Menu / UWP / fullscreen game in UI-less mode) took over candidate rendering.
fn sync_ui_element_show(
    state_rc: &Rc<RefCell<ServiceState>>,
    context: Option<&ITfContext>,
    snapshot: &SessionSnapshot,
) -> bool {
    let doc_mgr = context.and_then(|c| unsafe { c.GetDocumentMgr() }.ok());
    let (ui_mgr_opt, ui_elem, existing_id, prev_host_renders) = {
        let Ok(mut st) = state_rc.try_borrow_mut() else {
            return true;
        };
        if let Ok(mut data) = st.ui_data.try_borrow_mut() {
            data.update_from_snapshot(doc_mgr, snapshot);
        }
        let ui_mgr = st
            .thread_mgr
            .as_ref()
            .and_then(|tm| tm.cast::<ITfUIElementMgr>().ok());
        let elem = st.ensure_ui_element(state_rc);
        (ui_mgr, elem, st.ui_element_id, st.host_renders_ui)
    };

    let Some(ui_mgr) = ui_mgr_opt else {
        return true;
    };

    if let Some(id) = existing_id {
        unsafe {
            let _ = ui_mgr.UpdateUIElement(id);
        }
        return !prev_host_renders;
    }

    let mut pb_show = TRUE;
    let mut ui_id = 0u32;
    let begin_ok = unsafe { ui_mgr.BeginUIElement(&ui_elem, &mut pb_show, &mut ui_id) }.is_ok();
    if begin_ok {
        let show_native = pb_show.as_bool();
        if let Ok(mut st) = state_rc.try_borrow_mut() {
            st.ui_element_id = Some(ui_id);
            st.host_renders_ui = !show_native;
            if let Ok(mut data) = st.ui_data.try_borrow_mut() {
                data.shown = show_native;
            }
        }
        show_native
    } else {
        true
    }
}

/// End any active TSF UIElement session (called with `state_rc` unborrowed).
fn end_ui_element(state_rc: &Rc<RefCell<ServiceState>>) {
    let (ui_mgr_opt, existing_id) = {
        let Ok(mut st) = state_rc.try_borrow_mut() else {
            return;
        };
        let id = st.ui_element_id.take();
        st.host_renders_ui = false;
        if let Ok(mut data) = st.ui_data.try_borrow_mut() {
            data.clear();
        }
        let ui_mgr = st
            .thread_mgr
            .as_ref()
            .and_then(|tm| tm.cast::<ITfUIElementMgr>().ok());
        (ui_mgr, id)
    };

    if let (Some(ui_mgr), Some(id)) = (ui_mgr_opt, existing_id) {
        unsafe {
            let _ = ui_mgr.EndUIElement(id);
        }
    }
}

/// Hide both the native Win32 popup and any active TSF UIElement session cleanly.
fn hide_all_ui(state_rc: &Rc<RefCell<ServiceState>>) {
    if let Ok(mut st) = state_rc.try_borrow_mut() {
        st.hide_native_popup();
        st.last_snapshot = None;
    }
    end_ui_element(state_rc);
}

/// Dispatch a user selection/abort invoked by a host-rendered `ITfCandidateListUIElementBehavior`.
fn on_ui_element_action(weak_state: &Weak<RefCell<ServiceState>>, ui_action: CandidateUiAction) {
    let Some(state_rc) = weak_state.upgrade() else {
        return;
    };
    let key_action = match ui_action {
        CandidateUiAction::Select(index) => KeyAction::SelectCandidate { index },
        CandidateUiAction::Abort => KeyAction::Escape,
    };

    let edit_request = {
        let Ok(mut st) = state_rc.try_borrow_mut() else {
            return;
        };
        if !st.is_composing {
            return;
        }
        let Some(snapshot) = st.bridge.process_key_fast(key_action, false) else {
            return;
        };
        st.latest_revision = snapshot.revision;
        st.clear_pending_refinement();
        match (st.last_context.clone(), st.last_comp_sink.clone()) {
            (Some(context), Some(comp_sink)) => Some((st.client_id, context, comp_sink, snapshot)),
            _ => None,
        }
    };

    if let Some((client_id, context, comp_sink, snapshot)) = edit_request {
        let session: ITfEditSession = CompositionEditSession {
            state: Rc::clone(&state_rc),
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
        st.is_composing = !refined.raw_display.is_empty();
        st.mode = refined.mode;
        st.last_snapshot = Some(refined.clone());

        let anchor = st.last_anchor_rect;
        let owner = st.last_owner_hwnd;
        let ctx_opt = st.last_context.clone();
        let comp_sink_opt = st.last_comp_sink.clone();
        let client_id = st.client_id;
        Some((client_id, ctx_opt, comp_sink_opt, anchor, owner, refined))
    };

    let Some((client_id, ctx_opt, comp_sink_opt, anchor, owner, refined)) = edit_request else {
        return;
    };

    if CandWinLayout::should_show(&refined) {
        let show_native = sync_ui_element_show(&state_rc, ctx_opt.as_ref(), &refined);
        if let Ok(mut st) = state_rc.try_borrow_mut() {
            if show_native {
                st.show_native_popup(anchor, owner, &refined, &state_rc);
            } else {
                st.hide_native_popup();
            }
        }
    } else {
        hide_all_ui(&state_rc);
    }

    // Request the inline preedit update strictly after dropping `state_rc`'s mutable borrow.
    if let (Some(context), Some(comp_sink)) = (ctx_opt, comp_sink_opt) {
        let session: ITfEditSession = CompositionEditSession {
            state: Rc::clone(&state_rc),
            context: context.clone(),
            comp_sink,
            snapshot: refined,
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
#[implement(
    ITfTextInputProcessorEx,
    ITfKeyEventSink,
    ITfCompositionSink,
    ITfTextLayoutSink
)]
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
        end_ui_element(&self.state);
        let mut st = self.state.borrow_mut();
        st.unadvise_layout_sink();
        if let Some(tm) = st.thread_mgr.take() {
            if let Ok(keystroke_mgr) = tm.cast::<ITfKeystrokeMgr>() {
                unsafe {
                    let _ = keystroke_mgr.UnadviseKeyEventSink(st.client_id);
                }
            }
        }
        st.composition = None;
        st.is_composing = false;
        st.mode = InputMode::Idle;
        st.last_context = None;
        st.last_comp_sink = None;
        st.last_snapshot = None;
        st.last_owner_hwnd = None;
        st.hide_native_popup();
        st.candwin = None;
        st.ui_element = None;
        *st.ui_action_cb.borrow_mut() = None;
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
            st.mode = InputMode::Idle;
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
            hide_all_ui(&self.state);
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
        let wants = map_virtual_key(wparam.0, mods, st.is_composing, st.mode).is_some();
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
            let Some(action) = map_virtual_key(wparam.0, mods, st.is_composing, st.mode) else {
                return Ok(FALSE);
            };
            (action, st.client_id)
        };

        let comp_sink: ITfCompositionSink = self.to_interface();
        let layout_sink_unk: IUnknown = self.to_interface();
        let snapshot = {
            let mut st = self.state.borrow_mut();
            st.ensure_layout_sink(context, &layout_sink_unk);
            let snap = st.bridge.process_key_fast(action, false);
            if let Some(ref s) = snap {
                st.is_composing = !s.raw_display.is_empty();
                st.mode = s.mode;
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
        if let Ok(mut st) = self.state.try_borrow_mut() {
            let was_composing = st.is_composing || st.composition.is_some();
            st.composition = None;
            st.is_composing = false;
            st.mode = InputMode::Idle;
            if was_composing {
                let _ = st.bridge.process_key(KeyAction::Escape, false);
            }
        }
        hide_all_ui(&self.state);
        Ok(())
    }
}

impl ITfTextLayoutSink_Impl for TigerTextService_Impl {
    fn OnLayoutChange(
        &self,
        pic: Option<&ITfContext>,
        _lcode: TfLayoutCode,
        pview: Option<&ITfContextView>,
    ) -> Result<()> {
        let Some(context) = pic else {
            return Ok(());
        };
        let req = {
            let Ok(st) = self.state.try_borrow() else {
                return Ok(());
            };
            if !st.is_composing || st.host_renders_ui || st.composition.is_none() {
                return Ok(());
            }
            Some((st.client_id, pview.cloned()))
        };

        if let Some((client_id, view_opt)) = req {
            let session: ITfEditSession = LayoutRepositionEditSession {
                state: Rc::clone(&self.state),
                context: context.clone(),
                view: view_opt,
            }
            .into();
            unsafe {
                let _ = context.RequestEditSession(
                    client_id,
                    &session,
                    TF_ES_ASYNCDONTCARE | TF_ES_READ,
                );
            }
        }
        Ok(())
    }
}

/// Read-only edit session triggered by `ITfTextLayoutSink::OnLayoutChange` to reposition the
/// candidate popup once asynchronous XAML / UWP / Electron layout completes.
#[implement(ITfEditSession)]
struct LayoutRepositionEditSession {
    state: Rc<RefCell<ServiceState>>,
    context: ITfContext,
    view: Option<ITfContextView>,
}

impl ITfEditSession_Impl for LayoutRepositionEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        let Ok(mut st) = self.state.try_borrow_mut() else {
            return Ok(());
        };
        if !st.is_composing || st.host_renders_ui {
            return Ok(());
        }
        let Some(snapshot) = st.last_snapshot.clone() else {
            return Ok(());
        };
        if !CandWinLayout::should_show(&snapshot) {
            return Ok(());
        }

        let view = self
            .view
            .clone()
            .or_else(|| unsafe { self.context.GetActiveView() }.ok());
        let owner = resolve_same_process_owner(view.as_ref()).or(st.last_owner_hwnd);
        let range = st
            .composition
            .as_ref()
            .and_then(|c| unsafe { c.GetRange() }.ok());
        let anchor = resolve_anchor_rect(
            ec,
            view.as_ref(),
            range.as_ref(),
            owner,
            Some(st.last_anchor_rect),
        );

        if anchor != st.last_anchor_rect || owner != st.last_owner_hwnd {
            st.show_native_popup(anchor, owner, &snapshot, &self.state);
        }
        Ok(())
    }
}

/// Edit session applying `SessionSnapshot` (committed text or preedit string)
/// to the active TSF document context and syncing the candidate popup / TSF UIElement.
#[implement(ITfEditSession)]
struct CompositionEditSession {
    state: Rc<RefCell<ServiceState>>,
    context: ITfContext,
    comp_sink: ITfCompositionSink,
    snapshot: SessionSnapshot,
    is_refinement: bool,
}

enum PostEditUiAction {
    Show {
        anchor: ScreenRect,
        owner: Option<HWND>,
        start_poll: bool,
    },
    Hide,
}

impl ITfEditSession_Impl for CompositionEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        {
            let Ok(st) = self.state.try_borrow() else {
                return Ok(());
            };
            if self.is_refinement
                && (!st.is_composing || st.latest_revision != self.snapshot.revision)
            {
                return Ok(());
            }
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
                let existing_comp = {
                    let Ok(mut st) = self.state.try_borrow_mut() else {
                        return Ok(());
                    };
                    let comp = st.composition.take();
                    if comp.is_some() {
                        st.is_composing = false;
                    }
                    comp
                };
                if let Some(comp) = existing_comp {
                    if let Ok(range) = unsafe { comp.GetRange() } {
                        let utf16: Vec<u16> = committed.encode_utf16().collect();
                        unsafe {
                            let _ = range.SetText(ec, 0, &utf16);
                        }
                    }
                    // `self.state` borrow is dropped before `EndComposition` to prevent COM reentrancy panics.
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
        let post_action = if has_preedit {
            let (was_composing, needs_comp) = {
                let Ok(st) = self.state.try_borrow() else {
                    return Ok(());
                };
                (st.is_composing, st.composition.is_none())
            };
            if needs_comp {
                if let (Ok(insert), Ok(ctx_comp)) = (
                    self.context.cast::<ITfInsertAtSelection>(),
                    self.context.cast::<ITfContextComposition>(),
                ) {
                    if let Ok(range) =
                        unsafe { insert.InsertTextAtSelection(ec, TF_IAS_QUERYONLY, &[]) }
                    {
                        // `self.state` borrow is dropped before `StartComposition` to prevent COM reentrancy panics.
                        if let Ok(comp) = unsafe {
                            ctx_comp.StartComposition(ec, &range, &self.comp_sink)
                        } {
                            if let Ok(mut st) = self.state.try_borrow_mut() {
                                st.composition = Some(comp);
                            }
                        }
                    }
                }
            }

            let active_comp = {
                let Ok(st) = self.state.try_borrow() else {
                    return Ok(());
                };
                st.composition.clone()
            };

            let mut active_range = None;
            if let Some(comp) = active_comp {
                if let Ok(range) = unsafe { comp.GetRange() } {
                    let utf16: Vec<u16> = preedit_text.encode_utf16().collect();
                    unsafe {
                        let _ = range.SetText(ec, 0, &utf16);
                    }
                    active_range = Some(range);
                }
            }

            let view = unsafe { self.context.GetActiveView() }.ok();
            let Ok(mut st) = self.state.try_borrow_mut() else {
                return Ok(());
            };
            let owner = resolve_same_process_owner(view.as_ref()).or(st.last_owner_hwnd);
            let prev_anchor = was_composing.then_some(st.last_anchor_rect);
            let anchor = resolve_anchor_rect(
                ec,
                view.as_ref(),
                active_range.as_ref(),
                owner,
                prev_anchor,
            );

            st.is_composing = true;
            st.mode = self.snapshot.mode;
            st.last_anchor_rect = anchor;
            if owner.is_some() {
                st.last_owner_hwnd = owner;
            }
            st.last_snapshot = Some(self.snapshot.clone());

            let start_poll = self.snapshot.neural_pending
                && st.pending_neural_revision == Some(self.snapshot.revision);
            if !start_poll {
                st.stop_poll_timer();
            }

            if CandWinLayout::should_show(&self.snapshot) {
                PostEditUiAction::Show {
                    anchor,
                    owner,
                    start_poll,
                }
            } else {
                PostEditUiAction::Hide
            }
        } else {
            let existing_comp = {
                let Ok(mut st) = self.state.try_borrow_mut() else {
                    return Ok(());
                };
                let comp = st.composition.take();
                st.is_composing = false;
                st.mode = InputMode::Idle;
                st.last_snapshot = None;
                comp
            };
            if let Some(comp) = existing_comp {
                if committed_text.is_none() {
                    if let Ok(range) = unsafe { comp.GetRange() } {
                        unsafe {
                            let _ = range.SetText(ec, 0, &[]);
                        }
                    }
                }
                // `self.state` borrow is dropped before `EndComposition` to prevent COM reentrancy panics.
                unsafe {
                    let _ = comp.EndComposition(ec);
                }
            }
            PostEditUiAction::Hide
        };

        // 3. Sync UIElement & native popup strictly outside `self.state`'s mutable borrow.
        match post_action {
            PostEditUiAction::Show {
                anchor,
                owner,
                start_poll,
            } => {
                let show_native =
                    sync_ui_element_show(&self.state, Some(&self.context), &self.snapshot);
                if let Ok(mut st) = self.state.try_borrow_mut() {
                    if show_native {
                        st.show_native_popup(anchor, owner, &self.snapshot, &self.state);
                    } else if let Some(popup) = st.candwin.as_mut() {
                        popup.hide();
                    }
                    if start_poll {
                        st.start_poll_timer(&self.state);
                    }
                }
            }
            PostEditUiAction::Hide => {
                hide_all_ui(&self.state);
            }
        }

        Ok(())
    }
}

/// Resolve the host application's top-level same-process window handle so our `WS_POPUP`
/// candidate window inherits the host's Z-order band (e.g. Windows Start Menu / SearchHost)
/// without ever attaching cross-process input queues.
fn resolve_same_process_owner(view: Option<&ITfContextView>) -> Option<HWND> {
    let cur_pid = unsafe { GetCurrentProcessId() };
    let validate = |hwnd: HWND| -> Option<HWND> {
        if hwnd.is_invalid() {
            return None;
        }
        let root = unsafe {
            let ancestor = GetAncestor(hwnd, GA_ROOT);
            if ancestor.is_invalid() {
                hwnd
            } else {
                ancestor
            }
        };
        let mut pid = 0u32;
        unsafe {
            GetWindowThreadProcessId(root, Some(&mut pid));
        }
        if pid == cur_pid && unsafe { IsWindow(root).as_bool() } {
            Some(root)
        } else {
            None
        }
    };

    if let Some(v) = view {
        if let Ok(hwnd) = unsafe { v.GetWnd() } {
            if let Some(valid) = validate(hwnd) {
                return Some(valid);
            }
        }
    }
    if let Some(valid) = validate(unsafe { GetFocus() }) {
        return Some(valid);
    }
    validate(unsafe { GetForegroundWindow() })
}

fn rect_to_screen(rc: RECT) -> ScreenRect {
    ScreenRect::new(rc.left, rc.top, rc.right, rc.bottom)
}

/// Resolve the caret/composition bounding box in screen pixels with graceful fallbacks for
/// asynchronous XAML/UWP/Electron hosts that return `TS_E_NOLAYOUT` or `(0, 0, 0, 0)` on the
/// first edit session.
fn resolve_anchor_rect(
    ec: u32,
    view: Option<&ITfContextView>,
    range: Option<&ITfRange>,
    owner: Option<HWND>,
    prev_anchor: Option<ScreenRect>,
) -> ScreenRect {
    // 1. Primary: composition range bounding box via `ITfContextView::GetTextExt`.
    if let (Some(v), Some(r)) = (view, range) {
        let mut rc = RECT::default();
        let mut clipped = FALSE;
        if unsafe { v.GetTextExt(ec, r, &mut rc, &mut clipped) }.is_ok() {
            let s = rect_to_screen(rc);
            if !s.is_empty() {
                return s;
            }
        }

        // 2. Fallback: collapsed start anchor (often laid out even before newly inserted text).
        if let Ok(cloned) = unsafe { r.Clone() } {
            if unsafe { cloned.Collapse(ec, TF_ANCHOR_START) }.is_ok() {
                let mut rc2 = RECT::default();
                let mut clipped2 = FALSE;
                if unsafe { v.GetTextExt(ec, &cloned, &mut rc2, &mut clipped2) }.is_ok() {
                    let s = rect_to_screen(rc2);
                    if !s.is_empty() {
                        return s;
                    }
                }
            }
        }
    }

    // 3. Fallback: Win32 thread caret rectangle via `GetGUIThreadInfo`.
    let mut gti = GUITHREADINFO {
        cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };
    if unsafe { GetGUIThreadInfo(0, &mut gti) }.is_ok() && !gti.hwndCaret.is_invalid() {
        let caret = rect_to_screen(gti.rcCaret);
        if !caret.is_empty() {
            let mut tl = POINT {
                x: gti.rcCaret.left,
                y: gti.rcCaret.top,
            };
            let mut br = POINT {
                x: gti.rcCaret.right,
                y: gti.rcCaret.bottom,
            };
            unsafe {
                if ClientToScreen(gti.hwndCaret, &mut tl).as_bool()
                    && ClientToScreen(gti.hwndCaret, &mut br).as_bool()
                {
                    let s = ScreenRect::new(tl.x, tl.y, br.x, br.y);
                    if !s.is_empty() {
                        return s;
                    }
                }
            }
        }
    }

    // 4. Keep the last valid anchor during an active composition rather than jumping.
    if let Some(prev) = prev_anchor {
        if !prev.is_empty() {
            return prev;
        }
    }

    // 5. Fallback: document view bounding box (`GetScreenExt` — ideal for Start Menu search box).
    if let Some(v) = view {
        if let Ok(rc) = unsafe { v.GetScreenExt() } {
            let s = rect_to_screen(rc);
            if !s.is_empty() {
                let capped_bottom = if s.height() > 80 {
                    s.top.saturating_add(32)
                } else {
                    s.bottom
                };
                return ScreenRect::new(s.left, s.top, s.right, capped_bottom);
            }
        }
    }

    // 6. Fallback: owner window frame.
    if let Some(hwnd) = owner {
        let mut rc = RECT::default();
        if unsafe { GetWindowRect(hwnd, &mut rc) }.is_ok() {
            let s = rect_to_screen(rc);
            if !s.is_empty() {
                let top = s.top.saturating_add(48);
                return ScreenRect::new(
                    s.left.saturating_add(24),
                    top,
                    s.left.saturating_add(24),
                    top.saturating_add(24),
                );
            }
        }
    }

    ScreenRect::from_point(160, 160)
}

/// Concatenate segmented raw-code preedit spans into a space-separated inline composition string.
fn compose_preedit_text(snapshot: &SessionSnapshot) -> String {
    if !snapshot.preedit_segments.is_empty() {
        let mut out = String::new();
        for seg in &snapshot.preedit_segments {
            if seg.display.is_empty() {
                continue;
            }
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&seg.display);
        }
        out
    } else {
        snapshot.raw_display.clone()
    }
}
