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
    ITfCandidateListUIElementBehavior, ITfComposition, ITfCompositionSink, ITfCompositionSink_Impl,
    ITfContext, ITfContextComposition, ITfContextView, ITfEditSession, ITfEditSession_Impl,
    ITfInsertAtSelection, ITfKeyEventSink, ITfKeyEventSink_Impl, ITfKeystrokeMgr, ITfRange,
    ITfSource, ITfTextInputProcessorEx, ITfTextInputProcessorEx_Impl, ITfTextInputProcessor_Impl,
    ITfTextLayoutSink, ITfTextLayoutSink_Impl, ITfThreadMgr, ITfUIElement, ITfUIElementMgr,
    TfLayoutCode, INSERT_TEXT_AT_SELECTION_FLAGS, TF_ANCHOR_START, TF_ES_ASYNCDONTCARE, TF_ES_READ,
    TF_ES_READWRITE, TF_IAS_QUERYONLY, TF_INVALID_COOKIE,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetAncestor, GetForegroundWindow, GetGUIThreadInfo, GetWindowRect, GetWindowThreadProcessId,
    IsWindow, GA_ROOT, GUITHREADINFO,
};

use crate::client::DaemonBridge;
use crate::composition::{collapse_caret_to_end, compose_preedit_text, query_surrounding_left};
use crate::key_map::{map_virtual_key, query_modifiers, VK_BACK};
use crate::ui_element::{
    CandidateUiAction, CandidateUiData, TigerCandidateListUIElement, UiActionCallback,
};
use crate::ComObjectGuard;

const REFINED_POLL_INTERVAL_MS: u32 = 12;
const MAX_REFINED_POLL_TICKS: u16 = 125;

fn is_modifier_only_vk(vk: u16) -> bool {
    matches!(vk, 0x10..=0x12 | 0x14 | 0x5B | 0x5C | 0xA0..=0xA5)
}

struct ServiceState {
    thread_mgr: Option<ITfThreadMgr>,
    client_id: u32,
    composition: Option<ITfComposition>,
    bridge: DaemonBridge,
    candwin: Option<CandidatePopup>,
    is_composing: bool,
    has_recent_commit: bool,
    last_synced_left: String,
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
    ui_data: Rc<RefCell<CandidateUiData>>,
    ui_action_cb: UiActionCallback,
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
            has_recent_commit: false,
            last_synced_left: String::new(),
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

    fn ensure_popup_created(&mut self, owner: Option<HWND>, state_rc: &Rc<RefCell<ServiceState>>) {
        if self.candwin.is_none() {
            if let Ok(mut popup) =
                CandidatePopup::new_with_owner(CandWinTheme::system_default(), owner)
            {
                let weak = Rc::downgrade(state_rc);
                popup.set_poll_timer_callback(move || on_refined_poll_tick(&weak));
                self.candwin = Some(popup);
            }
        }
    }

    fn start_poll_timer(&mut self, state_rc: &Rc<RefCell<ServiceState>>) {
        self.ensure_popup_created(self.last_owner_hwnd, state_rc);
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
        let weak = Rc::downgrade(state_rc);
        *self.ui_action_cb.borrow_mut() = Some(Box::new(move |action| {
            on_ui_element_action(&weak, action);
        }));
        let behavior: ITfCandidateListUIElementBehavior = TigerCandidateListUIElement::new(
            Rc::clone(&self.ui_data),
            Rc::clone(&self.ui_action_cb),
        )
        .into();
        let elem: ITfUIElement = behavior.into();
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

fn request_composition_session(
    state: &Rc<RefCell<ServiceState>>,
    client_id: u32,
    context: &ITfContext,
    comp_sink: ITfCompositionSink,
    snapshot: SessionSnapshot,
    is_refinement: bool,
) {
    let session: ITfEditSession = CompositionEditSession {
        _guard: ComObjectGuard::new(),
        state: Rc::clone(state),
        context: context.clone(),
        comp_sink,
        snapshot,
        is_refinement,
    }
    .into();
    unsafe {
        let _ = context.RequestEditSession(client_id, &session, TF_ES_ASYNCDONTCARE | TF_ES_READWRITE);
    }
}

/// Sync candidate list with `ITfUIElementMgr` while `state_rc` is NOT borrowed.
fn sync_ui_element_show(
    state_rc: &Rc<RefCell<ServiceState>>,
    context: Option<&ITfContext>,
    snapshot: &SessionSnapshot,
) -> bool {
    let doc_mgr = context.and_then(|c| unsafe { c.GetDocumentMgr() }.ok());
    let (ui_mgr_opt, ui_elem, existing_id, prev_host_renders) = {
        let Ok(mut st) = state_rc.try_borrow_mut() else { return true };
        if let Ok(mut data) = st.ui_data.try_borrow_mut() {
            data.update_from_snapshot(doc_mgr, snapshot);
        }
        let ui_mgr = st.thread_mgr.as_ref().and_then(|tm| tm.cast::<ITfUIElementMgr>().ok());
        let elem = st.ensure_ui_element(state_rc);
        (ui_mgr, elem, st.ui_element_id, st.host_renders_ui)
    };

    let Some(ui_mgr) = ui_mgr_opt else { return true };
    if let Some(id) = existing_id {
        unsafe {
            let _ = ui_mgr.UpdateUIElement(id);
        }
        return !prev_host_renders;
    }

    let (mut pb_show, mut ui_id) = (TRUE, 0u32);
    if unsafe { ui_mgr.BeginUIElement(&ui_elem, &mut pb_show, &mut ui_id) }.is_ok() {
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

fn end_ui_element(state_rc: &Rc<RefCell<ServiceState>>) {
    let (ui_mgr_opt, existing_id) = {
        let Ok(mut st) = state_rc.try_borrow_mut() else { return };
        let id = st.ui_element_id.take();
        st.host_renders_ui = false;
        if let Ok(mut data) = st.ui_data.try_borrow_mut() {
            data.clear();
        }
        (st.thread_mgr.as_ref().and_then(|tm| tm.cast::<ITfUIElementMgr>().ok()), id)
    };
    if let (Some(ui_mgr), Some(id)) = (ui_mgr_opt, existing_id) {
        unsafe {
            let _ = ui_mgr.EndUIElement(id);
        }
    }
}

fn hide_all_ui(state_rc: &Rc<RefCell<ServiceState>>) {
    if let Ok(mut st) = state_rc.try_borrow_mut() {
        st.hide_native_popup();
        st.last_snapshot = None;
    }
    end_ui_element(state_rc);
}

fn on_ui_element_action(weak_state: &Weak<RefCell<ServiceState>>, ui_action: CandidateUiAction) {
    let Some(state_rc) = weak_state.upgrade() else { return };
    let key_action = match ui_action {
        CandidateUiAction::Select(index) => KeyAction::SelectCandidate { index },
        CandidateUiAction::Abort => KeyAction::Escape,
    };

    let edit_request = {
        let Ok(mut st) = state_rc.try_borrow_mut() else { return };
        if !st.is_composing {
            return;
        }
        let Some(snapshot) = st.bridge.process_key_fast(key_action, false) else { return };
        st.is_composing = !snapshot.raw_display.is_empty();
        st.has_recent_commit =
            snapshot.committed.as_deref().is_some_and(|c| !c.is_empty()) && !st.is_composing;
        st.mode = snapshot.mode;
        st.latest_revision = snapshot.revision;
        st.clear_pending_refinement();
        st.last_context
            .clone()
            .zip(st.last_comp_sink.clone())
            .map(|(ctx, sink)| (st.client_id, ctx, sink, snapshot))
    };

    if let Some((client_id, context, comp_sink, snapshot)) = edit_request {
        request_composition_session(&state_rc, client_id, &context, comp_sink, snapshot, false);
    }
}

fn on_refined_poll_tick(weak_state: &Weak<RefCell<ServiceState>>) {
    let Some(state_rc) = weak_state.upgrade() else { return };

    let edit_request = {
        let Ok(mut st) = state_rc.try_borrow_mut() else { return };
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

        let Some(refined) = st.bridge.poll_refined(rev) else { return };
        st.clear_pending_refinement();
        if refined.revision != st.latest_revision {
            return;
        }
        st.is_composing = !refined.raw_display.is_empty();
        st.mode = refined.mode;
        st.last_snapshot = Some(refined.clone());

        Some((
            st.client_id,
            st.last_context.clone(),
            st.last_comp_sink.clone(),
            st.last_anchor_rect,
            st.last_owner_hwnd,
            refined,
        ))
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

    if let (Some(context), Some(comp_sink)) = (ctx_opt, comp_sink_opt) {
        request_composition_session(&state_rc, client_id, &context, comp_sink, refined, true);
    }
}

#[implement(ITfTextInputProcessorEx, ITfKeyEventSink, ITfCompositionSink, ITfTextLayoutSink)]
pub struct TigerTextService {
    _guard: ComObjectGuard,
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
            _guard: ComObjectGuard::new(),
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
            if let Ok(km) = tm.cast::<ITfKeystrokeMgr>() {
                unsafe {
                    let _ = km.UnadviseKeyEventSink(st.client_id);
                }
            }
        }
        st.composition = None;
        st.is_composing = false;
        st.has_recent_commit = false;
        st.last_synced_left.clear();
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
        let Some(tm) = ptim else { return Ok(()) };
        {
            let mut st = self.state.borrow_mut();
            st.thread_mgr = Some(tm.clone());
            st.client_id = tid;
            st.composition = None;
            st.is_composing = false;
            st.has_recent_commit = false;
            st.last_synced_left.clear();
            st.mode = InputMode::Idle;
        }
        if let Ok(km) = tm.cast::<ITfKeystrokeMgr>() {
            let sink: ITfKeyEventSink = self.to_interface();
            unsafe { km.AdviseKeyEventSink(tid, &sink, true)? };
        }
        Ok(())
    }
}

impl ITfKeyEventSink_Impl for TigerTextService_Impl {
    fn OnSetFocus(&self, fforeground: BOOL) -> Result<()> {
        if !fforeground.as_bool() {
            if let Ok(mut st) = self.state.try_borrow_mut() {
                st.has_recent_commit = false;
            }
            hide_all_ui(&self.state);
        }
        Ok(())
    }

    fn OnTestKeyDown(&self, _pic: Option<&ITfContext>, wparam: WPARAM, _l: LPARAM) -> Result<BOOL> {
        let vk = (wparam.0 & 0xFFFF) as u16;
        let mods = query_modifiers();
        let (wants, clear_recent_commit) = {
            let st = self.state.borrow();
            if !st.bridge.can_attempt_call() {
                (false, st.has_recent_commit && !is_modifier_only_vk(vk))
            } else if !st.is_composing
                && st.has_recent_commit
                && vk == VK_BACK
                && !mods.ctrl
                && !mods.alt
            {
                (true, false)
            } else {
                let mapped = map_virtual_key(wparam.0, mods, st.is_composing, st.mode).is_some();
                let clear = !mapped && !st.is_composing && st.has_recent_commit && !is_modifier_only_vk(vk);
                (mapped, clear)
            }
        };
        if clear_recent_commit {
            if let Ok(mut st) = self.state.try_borrow_mut() {
                st.has_recent_commit = false;
            }
        }
        Ok(if wants { TRUE } else { FALSE })
    }

    fn OnKeyDown(&self, pic: Option<&ITfContext>, wparam: WPARAM, _l: LPARAM) -> Result<BOOL> {
        let Some(context) = pic else { return Ok(FALSE) };
        let vk = (wparam.0 & 0xFFFF) as u16;
        let mods = query_modifiers();

        let (action, client_id, was_composing) = {
            let mut st = self.state.borrow_mut();
            if !st.is_composing && vk == VK_BACK && !mods.ctrl && !mods.alt {
                if st.has_recent_commit {
                    st.has_recent_commit = false;
                    let _ = st.bridge.process_key_fast(KeyAction::Backspace, false);
                }
                return Ok(FALSE);
            }
            let Some(a) = map_virtual_key(wparam.0, mods, st.is_composing, st.mode) else {
                if !st.is_composing && !is_modifier_only_vk(vk) {
                    st.has_recent_commit = false;
                }
                return Ok(FALSE);
            };
            (a, st.client_id, st.is_composing)
        };

        // Sync host left context when entering composition from idle (before borrowing `self.state`).
        let surrounding_left = (!was_composing).then(|| query_surrounding_left(client_id, context)).flatten();

        let comp_sink: ITfCompositionSink = self.to_interface();
        let layout_sink_unk: IUnknown = self.to_interface();
        let snapshot = {
            let mut st = self.state.borrow_mut();
            st.ensure_layout_sink(context, &layout_sink_unk);
            if let Some(left) = surrounding_left {
                if left != st.last_synced_left && st.bridge.sync_context(left.clone()) {
                    st.last_synced_left = left;
                }
            }
            let snap = st.bridge.process_key_fast(action, false);
            if let Some(ref s) = snap {
                st.is_composing = !s.raw_display.is_empty();
                st.has_recent_commit =
                    s.committed.as_deref().is_some_and(|c| !c.is_empty()) && !st.is_composing;
                if let Some(ref committed) = s.committed {
                    if !committed.is_empty() {
                        st.last_synced_left.clear();
                    }
                }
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

        let Some(snapshot) = snapshot else { return Ok(FALSE) };
        request_composition_session(&self.state, client_id, context, comp_sink, snapshot, false);
        Ok(TRUE)
    }

    fn OnTestKeyUp(&self, _: Option<&ITfContext>, _: WPARAM, _: LPARAM) -> Result<BOOL> { Ok(FALSE) }
    fn OnKeyUp(&self, _: Option<&ITfContext>, _: WPARAM, _: LPARAM) -> Result<BOOL> { Ok(FALSE) }
    fn OnPreservedKey(&self, _: Option<&ITfContext>, _: *const GUID) -> Result<BOOL> { Ok(FALSE) }
}

impl ITfCompositionSink_Impl for TigerTextService_Impl {
    fn OnCompositionTerminated(&self, _ec: u32, _comp: Option<&ITfComposition>) -> Result<()> {
        if let Ok(mut st) = self.state.try_borrow_mut() {
            let was_composing = st.is_composing || st.composition.is_some();
            st.composition = None;
            st.is_composing = false;
            st.has_recent_commit = false;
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
        let Some(context) = pic else { return Ok(()) };
        let req = self.state.try_borrow().ok().and_then(|st| {
            (st.is_composing && !st.host_renders_ui && st.composition.is_some())
                .then(|| (st.client_id, pview.cloned()))
        });
        if let Some((client_id, view)) = req {
            let session: ITfEditSession = LayoutRepositionEditSession {
                _guard: ComObjectGuard::new(),
                state: Rc::clone(&self.state),
                context: context.clone(),
                view,
            }
            .into();
            unsafe {
                let _ = context.RequestEditSession(client_id, &session, TF_ES_ASYNCDONTCARE | TF_ES_READ);
            }
        }
        Ok(())
    }
}

#[implement(ITfEditSession)]
struct LayoutRepositionEditSession {
    _guard: ComObjectGuard,
    state: Rc<RefCell<ServiceState>>,
    context: ITfContext,
    view: Option<ITfContextView>,
}

impl ITfEditSession_Impl for LayoutRepositionEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        let Ok(mut st) = self.state.try_borrow_mut() else { return Ok(()) };
        if !st.is_composing || st.host_renders_ui {
            return Ok(());
        }
        let Some(snapshot) = st.last_snapshot.clone() else { return Ok(()) };
        if !CandWinLayout::should_show(&snapshot) {
            return Ok(());
        }

        let view = self.view.clone().or_else(|| unsafe { self.context.GetActiveView() }.ok());
        let owner = resolve_same_process_owner(view.as_ref()).or(st.last_owner_hwnd);
        let range = st.composition.as_ref().and_then(|c| unsafe { c.GetRange() }.ok());
        let anchor = resolve_anchor_rect(ec, view.as_ref(), range.as_ref(), owner, Some(st.last_anchor_rect));
        if anchor != st.last_anchor_rect || owner != st.last_owner_hwnd {
            st.show_native_popup(anchor, owner, &snapshot, &self.state);
        }
        Ok(())
    }
}

#[implement(ITfEditSession)]
struct CompositionEditSession {
    _guard: ComObjectGuard,
    state: Rc<RefCell<ServiceState>>,
    context: ITfContext,
    comp_sink: ITfCompositionSink,
    snapshot: SessionSnapshot,
    is_refinement: bool,
}

impl ITfEditSession_Impl for CompositionEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        {
            let Ok(st) = self.state.try_borrow() else { return Ok(()) };
            if self.is_refinement && (!st.is_composing || st.latest_revision != self.snapshot.revision) {
                return Ok(());
            }
        }

        let preedit_text = compose_preedit_text(&self.snapshot);
        let committed_text = (!self.is_refinement).then_some(self.snapshot.committed.as_deref()).flatten();
        let has_preedit = !preedit_text.is_empty() && self.snapshot.mode != InputMode::Idle;

        if let Some(committed) = committed_text.filter(|s| !s.is_empty()) {
            let existing_comp = {
                let Ok(mut st) = self.state.try_borrow_mut() else { return Ok(()) };
                let comp = st.composition.take();
                if comp.is_some() {
                    st.is_composing = false;
                }
                comp
            };
            let utf16: Vec<u16> = committed.encode_utf16().collect();
            if let Some(comp) = existing_comp {
                if let Ok(range) = unsafe { comp.GetRange() } {
                    let _ = unsafe { range.SetText(ec, 0, &utf16) };
                    unsafe { collapse_caret_to_end(ec, &self.context, &range) };
                }
                // Drop `self.state` borrow before `EndComposition` to prevent COM reentrancy panics.
                let _ = unsafe { comp.EndComposition(ec) };
            } else if let Ok(insert) = self.context.cast::<ITfInsertAtSelection>() {
                if let Ok(range) = unsafe {
                    insert.InsertTextAtSelection(ec, INSERT_TEXT_AT_SELECTION_FLAGS(0), &utf16)
                } {
                    unsafe { collapse_caret_to_end(ec, &self.context, &range) };
                }
            }
        }

        let show_params = if has_preedit {
            let (was_composing, needs_comp) = {
                let Ok(st) = self.state.try_borrow() else { return Ok(()) };
                (st.is_composing, st.composition.is_none())
            };
            if needs_comp {
                if let (Ok(insert), Ok(ctx_comp)) = (
                    self.context.cast::<ITfInsertAtSelection>(),
                    self.context.cast::<ITfContextComposition>(),
                ) {
                    if let Ok(range) = unsafe { insert.InsertTextAtSelection(ec, TF_IAS_QUERYONLY, &[]) } {
                        // Drop `self.state` borrow before `StartComposition` to prevent COM reentrancy panics.
                        if let Ok(comp) = unsafe { ctx_comp.StartComposition(ec, &range, &self.comp_sink) } {
                            if let Ok(mut st) = self.state.try_borrow_mut() {
                                st.composition = Some(comp);
                            }
                        }
                    }
                }
            }

            let active_comp = self.state.try_borrow().ok().and_then(|st| st.composition.clone());
            let active_range = active_comp.and_then(|comp| {
                let range = unsafe { comp.GetRange() }.ok()?;
                let utf16: Vec<u16> = preedit_text.encode_utf16().collect();
                let _ = unsafe { range.SetText(ec, 0, &utf16) };
                unsafe { collapse_caret_to_end(ec, &self.context, &range) };
                Some(range)
            });

            let view = unsafe { self.context.GetActiveView() }.ok();
            let Ok(mut st) = self.state.try_borrow_mut() else { return Ok(()) };
            let owner = resolve_same_process_owner(view.as_ref()).or(st.last_owner_hwnd);
            let prev_anchor = was_composing.then_some(st.last_anchor_rect);
            let anchor = resolve_anchor_rect(ec, view.as_ref(), active_range.as_ref(), owner, prev_anchor);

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
            CandWinLayout::should_show(&self.snapshot).then_some((anchor, owner, start_poll))
        } else {
            let existing_comp = {
                let Ok(mut st) = self.state.try_borrow_mut() else { return Ok(()) };
                st.is_composing = false;
                st.mode = InputMode::Idle;
                st.last_snapshot = None;
                st.composition.take()
            };
            if let Some(comp) = existing_comp {
                if committed_text.is_none() {
                    if let Ok(range) = unsafe { comp.GetRange() } {
                        let _ = unsafe { range.SetText(ec, 0, &[]) };
                        unsafe { collapse_caret_to_end(ec, &self.context, &range) };
                    }
                }
                let _ = unsafe { comp.EndComposition(ec) };
            }
            None
        };

        if let Some((anchor, owner, start_poll)) = show_params {
            let show_native = sync_ui_element_show(&self.state, Some(&self.context), &self.snapshot);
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
        } else {
            hide_all_ui(&self.state);
        }
        Ok(())
    }
}

fn resolve_same_process_owner(view: Option<&ITfContextView>) -> Option<HWND> {
    let cur_pid = unsafe { GetCurrentProcessId() };
    let validate = |hwnd: HWND| -> Option<HWND> {
        if hwnd.is_invalid() {
            return None;
        }
        let root = unsafe {
            let ancestor = GetAncestor(hwnd, GA_ROOT);
            if ancestor.is_invalid() { hwnd } else { ancestor }
        };
        let mut pid = 0u32;
        unsafe { GetWindowThreadProcessId(root, Some(&mut pid)) };
        (pid == cur_pid && unsafe { IsWindow(root).as_bool() }).then_some(root)
    };

    view.and_then(|v| unsafe { v.GetWnd() }.ok().and_then(validate))
        .or_else(|| validate(unsafe { GetFocus() }))
        .or_else(|| validate(unsafe { GetForegroundWindow() }))
}

fn rect_to_screen(rc: RECT) -> ScreenRect {
    ScreenRect::new(rc.left, rc.top, rc.right, rc.bottom)
}

fn query_text_ext(ec: u32, view: &ITfContextView, range: &ITfRange) -> Option<ScreenRect> {
    let (mut rc, mut clipped) = (RECT::default(), FALSE);
    unsafe { view.GetTextExt(ec, range, &mut rc, &mut clipped).ok()? };
    let s = rect_to_screen(rc);
    (!s.is_empty()).then_some(s)
}

fn resolve_anchor_rect(
    ec: u32,
    view: Option<&ITfContextView>,
    range: Option<&ITfRange>,
    owner: Option<HWND>,
    prev_anchor: Option<ScreenRect>,
) -> ScreenRect {
    if let (Some(v), Some(r)) = (view, range) {
        if let Some(s) = query_text_ext(ec, v, r) {
            return s;
        }
        if let Ok(cloned) = unsafe { r.Clone() } {
            if unsafe { cloned.Collapse(ec, TF_ANCHOR_START) }.is_ok() {
                if let Some(s) = query_text_ext(ec, v, &cloned) {
                    return s;
                }
            }
        }
    }

    let mut gti = GUITHREADINFO {
        cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };
    if unsafe { GetGUIThreadInfo(0, &mut gti) }.is_ok()
        && !gti.hwndCaret.is_invalid()
        && !rect_to_screen(gti.rcCaret).is_empty()
    {
        let mut tl = POINT { x: gti.rcCaret.left, y: gti.rcCaret.top };
        let mut br = POINT { x: gti.rcCaret.right, y: gti.rcCaret.bottom };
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

    if let Some(prev) = prev_anchor.filter(|p| !p.is_empty()) {
        return prev;
    }

    if let Some(v) = view {
        if let Ok(rc) = unsafe { v.GetScreenExt() } {
            let s = rect_to_screen(rc);
            if !s.is_empty() {
                let bottom = if s.height() > 80 { s.top.saturating_add(32) } else { s.bottom };
                return ScreenRect::new(s.left, s.top, s.right, bottom);
            }
        }
    }

    if let Some(hwnd) = owner {
        let mut rc = RECT::default();
        if unsafe { GetWindowRect(hwnd, &mut rc) }.is_ok() {
            let s = rect_to_screen(rc);
            if !s.is_empty() {
                let (left, top) = (s.left.saturating_add(24), s.top.saturating_add(48));
                return ScreenRect::new(left, top, left, top.saturating_add(24));
            }
        }
    }

    ScreenRect::from_point(160, 160)
}
