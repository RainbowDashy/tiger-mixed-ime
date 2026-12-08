#![cfg(windows)]

use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};

use tiger_candwin::{CandWinLayout, CandWinTheme, CandidatePopup, ScreenRect};
use tiger_types::{InputMode, KeyAction, SessionSnapshot};
use windows::core::{IUnknown, IUnknownImpl, Interface, Result, GUID};
use windows::Win32::Foundation::{BOOL, E_UNEXPECTED, FALSE, HWND, LPARAM, POINT, RECT, TRUE, WPARAM};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::System::Threading::GetCurrentProcessId;
use windows::Win32::UI::Input::KeyboardAndMouse::GetFocus;
use windows::Win32::UI::TextServices::{
    ITfCandidateListUIElementBehavior, ITfComposition, ITfCompositionSink,
    ITfCompositionSink_Impl, ITfCompositionSink_Vtbl, ITfContext, ITfContextComposition,
    ITfContextView, ITfEditSession, ITfEditSession_Impl, ITfEditSession_Vtbl, ITfInsertAtSelection,
    ITfKeyEventSink, ITfKeyEventSink_Impl, ITfKeyEventSink_Vtbl, ITfKeystrokeMgr, ITfRange,
    ITfSource, ITfTextInputProcessorEx, ITfTextInputProcessorEx_Impl, ITfTextInputProcessorEx_Vtbl,
    ITfTextInputProcessor_Impl, ITfTextLayoutSink, ITfTextLayoutSink_Impl, ITfTextLayoutSink_Vtbl,
    ITfThreadMgr, ITfUIElement, ITfUIElementMgr, TfLayoutCode, INSERT_TEXT_AT_SELECTION_FLAGS,
    TF_ANCHOR_START, TF_ES_ASYNCDONTCARE, TF_ES_READ, TF_ES_READWRITE, TF_IAS_QUERYONLY,
    TF_INVALID_COOKIE,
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
use crate::ActiveSessionGuard;

const REFINED_POLL_INTERVAL_MS: u32 = 12;
const MAX_REFINED_POLL_TICKS: u16 = 125;

fn is_modifier_only_vk(vk: u16) -> bool {
    matches!(vk, 0x10..=0x12 | 0x14 | 0x5B | 0x5C | 0xA0..=0xA5)
}

/// STA cell wrapping `ServiceState` with a deferred-deactivation flag (for reentrant `Deactivate`)
/// and a non-owning pointer back to `TigerTextService_Impl` (avoiding strong COM self-cycles).
struct ServiceCell {
    inner: RefCell<ServiceState>,
    deactivate_pending: Cell<bool>,
    service_ptr: Cell<*const TigerTextService_Impl>,
}

impl ServiceCell {
    fn new() -> Self {
        Self {
            inner: RefCell::new(ServiceState::new()),
            deactivate_pending: Cell::new(false),
            service_ptr: Cell::new(std::ptr::null()),
        }
    }

    fn with_ref<R>(cell: &Rc<Self>, f: impl FnOnce(&ServiceState) -> R) -> Option<R> {
        let out = {
            let Ok(st) = cell.inner.try_borrow() else { return None };
            f(&st)
        };
        if cell.deactivate_pending.get() {
            deactivate_service(cell);
        }
        Some(out)
    }

    fn with_mut<R>(cell: &Rc<Self>, f: impl FnOnce(&mut ServiceState) -> R) -> Option<R> {
        let out = {
            let Ok(mut st) = cell.inner.try_borrow_mut() else { return None };
            f(&mut st)
        };
        if cell.deactivate_pending.get() {
            deactivate_service(cell);
        }
        Some(out)
    }

    fn upgrade_comp_sink(&self) -> Option<ITfCompositionSink> {
        if self.deactivate_pending.get() {
            return None;
        }
        let ptr = self.service_ptr.get();
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `service_ptr` is set in `ActivateEx`, cleared in `Deactivate` and
        // `TigerTextService::drop`, and all TSF callbacks run on the single creator STA thread.
        Some(unsafe { (*ptr).to_interface() })
    }
}

struct ServiceState {
    thread_mgr: Option<ITfThreadMgr>,
    client_id: u32,
    /// Active TSF composition paired with the raw `ITfContext` pointer that owns it.
    composition: Option<(usize, ITfComposition)>,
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
    // Kept last in `ServiceState` so active-session pin outlives all other state fields on drop.
    active_session: Option<ActiveSessionGuard>,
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
            active_session: None,
        }
    }

    fn is_active(&self) -> bool {
        self.active_session.is_some() && self.thread_mgr.is_some()
    }

    fn clear_pending_refinement_flags(&mut self) {
        self.pending_neural_revision = None;
        self.pending_poll_ticks = 0;
    }

    fn ensure_ui_element(&mut self, state_rc: &Rc<ServiceCell>) -> ITfUIElement {
        if let Some(elem) = &self.ui_element {
            return elem.clone();
        }
        let weak = Rc::downgrade(state_rc);
        if let Ok(mut cb) = self.ui_action_cb.try_borrow_mut() {
            *cb = Some(Rc::new(move |action| {
                on_ui_element_action(&weak, action);
            }));
        }
        let behavior: ITfCandidateListUIElementBehavior = TigerCandidateListUIElement::new(
            Rc::clone(&self.ui_data),
            Rc::clone(&self.ui_action_cb),
        )
        .into();
        let elem: ITfUIElement = behavior.into();
        self.ui_element = Some(elem.clone());
        elem
    }

    fn take_layout_sink(&mut self) -> (Option<ITfContext>, u32) {
        (
            self.layout_sink_context.take(),
            std::mem::replace(&mut self.layout_sink_cookie, TF_INVALID_COOKIE),
        )
    }
}

/// Run a `CandidatePopup` Win32 operation strictly outside any `ServiceCell` borrow so synchronous
/// Win32 hooks (`WH_CBT`, `WH_CALLWNDPROC`, `SetWinEventHook`, `WM_PAINT`) cannot observe a borrowed
/// `RefCell` or block a reentrant `Deactivate()`.
fn with_popup(
    state_rc: &Rc<ServiceCell>,
    create_with_owner: Option<Option<HWND>>,
    f: impl FnOnce(&mut CandidatePopup),
) {
    let taken = ServiceCell::with_mut(state_rc, |st| {
        if !st.is_active() {
            return None;
        }
        Some(st.candwin.take())
    })
    .flatten();
    let Some(mut popup_opt) = taken else { return };

    if popup_opt.is_none() {
        if let Some(owner) = create_with_owner {
            if let Ok(mut popup) =
                CandidatePopup::new_with_owner(CandWinTheme::system_default(), owner)
            {
                let weak = Rc::downgrade(state_rc);
                popup.set_poll_timer_callback(move || on_refined_poll_tick(&weak));
                popup_opt = Some(popup);
            }
        }
    }

    let Some(mut popup) = popup_opt else { return };
    f(&mut popup);

    let leftover = ServiceCell::with_mut(state_rc, |st| {
        if st.is_active() && st.candwin.is_none() {
            st.candwin = Some(popup);
            None
        } else {
            Some(popup)
        }
    });
    if let Some(Some(mut stale)) = leftover {
        stale.hide();
        drop(stale);
    }
}

fn stop_popup_poll_timer(state_rc: &Rc<ServiceCell>) {
    with_popup(state_rc, None, |popup| popup.stop_poll_timer());
}

fn start_popup_poll_timer(state_rc: &Rc<ServiceCell>) {
    let owner_opt = ServiceCell::with_ref(state_rc, |st| {
        st.is_active().then_some(st.last_owner_hwnd)
    })
    .flatten();
    let Some(owner) = owner_opt else { return };
    with_popup(state_rc, Some(owner), |popup| {
        popup.start_poll_timer(REFINED_POLL_INTERVAL_MS);
    });
}

fn hide_native_popup(state_rc: &Rc<ServiceCell>) {
    let _ = ServiceCell::with_mut(state_rc, |st| st.clear_pending_refinement_flags());
    with_popup(state_rc, None, |popup| popup.hide());
}

fn show_native_popup(
    state_rc: &Rc<ServiceCell>,
    anchor: ScreenRect,
    owner: Option<HWND>,
    snapshot: &SessionSnapshot,
) {
    let effective_owner = ServiceCell::with_mut(state_rc, |st| {
        if !st.is_active() {
            return None;
        }
        st.last_anchor_rect = anchor;
        if owner.is_some() {
            st.last_owner_hwnd = owner;
        }
        Some(st.last_owner_hwnd)
    })
    .flatten();
    let Some(effective_owner) = effective_owner else { return };

    if !CandWinLayout::should_show(snapshot) {
        hide_native_popup(state_rc);
        return;
    }
    with_popup(state_rc, Some(effective_owner), |popup| {
        popup.update_and_show_for_anchor(anchor, effective_owner, snapshot);
    });
}

fn unadvise_layout_sink_raw(context: Option<ITfContext>, cookie: u32) {
    if let Some(ctx) = context {
        if cookie != TF_INVALID_COOKIE {
            if let Ok(source) = ctx.cast::<ITfSource>() {
                unsafe {
                    let _ = source.UnadviseSink(cookie);
                }
            }
        }
    }
}

fn unadvise_layout_sink(state_rc: &Rc<ServiceCell>) {
    let prev = ServiceCell::with_mut(state_rc, |st| st.take_layout_sink());
    if let Some((ctx, cookie)) = prev {
        unadvise_layout_sink_raw(ctx, cookie);
    }
}

/// Register `ITfTextLayoutSink` for `context` without holding `state_rc` borrowed across COM calls.
fn ensure_layout_sink(state_rc: &Rc<ServiceCell>, context: &ITfContext, sink: &IUnknown) {
    let prev = ServiceCell::with_mut(state_rc, |st| {
        if !st.is_active() || !st.is_composing {
            return None;
        }
        let same_ctx = st
            .layout_sink_context
            .as_ref()
            .is_some_and(|existing| existing.as_raw() == context.as_raw());
        if same_ctx && st.layout_sink_cookie != TF_INVALID_COOKIE {
            return None;
        }
        Some(st.take_layout_sink())
    })
    .flatten();
    let Some((prev_ctx, prev_cookie)) = prev else { return };
    unadvise_layout_sink_raw(prev_ctx, prev_cookie);

    let Ok(source) = context.cast::<ITfSource>() else { return };
    let Ok(cookie) = (unsafe { source.AdviseSink(&ITfTextLayoutSink::IID, sink) }) else { return };

    let stale = ServiceCell::with_mut(state_rc, |st| {
        if !st.is_active() || !st.is_composing {
            (Some(context.clone()), cookie)
        } else {
            let replaced = st.take_layout_sink();
            st.layout_sink_context = Some(context.clone());
            st.layout_sink_cookie = cookie;
            replaced
        }
    });
    match stale {
        Some((ctx, ck)) => unadvise_layout_sink_raw(ctx, ck),
        None => unadvise_layout_sink_raw(Some(context.clone()), cookie),
    }
}

fn request_composition_session(
    state: &Rc<ServiceCell>,
    client_id: u32,
    context: &ITfContext,
    comp_sink: ITfCompositionSink,
    snapshot: SessionSnapshot,
    is_refinement: bool,
) {
    let session: ITfEditSession = CompositionEditSession {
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
    state_rc: &Rc<ServiceCell>,
    context: Option<&ITfContext>,
    snapshot: &SessionSnapshot,
) -> bool {
    let doc_mgr = context.and_then(|c| unsafe { c.GetDocumentMgr() }.ok());
    let setup = ServiceCell::with_mut(state_rc, |st| {
        if !st.is_active() {
            return (None, None, None, false, doc_mgr);
        }
        let prev_doc = st
            .ui_data
            .try_borrow_mut()
            .ok()
            .and_then(|mut data| data.update_from_snapshot(doc_mgr, snapshot));
        let tm = st.thread_mgr.clone();
        let elem = st.ensure_ui_element(state_rc);
        (tm, Some(elem), st.ui_element_id, st.host_renders_ui, prev_doc)
    });
    let Some((tm_opt, ui_elem_opt, existing_id, prev_host_renders, prev_doc)) = setup else {
        return true;
    };
    drop(prev_doc);

    let (Some(tm), Some(ui_elem)) = (tm_opt, ui_elem_opt) else {
        return false;
    };
    let Ok(ui_mgr) = tm.cast::<ITfUIElementMgr>() else { return true };

    if let Some(id) = existing_id {
        unsafe {
            let _ = ui_mgr.UpdateUIElement(id);
        }
        return !prev_host_renders;
    }

    let (mut pb_show, mut ui_id) = (TRUE, 0u32);
    if unsafe { ui_mgr.BeginUIElement(&ui_elem, &mut pb_show, &mut ui_id) }.is_ok() {
        let show_native = pb_show.as_bool();
        let installed = ServiceCell::with_mut(state_rc, |st| {
            if st.is_active() && st.ui_element_id.is_none() {
                st.ui_element_id = Some(ui_id);
                st.host_renders_ui = !show_native;
                true
            } else {
                false
            }
        })
        .unwrap_or(false);
        if !installed {
            unsafe {
                let _ = ui_mgr.EndUIElement(ui_id);
            }
            return false;
        }
        show_native
    } else {
        true
    }
}

fn end_ui_element(state_rc: &Rc<ServiceCell>) {
    let extracted = ServiceCell::with_mut(state_rc, |st| {
        let id = st.ui_element_id.take();
        st.host_renders_ui = false;
        let prev_doc = st.ui_data.try_borrow_mut().ok().and_then(|mut d| d.clear());
        (st.thread_mgr.clone(), id, prev_doc)
    });
    let Some((tm_opt, existing_id, prev_doc)) = extracted else { return };
    drop(prev_doc);
    if let (Some(tm), Some(id)) = (tm_opt, existing_id) {
        if let Ok(ui_mgr) = tm.cast::<ITfUIElementMgr>() {
            unsafe {
                let _ = ui_mgr.EndUIElement(id);
            }
        }
    }
}

fn hide_all_ui(state_rc: &Rc<ServiceCell>) {
    let _ = ServiceCell::with_mut(state_rc, |st| {
        st.clear_pending_refinement_flags();
        st.last_snapshot = None;
    });
    hide_native_popup(state_rc);
    end_ui_element(state_rc);
}

fn deactivate_service(state_rc: &Rc<ServiceCell>) {
    state_rc.service_ptr.set(std::ptr::null());
    // Atomically extract all COM/Win32/IPC resources under a single short borrow so external COM
    // calls (`EndUIElement`, `UnadviseSink`, `UnadviseKeyEventSink`, `DestroyWindow`) never run
    // while `state_rc` is borrowed. If currently borrowed (reentrant `Deactivate`), mark pending so
    // the enclosing `with_ref`/`with_mut` drains full cleanup immediately on borrow release.
    let cleanup = {
        let Ok(mut st) = state_rc.inner.try_borrow_mut() else {
            state_rc.deactivate_pending.set(true);
            return;
        };
        state_rc.deactivate_pending.set(false);
        let ui_element_id = st.ui_element_id.take();
        st.host_renders_ui = false;
        let prev_doc = st.ui_data.try_borrow_mut().ok().and_then(|mut d| d.clear());
        let (layout_ctx, layout_cookie) = st.take_layout_sink();
        let thread_mgr = st.thread_mgr.take();
        let client_id = std::mem::replace(&mut st.client_id, 0);
        let composition = st.composition.take();
        st.is_composing = false;
        st.has_recent_commit = false;
        st.last_synced_left.clear();
        st.mode = InputMode::Idle;
        st.latest_revision = 0;
        let last_context = st.last_context.take();
        st.last_snapshot = None;
        st.last_owner_hwnd = None;
        st.clear_pending_refinement_flags();
        let candwin = st.candwin.take();
        let ui_element = st.ui_element.take();
        if let Ok(mut cb) = st.ui_action_cb.try_borrow_mut() {
            *cb = None;
        }
        let old_bridge = std::mem::take(&mut st.bridge);
        let active_session = st.active_session.take();
        (
            ui_element_id,
            prev_doc,
            layout_ctx,
            layout_cookie,
            thread_mgr,
            client_id,
            composition,
            last_context,
            candwin,
            ui_element,
            old_bridge,
            active_session,
        )
    };

    let (
        ui_element_id,
        prev_doc,
        layout_ctx,
        layout_cookie,
        thread_mgr,
        client_id,
        composition,
        last_context,
        mut candwin,
        ui_element,
        mut old_bridge,
        active_session,
    ) = cleanup;

    if let (Some(tm), Some(id)) = (&thread_mgr, ui_element_id) {
        if let Ok(ui_mgr) = tm.cast::<ITfUIElementMgr>() {
            unsafe {
                let _ = ui_mgr.EndUIElement(id);
            }
        }
    }
    unadvise_layout_sink_raw(layout_ctx, layout_cookie);
    if let Some(tm) = thread_mgr {
        if let Ok(km) = tm.cast::<ITfKeystrokeMgr>() {
            unsafe {
                let _ = km.UnadviseKeyEventSink(client_id);
            }
        }
    }
    if let Some(popup) = candwin.as_mut() {
        popup.hide();
    }
    drop(candwin);
    drop(prev_doc);
    drop(composition);
    drop(last_context);
    drop(ui_element);
    old_bridge.destroy_session();
    drop(old_bridge);
    drop(active_session);
}

fn on_ui_element_action(weak_state: &Weak<ServiceCell>, ui_action: CandidateUiAction) {
    let Some(state_rc) = weak_state.upgrade() else { return };
    let key_action = match ui_action {
        CandidateUiAction::Select(index) => KeyAction::SelectCandidate { index },
        CandidateUiAction::Abort => KeyAction::Escape,
    };

    let extracted = ServiceCell::with_mut(&state_rc, |st| {
        if !st.is_active() || !st.is_composing {
            return None;
        }
        let snapshot = st.bridge.process_key_fast(key_action, false)?;
        st.is_composing = !snapshot.raw_display.is_empty();
        st.has_recent_commit =
            snapshot.committed.as_deref().is_some_and(|c| !c.is_empty()) && !st.is_composing;
        st.mode = snapshot.mode;
        st.latest_revision = snapshot.revision;
        st.clear_pending_refinement_flags();
        let ctx_opt = if st.is_composing {
            st.last_context.clone()
        } else {
            st.last_context.take()
        };
        Some((st.client_id, ctx_opt, snapshot, st.is_composing))
    })
    .flatten();

    let Some((client_id, ctx_opt, snapshot, still_composing)) = extracted else { return };
    stop_popup_poll_timer(&state_rc);
    if !still_composing {
        unadvise_layout_sink(&state_rc);
    }

    if let (Some(context), Some(comp_sink)) = (ctx_opt, state_rc.upgrade_comp_sink()) {
        request_composition_session(&state_rc, client_id, &context, comp_sink, snapshot, false);
    }
}

fn on_refined_poll_tick(weak_state: &Weak<ServiceCell>) {
    let Some(state_rc) = weak_state.upgrade() else { return };

    let step = ServiceCell::with_mut(&state_rc, |st| {
        if !st.is_active() {
            return (true, None);
        }
        let Some(rev) = st.pending_neural_revision else {
            return (true, None);
        };
        if !st.is_composing || st.latest_revision != rev {
            st.clear_pending_refinement_flags();
            return (true, None);
        }
        st.pending_poll_ticks = st.pending_poll_ticks.saturating_add(1);
        if st.pending_poll_ticks > MAX_REFINED_POLL_TICKS {
            st.clear_pending_refinement_flags();
            return (true, None);
        }

        let Some(refined) = st.bridge.poll_refined(rev) else {
            return (false, None);
        };
        st.clear_pending_refinement_flags();
        if refined.revision != st.latest_revision {
            return (true, None);
        }
        st.is_composing = !refined.raw_display.is_empty();
        st.mode = refined.mode;
        st.last_snapshot = Some(refined.clone());

        let ctx_opt = if st.is_composing {
            st.last_context.clone()
        } else {
            st.last_context.take()
        };
        (
            true,
            Some((
                st.client_id,
                ctx_opt,
                st.last_anchor_rect,
                st.last_owner_hwnd,
                refined,
                st.is_composing,
            )),
        )
    });

    let Some((stop_timer, edit_request)) = step else { return };
    if stop_timer {
        stop_popup_poll_timer(&state_rc);
    }
    let Some((client_id, ctx_opt, anchor, owner, refined, still_composing)) = edit_request else {
        return;
    };
    if !still_composing {
        unadvise_layout_sink(&state_rc);
    }

    if CandWinLayout::should_show(&refined) {
        let show_native = sync_ui_element_show(&state_rc, ctx_opt.as_ref(), &refined);
        if show_native {
            show_native_popup(&state_rc, anchor, owner, &refined);
        } else {
            hide_native_popup(&state_rc);
        }
    } else {
        hide_all_ui(&state_rc);
    }

    if let (Some(context), Some(comp_sink)) = (ctx_opt, state_rc.upgrade_comp_sink()) {
        request_composition_session(&state_rc, client_id, &context, comp_sink, refined, true);
    }
}

pub struct TigerTextService {
    state: Rc<ServiceCell>,
}

crate::sta_com_object! {
    pub struct TigerTextService => TigerTextService_Impl {
        0: ITfTextInputProcessorEx => ITfTextInputProcessorEx_Vtbl, -1;
        1: ITfKeyEventSink => ITfKeyEventSink_Vtbl, -2;
        2: ITfCompositionSink => ITfCompositionSink_Vtbl, -3;
        3: ITfTextLayoutSink => ITfTextLayoutSink_Vtbl, -4;
    }
}

impl Default for TigerTextService {
    fn default() -> Self {
        Self::new()
    }
}

impl TigerTextService {
    pub fn new() -> Self {
        Self {
            state: Rc::new(ServiceCell::new()),
        }
    }
}

impl Drop for TigerTextService {
    fn drop(&mut self) {
        self.state.service_ptr.set(std::ptr::null());
    }
}

impl ITfTextInputProcessor_Impl for TigerTextService_Impl {
    fn Activate(&self, ptim: Option<&ITfThreadMgr>, tid: u32) -> Result<()> {
        self.ActivateEx(ptim, tid, 0)
    }

    fn Deactivate(&self) -> Result<()> {
        deactivate_service(&self.state);
        Ok(())
    }
}

impl ITfTextInputProcessorEx_Impl for TigerTextService_Impl {
    fn ActivateEx(&self, ptim: Option<&ITfThreadMgr>, tid: u32, _dwflags: u32) -> Result<()> {
        let Some(tm) = ptim else { return Ok(()) };

        // Clean up any prior activation before re-activating so sinks/cookies cannot leak.
        let already_active = ServiceCell::with_ref(&self.state, |st| st.is_active())
            .ok_or_else(|| windows::core::Error::from(E_UNEXPECTED))?;
        if already_active {
            deactivate_service(&self.state);
        }

        let installed = ServiceCell::with_mut(&self.state, |st| {
            st.thread_mgr = Some(tm.clone());
            st.client_id = tid;
            st.composition = None;
            st.is_composing = false;
            st.has_recent_commit = false;
            st.last_synced_left.clear();
            st.mode = InputMode::Idle;
            st.latest_revision = 0;
            st.active_session.get_or_insert_with(ActiveSessionGuard::new);
            self.state.service_ptr.set(self as *const TigerTextService_Impl);
        });
        if installed.is_none() {
            return Err(E_UNEXPECTED.into());
        }

        let advise_res = (|| -> Result<()> {
            let km: ITfKeystrokeMgr = tm.cast()?;
            let sink: ITfKeyEventSink = self.to_interface();
            unsafe { km.AdviseKeyEventSink(tid, &sink, true) }
        })();
        if let Err(err) = advise_res {
            deactivate_service(&self.state);
            return Err(err);
        }
        Ok(())
    }
}

impl ITfKeyEventSink_Impl for TigerTextService_Impl {
    fn OnSetFocus(&self, fforeground: BOOL) -> Result<()> {
        if !fforeground.as_bool() {
            let _ = ServiceCell::with_mut(&self.state, |st| {
                st.has_recent_commit = false;
            });
            unadvise_layout_sink(&self.state);
            hide_all_ui(&self.state);
        }
        Ok(())
    }

    fn OnTestKeyDown(&self, _pic: Option<&ITfContext>, wparam: WPARAM, _l: LPARAM) -> Result<BOOL> {
        let vk = (wparam.0 & 0xFFFF) as u16;
        let mods = query_modifiers();
        let decision = ServiceCell::with_ref(&self.state, |st| {
            if !st.is_active() {
                (false, false)
            } else if !st.bridge.can_attempt_call() {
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
        });
        let Some((wants, clear_recent_commit)) = decision else { return Ok(FALSE) };
        if clear_recent_commit {
            let _ = ServiceCell::with_mut(&self.state, |st| {
                st.has_recent_commit = false;
            });
        }
        Ok(if wants { TRUE } else { FALSE })
    }

    fn OnKeyDown(&self, pic: Option<&ITfContext>, wparam: WPARAM, _l: LPARAM) -> Result<BOOL> {
        let Some(context) = pic else { return Ok(FALSE) };
        let vk = (wparam.0 & 0xFFFF) as u16;
        let mods = query_modifiers();

        let pre = ServiceCell::with_mut(&self.state, |st| {
            if !st.is_active() {
                return None;
            }
            if !st.is_composing && vk == VK_BACK && !mods.ctrl && !mods.alt {
                if st.has_recent_commit {
                    st.has_recent_commit = false;
                    let _ = st.bridge.process_key_fast(KeyAction::Backspace, false);
                }
                return None;
            }
            let Some(a) = map_virtual_key(wparam.0, mods, st.is_composing, st.mode) else {
                if !st.is_composing && !is_modifier_only_vk(vk) {
                    st.has_recent_commit = false;
                }
                return None;
            };
            Some((a, st.client_id, st.is_composing))
        })
        .flatten();
        let Some((action, client_id, was_composing)) = pre else { return Ok(FALSE) };

        // Sync host left context outside `self.state` borrow.
        let surrounding_left = (!was_composing)
            .then(|| query_surrounding_left(client_id, context))
            .flatten();

        let post = ServiceCell::with_mut(&self.state, |st| {
            if !st.is_active() {
                return (None, None, false, false);
            }
            if let Some(left) = surrounding_left {
                if left != st.last_synced_left && st.bridge.sync_context(left.clone()) {
                    st.last_synced_left = left;
                }
            }
            let snap = st.bridge.process_key_fast(action, false);
            let mut released_ctx = None;
            let mut stop_timer = false;
            let mut now_composing = st.is_composing;
            if let Some(ref s) = snap {
                st.is_composing = !s.raw_display.is_empty();
                now_composing = st.is_composing;
                st.has_recent_commit =
                    s.committed.as_deref().is_some_and(|c| !c.is_empty()) && !st.is_composing;
                if let Some(ref committed) = s.committed {
                    if !committed.is_empty() {
                        st.last_synced_left.clear();
                    }
                }
                st.mode = s.mode;
                st.latest_revision = s.revision;
                if st.is_composing {
                    released_ctx = st.last_context.replace(context.clone());
                } else {
                    released_ctx = st.last_context.take();
                }
                if s.neural_pending {
                    st.pending_neural_revision = Some(s.revision);
                    st.pending_poll_ticks = 0;
                } else {
                    st.clear_pending_refinement_flags();
                    stop_timer = true;
                }
            }
            (snap, released_ctx, stop_timer, now_composing)
        });
        let Some((snapshot, released_ctx, stop_timer, now_composing)) = post else {
            return Ok(FALSE);
        };
        drop(released_ctx);
        if stop_timer {
            stop_popup_poll_timer(&self.state);
        }

        let Some(snapshot) = snapshot else { return Ok(FALSE) };
        if now_composing {
            let layout_sink_unk: IUnknown = self.to_interface();
            ensure_layout_sink(&self.state, context, &layout_sink_unk);
        } else {
            unadvise_layout_sink(&self.state);
        }

        let comp_sink: ITfCompositionSink = self.to_interface();
        request_composition_session(&self.state, client_id, context, comp_sink, snapshot, false);
        Ok(TRUE)
    }

    fn OnTestKeyUp(&self, _: Option<&ITfContext>, _: WPARAM, _: LPARAM) -> Result<BOOL> { Ok(FALSE) }
    fn OnKeyUp(&self, _: Option<&ITfContext>, _: WPARAM, _: LPARAM) -> Result<BOOL> { Ok(FALSE) }
    fn OnPreservedKey(&self, _: Option<&ITfContext>, _: *const GUID) -> Result<BOOL> { Ok(FALSE) }
}

impl ITfCompositionSink_Impl for TigerTextService_Impl {
    fn OnCompositionTerminated(&self, _ec: u32, comp: Option<&ITfComposition>) -> Result<()> {
        let extracted = ServiceCell::with_mut(&self.state, |st| {
            // Ignore termination notifications for stale compositions superseded by another context.
            if let (Some(term_comp), Some((_, cur_comp))) = (comp, &st.composition) {
                if term_comp != cur_comp {
                    return None;
                }
            }
            let was_composing = st.is_composing || st.composition.is_some();
            let dropped_comp = st.composition.take();
            let dropped_ctx = st.last_context.take();
            st.is_composing = false;
            st.has_recent_commit = false;
            st.mode = InputMode::Idle;
            st.clear_pending_refinement_flags();
            if was_composing {
                let esc_rev = st
                    .bridge
                    .process_key(KeyAction::Escape, false)
                    .map(|s| s.revision);
                st.latest_revision = match esc_rev {
                    Some(r) if r != st.latest_revision => r,
                    _ => st.latest_revision.wrapping_add(1),
                };
            }
            Some((dropped_comp, dropped_ctx))
        })
        .flatten();
        let Some((dropped_comp, dropped_ctx)) = extracted else { return Ok(()) };
        drop(dropped_comp);
        drop(dropped_ctx);
        unadvise_layout_sink(&self.state);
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
        let req = ServiceCell::with_ref(&self.state, |st| {
            (st.is_active() && st.is_composing && !st.host_renders_ui && st.composition.is_some())
                .then(|| (st.client_id, pview.cloned()))
        })
        .flatten();
        if let Some((client_id, view)) = req {
            let session: ITfEditSession = LayoutRepositionEditSession {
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

struct LayoutRepositionEditSession {
    state: Rc<ServiceCell>,
    context: ITfContext,
    view: Option<ITfContextView>,
}

crate::sta_com_object! {
    struct LayoutRepositionEditSession => LayoutRepositionEditSession_Impl {
        0: ITfEditSession => ITfEditSession_Vtbl, -1;
    }
}

impl ITfEditSession_Impl for LayoutRepositionEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        let params = ServiceCell::with_ref(&self.state, |st| {
            if !st.is_active() || !st.is_composing || st.host_renders_ui {
                return None;
            }
            let snapshot = st.last_snapshot.clone()?;
            if !CandWinLayout::should_show(&snapshot) {
                return None;
            }
            let ctx_raw = self.context.as_raw() as usize;
            let comp = st
                .composition
                .as_ref()
                .filter(|(c, _)| *c == ctx_raw)
                .map(|(_, comp)| comp.clone());
            Some((snapshot, comp, st.last_owner_hwnd, st.last_anchor_rect))
        })
        .flatten();
        let Some((snapshot, comp, prev_owner, prev_anchor)) = params else { return Ok(()) };

        let view = self.view.clone().or_else(|| unsafe { self.context.GetActiveView() }.ok());
        let owner = resolve_same_process_owner(view.as_ref()).or(prev_owner);
        let range = comp.as_ref().and_then(|c| unsafe { c.GetRange() }.ok());
        let anchor = resolve_anchor_rect(ec, view.as_ref(), range.as_ref(), owner, Some(prev_anchor));
        drop(range);
        drop(comp);
        drop(view);

        if anchor != prev_anchor || owner != prev_owner {
            show_native_popup(&self.state, anchor, owner, &snapshot);
        }
        Ok(())
    }
}

struct CompositionEditSession {
    state: Rc<ServiceCell>,
    context: ITfContext,
    comp_sink: ITfCompositionSink,
    snapshot: SessionSnapshot,
    is_refinement: bool,
}

crate::sta_com_object! {
    struct CompositionEditSession => CompositionEditSession_Impl {
        0: ITfEditSession => ITfEditSession_Vtbl, -1;
    }
}

impl ITfEditSession_Impl for CompositionEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        let active = ServiceCell::with_ref(&self.state, |st| {
            if !st.is_active() {
                return false;
            }
            if self.is_refinement
                && (!st.is_composing || st.latest_revision != self.snapshot.revision)
            {
                return false;
            }
            true
        })
        .unwrap_or(false);
        if !active {
            return Ok(());
        }

        let ctx_raw = self.context.as_raw() as usize;
        let preedit_text = compose_preedit_text(&self.snapshot);
        let committed_text = (!self.is_refinement)
            .then_some(self.snapshot.committed.as_deref())
            .flatten();
        let has_preedit = !preedit_text.is_empty() && self.snapshot.mode != InputMode::Idle;

        if let Some(committed) = committed_text.filter(|s| !s.is_empty()) {
            let extracted = ServiceCell::with_mut(&self.state, |st| {
                let same_ctx = st.composition.as_ref().is_some_and(|(c, _)| *c == ctx_raw);
                if same_ctx {
                    let (_, comp) = st.composition.take().unwrap();
                    if st.latest_revision == self.snapshot.revision {
                        st.is_composing = false;
                    }
                    (Some(comp), None)
                } else {
                    (None, st.composition.take())
                }
            });
            let (existing_comp, stale_comp) = extracted.unwrap_or((None, None));
            drop(stale_comp);

            let utf16: Vec<u16> = committed.encode_utf16().collect();
            if let Some(comp) = existing_comp {
                if let Ok(range) = unsafe { comp.GetRange() } {
                    let _ = unsafe { range.SetText(ec, 0, &utf16) };
                    unsafe { collapse_caret_to_end(ec, &self.context, &range) };
                }
                let _ = unsafe { comp.EndComposition(ec) };
            } else if let Ok(insert) = self.context.cast::<ITfInsertAtSelection>() {
                if let Ok(range) = unsafe {
                    insert.InsertTextAtSelection(ec, INSERT_TEXT_AT_SELECTION_FLAGS(0), &utf16)
                } {
                    unsafe { collapse_caret_to_end(ec, &self.context, &range) };
                }
            }
        }

        // Guard preedit/UI mutations on active session + matching revision so stale async sessions
        // cannot resurrect cancelled compositions or overwrite newer keystrokes.
        let still_current = ServiceCell::with_ref(&self.state, |st| {
            st.is_active() && st.latest_revision == self.snapshot.revision
        })
        .unwrap_or(false);
        if !still_current {
            return Ok(());
        }

        let show_params = if has_preedit {
            let pre_comp = ServiceCell::with_mut(&self.state, |st| {
                if !st.is_active() || st.latest_revision != self.snapshot.revision {
                    return None;
                }
                let same_ctx = st.composition.as_ref().is_some_and(|(c, _)| *c == ctx_raw);
                let stale = (!same_ctx).then(|| st.composition.take()).flatten();
                Some((st.is_composing, !same_ctx, stale))
            })
            .flatten();
            let Some((was_composing, needs_comp, stale_comp)) = pre_comp else { return Ok(()) };
            drop(stale_comp);

            if needs_comp {
                let mut started = None;
                if let (Ok(insert), Ok(ctx_comp)) = (
                    self.context.cast::<ITfInsertAtSelection>(),
                    self.context.cast::<ITfContextComposition>(),
                ) {
                    if let Ok(range) = unsafe { insert.InsertTextAtSelection(ec, TF_IAS_QUERYONLY, &[]) } {
                        if let Ok(comp) = unsafe { ctx_comp.StartComposition(ec, &range, &self.comp_sink) } {
                            started = Some(comp);
                        }
                    }
                }
                if let Some(comp) = started {
                    let install = ServiceCell::with_mut(&self.state, |st| {
                        if st.is_active() && st.latest_revision == self.snapshot.revision {
                            (None, st.composition.replace((ctx_raw, comp)))
                        } else {
                            (Some(comp), None)
                        }
                    });
                    match install {
                        Some((None, replaced_old)) => drop(replaced_old),
                        Some((Some(rejected_new), _)) => {
                            let _ = unsafe { rejected_new.EndComposition(ec) };
                            return Ok(());
                        }
                        None => return Ok(()),
                    }
                } else {
                    // Failed to start a composition in this context: clean up composing/context refs.
                    let dropped_ctx = ServiceCell::with_mut(&self.state, |st| {
                        if st.latest_revision == self.snapshot.revision {
                            st.is_composing = false;
                            st.mode = InputMode::Idle;
                            st.last_snapshot = None;
                            st.clear_pending_refinement_flags();
                            return st.last_context.take();
                        }
                        None
                    })
                    .flatten();
                    drop(dropped_ctx);
                    unadvise_layout_sink(&self.state);
                    hide_all_ui(&self.state);
                    return Ok(());
                }
            }

            let active_comp = ServiceCell::with_ref(&self.state, |st| {
                st.composition
                    .as_ref()
                    .filter(|(c, _)| *c == ctx_raw)
                    .map(|(_, comp)| comp.clone())
            })
            .flatten();
            let active_range = active_comp.and_then(|comp| {
                let range = unsafe { comp.GetRange() }.ok()?;
                let utf16: Vec<u16> = preedit_text.encode_utf16().collect();
                let _ = unsafe { range.SetText(ec, 0, &utf16) };
                unsafe { collapse_caret_to_end(ec, &self.context, &range) };
                Some(range)
            });

            let view = unsafe { self.context.GetActiveView() }.ok();
            let prev_geom = ServiceCell::with_ref(&self.state, |st| {
                (st.last_owner_hwnd, st.last_anchor_rect)
            });
            let (prev_owner, prev_anchor_rect) =
                prev_geom.unwrap_or((None, ScreenRect::from_point(160, 160)));
            let owner = resolve_same_process_owner(view.as_ref()).or(prev_owner);
            let prev_anchor = was_composing.then_some(prev_anchor_rect);
            let anchor = resolve_anchor_rect(ec, view.as_ref(), active_range.as_ref(), owner, prev_anchor);
            drop(active_range);
            drop(view);

            let state_update = ServiceCell::with_mut(&self.state, |st| {
                if !st.is_active() || st.latest_revision != self.snapshot.revision {
                    return None;
                }
                st.is_composing = true;
                st.mode = self.snapshot.mode;
                st.last_anchor_rect = anchor;
                if owner.is_some() {
                    st.last_owner_hwnd = owner;
                }
                st.last_snapshot = Some(self.snapshot.clone());
                let start_poll = self.snapshot.neural_pending
                    && st.pending_neural_revision == Some(self.snapshot.revision);
                Some((
                    start_poll,
                    CandWinLayout::should_show(&self.snapshot).then_some((anchor, owner, start_poll)),
                ))
            })
            .flatten();
            let Some((start_poll, show)) = state_update else { return Ok(()) };
            if !start_poll {
                stop_popup_poll_timer(&self.state);
            }
            show
        } else {
            let extracted = ServiceCell::with_mut(&self.state, |st| {
                if st.latest_revision != self.snapshot.revision {
                    return None;
                }
                st.is_composing = false;
                st.mode = InputMode::Idle;
                st.last_snapshot = None;
                st.clear_pending_refinement_flags();
                let last_ctx = st.last_context.take();
                let comp = st.composition.take();
                Some((comp, last_ctx))
            })
            .flatten();
            let Some((existing_comp, dropped_ctx)) = extracted else { return Ok(()) };
            drop(dropped_ctx);
            if let Some((comp_ctx_raw, comp)) = existing_comp {
                if comp_ctx_raw == ctx_raw {
                    if committed_text.is_none() {
                        if let Ok(range) = unsafe { comp.GetRange() } {
                            let _ = unsafe { range.SetText(ec, 0, &[]) };
                            unsafe { collapse_caret_to_end(ec, &self.context, &range) };
                        }
                    }
                    let _ = unsafe { comp.EndComposition(ec) };
                } else {
                    drop(comp);
                }
            }
            unadvise_layout_sink(&self.state);
            None
        };

        if let Some((anchor, owner, start_poll)) = show_params {
            let show_native = sync_ui_element_show(&self.state, Some(&self.context), &self.snapshot);
            if show_native {
                show_native_popup(&self.state, anchor, owner, &self.snapshot);
            } else {
                with_popup(&self.state, None, |popup| popup.hide());
            }
            if start_poll {
                start_popup_poll_timer(&self.state);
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
