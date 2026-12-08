#![cfg(windows)]

use std::cell::RefCell;
use std::rc::Rc;

use tiger_types::SessionSnapshot;
use windows::core::{Result, BSTR, GUID};
use windows::Win32::Foundation::{BOOL, E_FAIL, E_INVALIDARG};
use windows::Win32::UI::TextServices::{
    ITfCandidateListUIElementBehavior, ITfCandidateListUIElementBehavior_Impl,
    ITfCandidateListUIElementBehavior_Vtbl, ITfCandidateListUIElement_Impl, ITfDocumentMgr,
    ITfUIElement_Impl, TF_CLUIE_COUNT, TF_CLUIE_CURRENTPAGE, TF_CLUIE_DOCUMENTMGR,
    TF_CLUIE_PAGEINDEX, TF_CLUIE_SELECTION, TF_CLUIE_STRING,
};

use crate::guid::GUID_UIELEMENT_CANDIDATE_LIST;

const MAX_UI_CANDIDATES: usize = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateUiAction {
    Select(usize),
    Abort,
}

/// Separate from `ServiceState` so synchronous host callbacks in `BeginUIElement` cannot re-borrow it.
#[derive(Default)]
pub struct CandidateUiData {
    pub doc_mgr: Option<ITfDocumentMgr>,
    pub candidates: Vec<String>,
    pub selection: u32,
    pub updated_flags: u32,
    pub shown: bool,
}

impl CandidateUiData {
    /// Update UIElement state and return any previous `ITfDocumentMgr` so the caller can drop it
    /// outside `ServiceState` borrows.
    pub fn update_from_snapshot(
        &mut self,
        doc_mgr: Option<ITfDocumentMgr>,
        snapshot: &SessionSnapshot,
    ) -> Option<ITfDocumentMgr> {
        let prev_doc_mgr = std::mem::replace(&mut self.doc_mgr, doc_mgr);
        self.candidates = snapshot.candidates.iter().take(MAX_UI_CANDIDATES).map(|c| c.text.clone()).collect();
        self.selection = 0;
        self.shown = true;
        self.updated_flags = TF_CLUIE_DOCUMENTMGR
            | TF_CLUIE_COUNT
            | TF_CLUIE_SELECTION
            | TF_CLUIE_STRING
            | TF_CLUIE_PAGEINDEX
            | TF_CLUIE_CURRENTPAGE;
        prev_doc_mgr
    }

    pub fn clear(&mut self) -> Option<ITfDocumentMgr> {
        self.candidates.clear();
        self.selection = 0;
        self.shown = false;
        self.doc_mgr.take()
    }
}

pub type UiActionCallback = Rc<RefCell<Option<Rc<dyn Fn(CandidateUiAction)>>>>;

pub struct TigerCandidateListUIElement {
    data: Rc<RefCell<CandidateUiData>>,
    on_action: UiActionCallback,
}

crate::sta_com_object! {
    pub struct TigerCandidateListUIElement => TigerCandidateListUIElement_Impl {
        0: ITfCandidateListUIElementBehavior => ITfCandidateListUIElementBehavior_Vtbl, -1;
    }
}

impl TigerCandidateListUIElement {
    pub fn new(
        data: Rc<RefCell<CandidateUiData>>,
        on_action: UiActionCallback,
    ) -> Self {
        Self {
            data,
            on_action,
        }
    }
}

impl ITfUIElement_Impl for TigerCandidateListUIElement_Impl {
    fn GetDescription(&self) -> Result<BSTR> { Ok(BSTR::from("tiger-mixed-ime candidate list")) }
    fn GetGUID(&self) -> Result<GUID> { Ok(GUID_UIELEMENT_CANDIDATE_LIST) }
    fn Show(&self, bshow: BOOL) -> Result<()> {
        if let Ok(mut d) = self.data.try_borrow_mut() { d.shown = bshow.as_bool(); }
        Ok(())
    }
    fn IsShown(&self) -> Result<BOOL> {
        Ok(BOOL::from(self.data.try_borrow().is_ok_and(|d| d.shown)))
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
impl ITfCandidateListUIElement_Impl for TigerCandidateListUIElement_Impl {
    fn GetUpdatedFlags(&self) -> Result<u32> {
        Ok(self.data.try_borrow().map_or(0, |d| d.updated_flags))
    }

    fn GetDocumentMgr(&self) -> Result<ITfDocumentMgr> {
        self.data.try_borrow().ok().and_then(|d| d.doc_mgr.clone()).ok_or_else(|| E_FAIL.into())
    }

    fn GetCount(&self) -> Result<u32> {
        Ok(self.data.try_borrow().map_or(0, |d| d.candidates.len() as u32))
    }

    fn GetSelection(&self) -> Result<u32> {
        Ok(self.data.try_borrow().map_or(0, |d| {
            if d.candidates.is_empty() { 0 } else { d.selection.min((d.candidates.len() - 1) as u32) }
        }))
    }

    fn GetString(&self, uindex: u32) -> Result<BSTR> {
        self.data
            .try_borrow()
            .ok()
            .and_then(|d| d.candidates.get(uindex as usize).cloned())
            .map(BSTR::from)
            .ok_or_else(|| E_INVALIDARG.into())
    }

    fn GetPageIndex(&self, pindex: *mut u32, usize: u32, pupagecnt: *mut u32) -> Result<()> {
        if pupagecnt.is_null() { return Err(E_INVALIDARG.into()); }
        let page_cnt = self.data.try_borrow().map_or(0, |d| u32::from(!d.candidates.is_empty()));
        unsafe { *pupagecnt = page_cnt };
        if !pindex.is_null() {
            if usize < page_cnt { return Err(E_INVALIDARG.into()); }
            if page_cnt == 1 { unsafe { *pindex = 0 }; }
        }
        Ok(())
    }

    fn SetPageIndex(&self, _pindex: *const u32, _upagecnt: u32) -> Result<()> { Ok(()) }
    fn GetCurrentPage(&self) -> Result<u32> { Ok(0) }
}

impl ITfCandidateListUIElementBehavior_Impl for TigerCandidateListUIElement_Impl {
    fn SetSelection(&self, nindex: u32) -> Result<()> {
        if let Ok(mut d) = self.data.try_borrow_mut() {
            if (nindex as usize) < d.candidates.len() { d.selection = nindex; }
        }
        Ok(())
    }

    fn Finalize(&self) -> Result<()> {
        let selected = self.data.try_borrow().ok().and_then(|d| {
            (!d.candidates.is_empty())
                .then(|| (d.selection.min((d.candidates.len() - 1) as u32) as usize) + 1)
        });
        if let Some(idx) = selected {
            let cb = self.on_action.try_borrow().ok().and_then(|opt| opt.clone());
            if let Some(cb) = cb {
                cb(CandidateUiAction::Select(idx));
            }
        }
        Ok(())
    }

    fn Abort(&self) -> Result<()> {
        let cb = self.on_action.try_borrow().ok().and_then(|opt| opt.clone());
        if let Some(cb) = cb {
            cb(CandidateUiAction::Abort);
        }
        Ok(())
    }
}
