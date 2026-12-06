//! TSF UIElement implementation (`ITfUIElement` / `ITfCandidateListUIElement` /
//! `ITfCandidateListUIElementBehavior`) for UI-less and Immersive/UWP hosts
//! (such as the Windows Start Menu, Windows Search, UWP XAML apps, and fullscreen games).

#![cfg(windows)]

use std::cell::RefCell;
use std::rc::Rc;

use tiger_types::SessionSnapshot;
use windows::core::{implement, Result, BSTR, GUID};
use windows::Win32::Foundation::{BOOL, E_FAIL, E_INVALIDARG};
use windows::Win32::UI::TextServices::{
    ITfCandidateListUIElementBehavior, ITfCandidateListUIElementBehavior_Impl,
    ITfCandidateListUIElement_Impl, ITfDocumentMgr, ITfUIElement_Impl, TF_CLUIE_COUNT,
    TF_CLUIE_CURRENTPAGE, TF_CLUIE_DOCUMENTMGR, TF_CLUIE_PAGEINDEX, TF_CLUIE_SELECTION,
    TF_CLUIE_STRING,
};

use crate::guid::GUID_UIELEMENT_CANDIDATE_LIST;

const MAX_UI_CANDIDATES: usize = 8;

/// User interaction callback dispatched from a host-rendered candidate UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateUiAction {
    /// Host finalized a 1-based candidate index (`1..=8`).
    Select(usize),
    /// Host dismissed/aborted the candidate UI.
    Abort,
}

/// Shared mutable data read by TSF UIElement sinks (independent of `ServiceState`'s
/// `RefCell` so synchronous host callbacks inside `BeginUIElement`/`UpdateUIElement`
/// never conflict with `ServiceState` borrows).
#[derive(Default)]
pub struct CandidateUiData {
    pub doc_mgr: Option<ITfDocumentMgr>,
    pub candidates: Vec<String>,
    pub selection: u32,
    pub updated_flags: u32,
    pub shown: bool,
}

impl CandidateUiData {
    pub fn update_from_snapshot(
        &mut self,
        doc_mgr: Option<ITfDocumentMgr>,
        snapshot: &SessionSnapshot,
    ) {
        self.doc_mgr = doc_mgr;
        self.candidates = snapshot
            .candidates
            .iter()
            .take(MAX_UI_CANDIDATES)
            .map(|c| c.text.clone())
            .collect();
        self.selection = 0;
        self.updated_flags = TF_CLUIE_DOCUMENTMGR
            | TF_CLUIE_COUNT
            | TF_CLUIE_SELECTION
            | TF_CLUIE_STRING
            | TF_CLUIE_PAGEINDEX
            | TF_CLUIE_CURRENTPAGE;
    }

    pub fn clear(&mut self) {
        self.candidates.clear();
        self.selection = 0;
        self.shown = false;
        self.doc_mgr = None;
    }
}

/// COM object implementing `ITfUIElement`, `ITfCandidateListUIElement`, and
/// `ITfCandidateListUIElementBehavior`.
#[implement(ITfCandidateListUIElementBehavior)]
pub struct TigerCandidateListUIElement {
    data: Rc<RefCell<CandidateUiData>>,
    on_action: Rc<RefCell<Option<Box<dyn FnMut(CandidateUiAction)>>>>,
}

impl TigerCandidateListUIElement {
    pub fn new(
        data: Rc<RefCell<CandidateUiData>>,
        on_action: Rc<RefCell<Option<Box<dyn FnMut(CandidateUiAction)>>>>,
    ) -> Self {
        Self { data, on_action }
    }
}

impl ITfUIElement_Impl for TigerCandidateListUIElement_Impl {
    fn GetDescription(&self) -> Result<BSTR> {
        Ok(BSTR::from("tiger-mixed-ime candidate list"))
    }

    fn GetGUID(&self) -> Result<GUID> {
        Ok(GUID_UIELEMENT_CANDIDATE_LIST)
    }

    fn Show(&self, bshow: BOOL) -> Result<()> {
        if let Ok(mut d) = self.data.try_borrow_mut() {
            d.shown = bshow.as_bool();
        }
        Ok(())
    }

    fn IsShown(&self) -> Result<BOOL> {
        let shown = self
            .data
            .try_borrow()
            .map(|d| d.shown)
            .unwrap_or(false);
        Ok(BOOL::from(shown))
    }
}

impl ITfCandidateListUIElement_Impl for TigerCandidateListUIElement_Impl {
    fn GetUpdatedFlags(&self) -> Result<u32> {
        let flags = self
            .data
            .try_borrow()
            .map(|d| d.updated_flags)
            .unwrap_or(0);
        Ok(flags)
    }

    fn GetDocumentMgr(&self) -> Result<ITfDocumentMgr> {
        let doc = self
            .data
            .try_borrow()
            .ok()
            .and_then(|d| d.doc_mgr.clone());
        doc.ok_or_else(|| E_FAIL.into())
    }

    fn GetCount(&self) -> Result<u32> {
        let count = self
            .data
            .try_borrow()
            .map(|d| d.candidates.len() as u32)
            .unwrap_or(0);
        Ok(count)
    }

    fn GetSelection(&self) -> Result<u32> {
        let sel = self
            .data
            .try_borrow()
            .map(|d| {
                if d.candidates.is_empty() {
                    0
                } else {
                    d.selection.min((d.candidates.len() - 1) as u32)
                }
            })
            .unwrap_or(0);
        Ok(sel)
    }

    fn GetString(&self, uindex: u32) -> Result<BSTR> {
        let s = self
            .data
            .try_borrow()
            .ok()
            .and_then(|d| d.candidates.get(uindex as usize).cloned());
        match s {
            Some(text) => Ok(BSTR::from(text)),
            None => Err(E_INVALIDARG.into()),
        }
    }

    fn GetPageIndex(&self, pindex: *mut u32, usize: u32, pupagecnt: *mut u32) -> Result<()> {
        if pupagecnt.is_null() {
            return Err(E_INVALIDARG.into());
        }
        let page_cnt = self
            .data
            .try_borrow()
            .map(|d| if d.candidates.is_empty() { 0u32 } else { 1u32 })
            .unwrap_or(0);
        unsafe {
            *pupagecnt = page_cnt;
        }
        if !pindex.is_null() {
            if usize < page_cnt {
                return Err(E_INVALIDARG.into());
            }
            if page_cnt == 1 {
                unsafe {
                    *pindex = 0;
                }
            }
        }
        Ok(())
    }

    fn SetPageIndex(&self, _pindex: *const u32, _upagecnt: u32) -> Result<()> {
        Ok(())
    }

    fn GetCurrentPage(&self) -> Result<u32> {
        Ok(0)
    }
}

impl ITfCandidateListUIElementBehavior_Impl for TigerCandidateListUIElement_Impl {
    fn SetSelection(&self, nindex: u32) -> Result<()> {
        if let Ok(mut d) = self.data.try_borrow_mut() {
            if (nindex as usize) < d.candidates.len() {
                d.selection = nindex;
            }
        }
        Ok(())
    }

    fn Finalize(&self) -> Result<()> {
        let selected_1based = self
            .data
            .try_borrow()
            .ok()
            .and_then(|d| {
                if d.candidates.is_empty() {
                    None
                } else {
                    Some((d.selection.min((d.candidates.len() - 1) as u32) as usize) + 1)
                }
            });
        if let Some(idx) = selected_1based {
            if let Ok(mut cb_opt) = self.on_action.try_borrow_mut() {
                if let Some(cb) = cb_opt.as_mut() {
                    cb(CandidateUiAction::Select(idx));
                }
            }
        }
        Ok(())
    }

    fn Abort(&self) -> Result<()> {
        if let Ok(mut cb_opt) = self.on_action.try_borrow_mut() {
            if let Some(cb) = cb_opt.as_mut() {
                cb(CandidateUiAction::Abort);
            }
        }
        Ok(())
    }
}
