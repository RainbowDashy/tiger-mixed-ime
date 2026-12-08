#![cfg(windows)]

use std::cell::RefCell;
use std::mem::ManuallyDrop;
use std::rc::Rc;

use tiger_types::SessionSnapshot;
use windows::core::Result;
use windows::Win32::Foundation::FALSE;
use windows::Win32::UI::TextServices::{
    ITfContext, ITfEditSession, ITfEditSession_Impl, ITfEditSession_Vtbl, ITfRange, TF_AE_NONE,
    TF_ANCHOR_END, TF_ANCHOR_START, TF_DEFAULT_SELECTION, TF_ES_READ, TF_ES_SYNC, TF_SELECTION,
    TF_SELECTIONSTYLE, TF_TF_MOVESTART,
};

const MAX_SURROUNDING_UTF16: i32 = 64;

/// Clone `range`, collapse to `TF_ANCHOR_END`, and update `context` selection so the host caret
/// advances to the end of committed or preedit text instead of leaving the text selected.
pub(crate) unsafe fn collapse_caret_to_end(ec: u32, context: &ITfContext, range: &ITfRange) {
    let Ok(caret) = range.Clone() else { return };
    if caret.Collapse(ec, TF_ANCHOR_END).is_err() {
        return;
    }
    let mut sel = [TF_SELECTION {
        range: ManuallyDrop::new(Some(caret)),
        style: TF_SELECTIONSTYLE {
            ase: TF_AE_NONE,
            fInterimChar: FALSE,
        },
    }];
    let _ = context.SetSelection(ec, &sel);
    let _ = ManuallyDrop::take(&mut sel[0].range);
}

struct ReadSurroundingEditSession {
    context: ITfContext,
    out: Rc<RefCell<Option<String>>>,
}

crate::sta_com_object! {
    struct ReadSurroundingEditSession => ReadSurroundingEditSession_Impl {
        0: ITfEditSession => ITfEditSession_Vtbl, -1;
    }
}

impl ITfEditSession_Impl for ReadSurroundingEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        let mut sel = [TF_SELECTION::default()];
        let mut fetched = 0u32;
        let get_res = unsafe {
            self.context
                .GetSelection(ec, TF_DEFAULT_SELECTION, &mut sel, &mut fetched)
        };
        let sel_range = unsafe { ManuallyDrop::take(&mut sel[0].range) };
        if get_res.is_err() || fetched == 0 {
            return Ok(());
        }
        let Some(range) = sel_range else { return Ok(()) };
        let Ok(probe) = (unsafe { range.Clone() }) else { return Ok(()) };
        if unsafe { probe.Collapse(ec, TF_ANCHOR_START) }.is_err() {
            return Ok(());
        }
        let mut shifted = 0i32;
        if unsafe { probe.ShiftStart(ec, -MAX_SURROUNDING_UTF16, &mut shifted, std::ptr::null()) }
            .is_err()
        {
            return Ok(());
        }
        if shifted >= 0 {
            if let Ok(mut out) = self.out.try_borrow_mut() {
                *out = Some(String::new());
            }
            return Ok(());
        }
        let mut buf = [0u16; MAX_SURROUNDING_UTF16 as usize];
        let mut cch = 0u32;
        if unsafe { probe.GetText(ec, TF_TF_MOVESTART, &mut buf, &mut cch) }.is_ok() {
            let len = (cch as usize).min(buf.len());
            if let Ok(mut out) = self.out.try_borrow_mut() {
                *out = Some(String::from_utf16_lossy(&buf[..len]));
            }
        }
        Ok(())
    }
}

pub(crate) fn query_surrounding_left(client_id: u32, context: &ITfContext) -> Option<String> {
    let out = Rc::new(RefCell::new(None));
    let session: ITfEditSession = ReadSurroundingEditSession {
        context: context.clone(),
        out: Rc::clone(&out),
    }
    .into();
    let hr = unsafe { context.RequestEditSession(client_id, &session, TF_ES_SYNC | TF_ES_READ) };
    if hr.is_err() {
        return None;
    }
    let result = out.try_borrow_mut().ok().and_then(|mut o| o.take());
    result
}

pub(crate) fn compose_preedit_text(snapshot: &SessionSnapshot) -> String {
    if snapshot.preedit_segments.is_empty() {
        return snapshot.raw_display.clone();
    }
    let mut out = String::new();
    for seg in &snapshot.preedit_segments {
        if !seg.display.is_empty() {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&seg.display);
        }
    }
    out
}
