//! Shared candidate context-menu planning & override execution for Desktop and Android shells.
//! Keeps target capture, Pin/Unpin/Hide/Forget menu rules, and mutation invariants in one place.

pub const PIN_AT_MAX: u8 = 20;
use tiger_types::{
    AmendPhase, CandidateOverrideKind, CandidateView, InputMode, InputScheme, SessionSnapshot,
    SpanKind,
};

use crate::Engine;

/// Captured candidate metadata frozen when opening a candidate context menu so asynchronous
/// Stage-2 reordering cannot shift the target to a different candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateOverrideTarget {
    pub raw_text: String,
    pub surface: String,
    pub canon_surface: String,
    pub bare_code: Option<String>,
    pub is_full_dual: bool,
    pub mode: InputMode,
    pub in_amend: bool,
    pub has_multiple_candidates: bool,
    /// Span-level simplified surfaces with `user_delta > 0.0` (used by `ForgetHabit` to clear
    /// learned single-char habits that boosted a multi-span candidate).
    pub boosted_span_surfaces: Vec<String>,
}

impl CandidateOverrideTarget {
    pub fn from_snapshot(
        snap: &SessionSnapshot,
        cand: &CandidateView,
        total_candidates: usize,
    ) -> Self {
        let in_amend = snap
            .amend_ui
            .as_ref()
            .is_some_and(|a| a.phase != AmendPhase::Normal);
        let raw_text = cand.text.clone();
        let surface = raw_text.trim().to_string();
        let canon_surface = crate::filter::traditional_to_simplified(&surface);
        let surface_ok = !canon_surface.is_empty() && canon_surface.chars().count() <= 64;
        let (bare_code, is_full_dual) = if !in_amend && snap.mode == InputMode::DualTrack && surface_ok {
            if cand.consumed_keys == snap.active_key_count && snap.active_key_count > 0 {
                let raw = snap.raw_display.trim();
                if (1..=24).contains(&raw.len()) && raw.bytes().all(|b| b.is_ascii_lowercase()) {
                    (Some(raw.to_string()), true)
                } else {
                    (None, false)
                }
            } else if cand.consumed_keys > 0
                && cand.consumed_keys < snap.active_key_count
                && !cand.spans.is_empty()
                && !cand.spans.iter().any(|sp| {
                    matches!(
                        sp.kind,
                        SpanKind::PinyinLookup
                            | SpanKind::QuickSymbol
                            | SpanKind::EngVerbatim
                            | SpanKind::EngCap
                            | SpanKind::IncompleteTail
                    )
                })
            {
                let joined: String = cand.spans.iter().map(|sp| sp.raw_code.trim()).collect();
                if joined.len() == cand.consumed_keys
                    && (1..=24).contains(&joined.len())
                    && joined.bytes().all(|b| b.is_ascii_lowercase())
                {
                    (Some(joined), false)
                } else {
                    (None, false)
                }
            } else {
                (None, false)
            }
        } else {
            (None, false)
        };
        let has_multiple_candidates =
            total_candidates > 1 || snap.total_pages > 1 || snap.candidates.len() > 1;
        let boosted_span_surfaces = if cand.spans.len() > 1 {
            cand.spans
                .iter()
                .filter(|sp| sp.user_delta > 0.0 && !sp.surface.trim().is_empty())
                .map(|sp| sp.surface.trim().to_string())
                .collect()
        } else {
            Vec::new()
        };
        Self {
            raw_text,
            surface,
            canon_surface,
            bare_code,
            is_full_dual,
            mode: snap.mode,
            in_amend,
            has_multiple_candidates,
            boosted_span_surfaces,
        }
    }

    pub fn is_mohu_multichar(&self, scheme: InputScheme) -> bool {
        scheme == InputScheme::MohuZrm
            && !self.in_amend
            && self.mode == InputMode::DualTrack
            && !self.canon_surface.is_empty()
            && (2..=64).contains(&self.canon_surface.chars().count())
    }
}

/// Platform-neutral candidate context-menu action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverrideMenuOp {
    PinAt(u8),
    Unpin,
    HideGlobal,
    HideAtCode,
    ForgetHabit,
}

/// Planned menu capabilities for a captured `CandidateOverrideTarget`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverrideMenuPlan {
    pub can_pin: bool,
    pub existing_pin_slot: Option<u8>,
    pub pin_slots: Vec<u8>,
    pub can_unpin: bool,
    pub can_hide_global: bool,
    pub can_hide_at_code: bool,
    pub hide_enabled: bool,
    pub can_forget_habit: bool,
}

/// Result of executing an [`OverrideMenuOp`] against an [`Engine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverrideOpOutcome {
    pub changed: bool,
    pub message: String,
    pub deleted_habits: usize,
}

/// Plan available Pin / Unpin / Hide / Forget actions for `target` under `scheme`.
pub fn plan_override_menu(
    engine: &Engine,
    scheme: InputScheme,
    target: &CandidateOverrideTarget,
    page_size: usize,
) -> OverrideMenuPlan {
    if target.in_amend {
        return OverrideMenuPlan {
            can_pin: false,
            existing_pin_slot: None,
            pin_slots: Vec::new(),
            can_unpin: false,
            can_hide_global: false,
            can_hide_at_code: false,
            hide_enabled: false,
            can_forget_habit: false,
        };
    }

    let can_pin = target.is_full_dual && target.bare_code.is_some();
    let existing_pin_slot = if can_pin {
        target.bare_code.as_deref().and_then(|code| {
            engine
                .list_candidate_overrides(Some(scheme))
                .into_iter()
                .find(|ov| {
                    ov.kind == CandidateOverrideKind::Pin
                        && ov.code == code
                        && ov.surface == target.canon_surface
                })
                .map(|ov| ov.pin_slot)
        })
    } else {
        None
    };
    let max_slot = page_size.clamp(1, PIN_AT_MAX as usize) as u8;
    let pin_slots = if can_pin { (1..=max_slot).collect() } else { Vec::new() };
    let can_hide_global = target.is_mohu_multichar(scheme);
    let can_hide_at_code = target.bare_code.is_some();
    let hide_enabled = target.has_multiple_candidates && (can_hide_global || can_hide_at_code);

    OverrideMenuPlan {
        can_pin,
        existing_pin_slot,
        pin_slots,
        can_unpin: existing_pin_slot.is_some(),
        can_hide_global,
        can_hide_at_code,
        hide_enabled,
        can_forget_habit: !target.surface.is_empty(),
    }
}

/// Execute a candidate override or habit-forget action against `engine`.
///
/// Crucially, `HideGlobal` and `HideAtCode` call ONLY `Engine::hide_candidate` (never a follow-up
/// `forget_user_habit_for_scheme`), so hiding a MohuZrm phrase globally cannot clobber unrelated
/// exact-code Pin habits or learned weights.
pub fn execute_override_op(
    engine: &Engine,
    scheme: InputScheme,
    target: &CandidateOverrideTarget,
    op: OverrideMenuOp,
) -> Result<OverrideOpOutcome, String> {
    match op {
        OverrideMenuOp::PinAt(slot) => {
            if !(1..=PIN_AT_MAX).contains(&slot) {
                return Err(format!("固顶位次无效：{slot}"));
            }
            if target.in_amend || !target.is_full_dual {
                return Ok(OverrideOpOutcome {
                    changed: false,
                    message: "当前候选不支持固顶".to_string(),
                    deleted_habits: 0,
                });
            }
            let Some(code) = target.bare_code.as_deref() else {
                return Ok(OverrideOpOutcome {
                    changed: false,
                    message: "当前候选不支持固顶".to_string(),
                    deleted_habits: 0,
                });
            };
            engine.pin_candidate_at(scheme, code, &target.surface, slot)?;
            let message = if slot == 1 {
                format!("已置顶「{}」到第 1 位", target.raw_text)
            } else {
                format!("已固顶「{}」到第 {slot} 位", target.raw_text)
            };
            Ok(OverrideOpOutcome { changed: true, message, deleted_habits: 0 })
        }
        OverrideMenuOp::Unpin => {
            if target.in_amend || !target.is_full_dual {
                return Ok(OverrideOpOutcome {
                    changed: false,
                    message: "当前候选不支持取消固顶".to_string(),
                    deleted_habits: 0,
                });
            }
            let Some(code) = target.bare_code.as_deref() else {
                return Ok(OverrideOpOutcome {
                    changed: false,
                    message: "当前候选不支持取消固顶".to_string(),
                    deleted_habits: 0,
                });
            };
            let removed = engine.unpin_candidate(scheme, code, &target.surface)?;
            let message = if removed {
                format!("已取消固顶「{}」", target.raw_text)
            } else {
                format!("「{}」未固顶", target.raw_text)
            };
            Ok(OverrideOpOutcome { changed: removed, message, deleted_habits: 0 })
        }
        OverrideMenuOp::HideGlobal => {
            if target.in_amend {
                return Ok(OverrideOpOutcome {
                    changed: false,
                    message: "补码态不支持隐藏候选".to_string(),
                    deleted_habits: 0,
                });
            }
            if !target.has_multiple_candidates {
                return Ok(OverrideOpOutcome {
                    changed: false,
                    message: "唯一候选无法隐藏".to_string(),
                    deleted_habits: 0,
                });
            }
            if !target.is_mohu_multichar(scheme) {
                return Ok(OverrideOpOutcome {
                    changed: false,
                    message: "当前候选不支持全局屏蔽".to_string(),
                    deleted_habits: 0,
                });
            }
            engine.hide_candidate(scheme, None, &target.surface)?;
            Ok(OverrideOpOutcome {
                changed: true,
                message: format!("已全局屏蔽「{}」", target.raw_text),
                deleted_habits: 0,
            })
        }
        OverrideMenuOp::HideAtCode => {
            if target.in_amend {
                return Ok(OverrideOpOutcome {
                    changed: false,
                    message: "补码态不支持隐藏候选".to_string(),
                    deleted_habits: 0,
                });
            }
            if !target.has_multiple_candidates {
                return Ok(OverrideOpOutcome {
                    changed: false,
                    message: "唯一候选无法隐藏".to_string(),
                    deleted_habits: 0,
                });
            }
            let Some(code) = target.bare_code.as_deref() else {
                return Ok(OverrideOpOutcome {
                    changed: false,
                    message: "当前候选不支持按编码隐藏".to_string(),
                    deleted_habits: 0,
                });
            };
            engine.hide_candidate(scheme, Some(code), &target.surface)?;
            Ok(OverrideOpOutcome {
                changed: true,
                message: format!("已在此编码下隐藏「{}」", target.raw_text),
                deleted_habits: 0,
            })
        }
        OverrideMenuOp::ForgetHabit => {
            let mut total = 0usize;
            if !target.canon_surface.is_empty() {
                total += engine.forget_user_habit_for_scheme(&target.canon_surface, Some(scheme))?;
            }
            if !target.surface.is_empty() && target.surface != target.canon_surface {
                total += engine.forget_user_habit_for_scheme(&target.surface, Some(scheme))?;
            }
            for sp_surf in &target.boosted_span_surfaces {
                let sp_canon = crate::filter::traditional_to_simplified(sp_surf);
                if !sp_canon.is_empty() && sp_canon != target.canon_surface {
                    total += engine.forget_user_habit_for_scheme(&sp_canon, Some(scheme))?;
                }
                if sp_surf != &sp_canon && sp_surf != &target.surface {
                    total += engine.forget_user_habit_for_scheme(sp_surf, Some(scheme))?;
                }
            }
            let message = if total > 0 {
                format!("已遗忘「{}」习惯 ({total} 条)", target.raw_text)
            } else {
                format!("「{}」暂无个人学习记录", target.raw_text)
            };
            Ok(OverrideOpOutcome { changed: total > 0, message, deleted_habits: total })
        }
    }
}
