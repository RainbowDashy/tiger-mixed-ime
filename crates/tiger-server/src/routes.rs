use serde::Serialize;
use tiger_core::AsyncEngineHost;
use tiger_types::{
    CandidateOverridesResponse, ClearHabitsRequest, DecodeConfig, DeletePhraseRequest,
    ForgetHabitRequest, ForgetHabitResponse, HideCandidateRequest, PinCandidateRequest,
    TogglePackRequest, TogglePackResponse, UnhideCandidateRequest, UnpinCandidateRequest,
    UpsertPhraseRequest, UserSyncSnapshot,
};

use crate::http::{parse_json, parse_json_or_default, HttpRequest, HttpResponse};

const EMBEDDED_LOGO_ICON_PNG: &[u8] = include_bytes!("../static/logo-icon.png");
const EMBEDDED_FAVICON_PNG: &[u8] = include_bytes!("../static/favicon.png");

fn json_res<T: Serialize>(res: Result<T, String>, err_status: u16, err_reason: &'static str) -> HttpResponse {
    match res {
        Ok(val) => HttpResponse::json(200, "OK", &val),
        Err(msg) => HttpResponse::error(err_status, err_reason, &msg),
    }
}

pub fn apply_default_config(host: &AsyncEngineHost, body: &[u8]) -> Result<DecodeConfig, HttpResponse> {
    let cfg: DecodeConfig = parse_json(body, "DecodeConfig")?;
    if !host.engine().has_scheme(cfg.input_scheme) {
        return Err(HttpResponse::error(
            400,
            "Bad Request",
            &format!("Input scheme '{}' is not available in the loaded engine", cfg.input_scheme.as_str()),
        ));
    }
    host.update_default_config(cfg).map_err(|msg| HttpResponse::error(500, "Internal Server Error", &msg))
}

/// Dispatch management & persistence `/api/*` endpoints shared across `tiger-mixed-ime-daemon` and `tiger-sandbox`.
pub fn dispatch_shared_api(host: &AsyncEngineHost, req: &HttpRequest) -> Option<HttpResponse> {
    let resp = match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/logo-icon.png") => HttpResponse::bytes("image/png", EMBEDDED_LOGO_ICON_PNG),
        ("GET", "/favicon.png") | ("GET", "/favicon.ico") => {
            HttpResponse::bytes("image/png", EMBEDDED_FAVICON_PNG)
        }
        ("GET", "/api/status") => HttpResponse::json(200, "OK", &host.runtime_status()),
        ("GET", "/api/stats") => HttpResponse::json(200, "OK", &host.engine().stats()),
        ("GET", "/api/config") => HttpResponse::json(200, "OK", &host.default_config()),
        ("POST", "/api/config/reset") => json_res(host.update_default_config(DecodeConfig::default()), 500, "Internal Server Error"),
        ("POST", "/api/reload") => json_res(host.reload_engine().map(|_| host.runtime_status()), 500, "Internal Server Error"),
        ("GET", "/api/user_store") => HttpResponse::json(200, "OK", &host.engine().user_store_summary()),
        ("POST", "/api/phrases/upsert") => match parse_json::<UpsertPhraseRequest>(&req.body, "UpsertPhraseRequest") {
            Ok(mut r) => {
                let trimmed = r.code.trim();
                if r.id.is_none()
                    && r.input_scheme.is_none()
                    && !trimmed.starts_with('/')
                    && !trimmed.starts_with(';')
                    && !trimmed.starts_with("mohu_zrm:")
                {
                    r.input_scheme = Some(host.default_config().input_scheme);
                }
                json_res(host.engine().upsert_custom_phrase(r), 400, "Bad Request")
            }
            Err(resp) => resp,
        },
        ("POST", "/api/phrases/delete") => match parse_json::<DeletePhraseRequest>(&req.body, "DeletePhraseRequest") {
            Ok(r) => json_res(host.engine().delete_custom_phrase(r.id), 400, "Bad Request"),
            Err(resp) => resp,
        },
        ("POST", "/api/habits/clear") => match parse_json_or_default::<ClearHabitsRequest>(&req.body, "ClearHabitsRequest") {
            Ok(r) => json_res(host.engine().clear_user_habits(r.clear_phrases, r.clear_notebook), 500, "Internal Server Error"),
            Err(resp) => resp,
        },
        ("POST", "/api/habits/forget") => match parse_json::<ForgetHabitRequest>(&req.body, "forget habit") {
            Ok(r) => {
                let query = r.query.trim();
                if query.is_empty() {
                    HttpResponse::error(400, "Bad Request", "Forget query must not be empty")
                } else {
                    json_res(
                        host.engine().forget_user_habit_for_scheme(query, r.input_scheme).map(|deleted| ForgetHabitResponse {
                            deleted,
                            summary: host.engine().user_store_summary(),
                        }),
                        400,
                        "Bad Request",
                    )
                }
            }
            Err(resp) => resp,
        },
        ("GET", "/api/packs") => HttpResponse::json(200, "OK", &host.engine().list_packs()),
        ("POST", "/api/packs/toggle") => match parse_json::<TogglePackRequest>(&req.body, "pack toggle") {
            Ok(r) => {
                let id = r.id.trim().to_string();
                if id.is_empty() {
                    HttpResponse::error(400, "Bad Request", "Pack id must not be empty")
                } else if !host.engine().list_packs().iter().any(|p| p.id == id) {
                    HttpResponse::error(400, "Bad Request", &format!("Unknown pack id: {id}"))
                } else {
                    let mut cfg = host.default_config();
                    if r.enabled {
                        if !cfg.enabled_packs.iter().any(|p| p == &id) {
                            cfg.enabled_packs.push(id);
                        }
                    } else {
                        cfg.enabled_packs.retain(|p| p != &id);
                    }
                    json_res(
                        host.update_default_config(cfg).map(|saved| TogglePackResponse {
                            packs: host.engine().list_packs(),
                            enabled_packs: saved.enabled_packs,
                        }),
                        500,
                        "Internal Server Error",
                    )
                }
            }
            Err(resp) => resp,
        },
        ("GET", "/api/overrides") => HttpResponse::json(
            200,
            "OK",
            &CandidateOverridesResponse {
                overrides: host.list_candidate_overrides(None),
                summary: host.engine().user_store_summary(),
            },
        ),
        ("POST", "/api/overrides/pin") => match parse_json::<PinCandidateRequest>(&req.body, "PinCandidateRequest") {
            Ok(r) => {
                let scheme = r.input_scheme.unwrap_or_else(|| host.default_config().input_scheme);
                json_res(
                    host.pin_candidate_at(scheme, &r.code, &r.surface, r.pin_slot).map(|_| CandidateOverridesResponse {
                        overrides: host.list_candidate_overrides(None),
                        summary: host.engine().user_store_summary(),
                    }),
                    400,
                    "Bad Request",
                )
            }
            Err(resp) => resp,
        },
        ("POST", "/api/overrides/unpin") => match parse_json::<UnpinCandidateRequest>(&req.body, "UnpinCandidateRequest") {
            Ok(r) => {
                let scheme = r.input_scheme.unwrap_or_else(|| host.default_config().input_scheme);
                json_res(
                    host.unpin_candidate(scheme, &r.code, &r.surface).map(|_| CandidateOverridesResponse {
                        overrides: host.list_candidate_overrides(None),
                        summary: host.engine().user_store_summary(),
                    }),
                    400,
                    "Bad Request",
                )
            }
            Err(resp) => resp,
        },
        ("POST", "/api/overrides/hide") => match parse_json::<HideCandidateRequest>(&req.body, "HideCandidateRequest") {
            Ok(r) => {
                let scheme = r.input_scheme.unwrap_or_else(|| host.default_config().input_scheme);
                json_res(
                    host.hide_candidate(scheme, r.code.as_deref(), &r.surface).map(|_| CandidateOverridesResponse {
                        overrides: host.list_candidate_overrides(None),
                        summary: host.engine().user_store_summary(),
                    }),
                    400,
                    "Bad Request",
                )
            }
            Err(resp) => resp,
        },
        ("POST", "/api/overrides/unhide") => match parse_json::<UnhideCandidateRequest>(&req.body, "UnhideCandidateRequest") {
            Ok(r) => {
                let scheme = r.input_scheme.unwrap_or_else(|| host.default_config().input_scheme);
                json_res(
                    host.unhide_candidate(scheme, r.code.as_deref(), &r.surface).map(|_| CandidateOverridesResponse {
                        overrides: host.list_candidate_overrides(None),
                        summary: host.engine().user_store_summary(),
                    }),
                    400,
                    "Bad Request",
                )
            }
            Err(resp) => resp,
        },
        ("GET", "/api/sync/export") => HttpResponse::json(200, "OK", &host.engine().export_sync_snapshot()),
        ("POST", "/api/sync/import") => match parse_json::<UserSyncSnapshot>(&req.body, "UserSyncSnapshot") {
            Ok(snap) => json_res(host.engine().import_sync_snapshot(&snap), 400, "Bad Request"),
            Err(resp) => resp,
        },
        _ => return None,
    };
    Some(resp)
}
