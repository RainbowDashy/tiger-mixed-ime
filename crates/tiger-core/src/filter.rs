use std::collections::HashSet;
use tiger_types::{CandidateView, DecodeConfig};

pub use tiger_store::{
    convert_char_s2t, convert_char_t2s, simplified_to_traditional, traditional_to_simplified,
    traditional_to_simplified_cow,
};

/// Converts display `cand.text` to Traditional when enabled (keeping `spans[*].surface` in
/// Simplified for `UserStore` lookup parity) and deduplicates by `cand.text`.
pub fn apply_post_filters(mut candidates: Vec<CandidateView>, config: &DecodeConfig) -> Vec<CandidateView> {
    if !config.enable_post_filters {
        return candidates;
    }
    if config.traditional_output {
        for cand in &mut candidates {
            cand.text = simplified_to_traditional(&cand.text);
        }
    }
    let mut seen: HashSet<String> = HashSet::with_capacity(candidates.len());
    candidates.retain(|cand| seen.insert(cand.text.clone()));
    candidates
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiger_types::{SpanDebug, SpanKind};

    fn make_cand(text: &str, score: f64) -> CandidateView {
        CandidateView {
            text: text.to_string(),
            score,
            confidence: 0.5,
            comment: None,
            spans: vec![SpanDebug {
                raw_code: "ab".to_string(), surface: text.to_string(), kind: SpanKind::Primary2,
                dict_rank: 1, lm_score: score,
                tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0,
                annotation: None, total_span_score: score,
            }],
            consumed_keys: 2,
            diff_ranges: Vec::new(),
            amend_span_index: None,
            is_regime_fallback: false,
            genuine_score: None,
            is_synthetic_draft: false,
        }
    }

    #[test]
    fn test_apply_post_filters_disabled_passthrough() {
        let cfg = DecodeConfig { enable_post_filters: false, traditional_output: true, ..DecodeConfig::default() };
        let out = apply_post_filters(vec![make_cand("代码", -1.0), make_cand("代码", -2.0)], &cfg);
        assert_eq!((out.len(), out[0].text.as_str()), (2, "代码"));
    }

    #[test]
    fn test_apply_post_filters_traditional_and_dedup() {
        let cfg = DecodeConfig { enable_post_filters: true, traditional_output: true, ..DecodeConfig::default() };
        let out = apply_post_filters(
            vec![make_cand("输入法代码", -1.0), make_cand("輸入法代碼", -2.0), make_cand("问题测试", -3.0)],
            &cfg,
        );
        assert_eq!(out.len(), 2);
        assert_eq!((out[0].text.as_str(), out[0].spans[0].surface.as_str(), out[0].score, out[1].text.as_str()), ("輸入法代碼", "输入法代码", -1.0, "問題測試"));
    }

    #[test]
    fn test_t2s_roundtrip_and_uniqueness() {
        let sample = "输入法代码问题测试与逻辑";
        let trad = simplified_to_traditional(sample);
        assert!(trad != sample && traditional_to_simplified(&trad) == sample);
    }
}
