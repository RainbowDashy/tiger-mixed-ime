use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::OnceLock;
use tiger_types::{CandidateView, DecodeConfig};

const S2T_TABLE: &[(char, char)] = &[
    ('万', '萬'), ('与', '與'), ('专', '專'), ('业', '業'), ('东', '東'), ('两', '兩'), ('严', '嚴'), ('个', '個'), ('临', '臨'), ('为', '為'), ('举', '舉'), ('义', '義'),
    ('乐', '樂'), ('习', '習'), ('乡', '鄉'), ('书', '書'), ('买', '買'), ('乱', '亂'), ('争', '爭'), ('云', '雲'), ('产', '產'), ('亲', '親'), ('亿', '億'), ('仅', '僅'),
    ('从', '從'), ('仓', '倉'), ('仪', '儀'), ('们', '們'), ('价', '價'), ('众', '眾'), ('优', '優'), ('伙', '夥'), ('会', '會'), ('伟', '偉'), ('传', '傳'), ('伤', '傷'),
    ('伦', '倫'), ('伪', '偽'), ('体', '體'), ('余', '餘'), ('佣', '傭'), ('侠', '俠'), ('侣', '侶'), ('侥', '僥'), ('侦', '偵'), ('侧', '側'), ('侨', '僑'), ('侩', '儈'),
    ('侪', '儕'), ('侬', '儂'), ('俩', '倆'), ('俭', '儉'), ('债', '債'), ('倾', '傾'), ('偿', '償'), ('储', '儲'), ('儿', '兒'), ('兑', '兌'), ('党', '黨'), ('兰', '蘭'),
    ('关', '關'), ('兴', '興'), ('兹', '茲'), ('养', '養'), ('兽', '獸'), ('内', '內'), ('写', '寫'), ('决', '決'), ('况', '況'), ('冻', '凍'), ('净', '淨'), ('凄', '淒'),
    ('准', '準'), ('凉', '涼'), ('减', '減'), ('凑', '湊'), ('凛', '凜'), ('几', '幾'), ('凤', '鳳'), ('凭', '憑'), ('凯', '凱'), ('凶', '兇'), ('击', '擊'), ('凿', '鑿'),
    ('划', '劃'), ('刘', '劉'), ('则', '則'), ('刚', '剛'), ('创', '創'), ('删', '刪'), ('别', '別'), ('制', '製'), ('刹', '剎'), ('刽', '劊'), ('剂', '劑'), ('剑', '劍'),
    ('剥', '剝'), ('剧', '劇'), ('劝', '勸'), ('办', '辦'), ('务', '務'), ('动', '動'), ('励', '勵'), ('劲', '勁'), ('劳', '勞'), ('势', '勢'), ('勋', '勳'), ('匀', '勻'),
    ('区', '區'), ('医', '醫'), ('华', '華'), ('协', '協'), ('单', '單'), ('卖', '賣'), ('卢', '盧'), ('卤', '滷'), ('卧', '臥'), ('卫', '衛'), ('却', '卻'), ('厂', '廠'),
    ('厅', '廳'), ('历', '歷'), ('厉', '厲'), ('压', '壓'), ('厌', '厭'), ('厕', '廁'), ('厘', '釐'), ('厢', '廂'), ('厦', '廈'), ('厨', '廚'), ('厩', '廄'), ('县', '縣'),
    ('参', '參'), ('双', '雙'), ('发', '發'), ('变', '變'), ('叙', '敘'), ('叠', '疊'), ('听', '聽'), ('响', '響'), ('围', '圍'), ('国', '國'), ('图', '圖'), ('场', '場'),
    ('声', '聲'), ('处', '處'), ('备', '備'), ('复', '復'), ('头', '頭'), ('学', '學'), ('实', '實'), ('对', '對'), ('岁', '歲'), ('库', '庫'), ('应', '應'), ('开', '開'),
    ('异', '異'), ('归', '歸'), ('当', '當'), ('录', '錄'), ('态', '態'), ('总', '總'), ('护', '護'), ('择', '擇'), ('换', '換'), ('据', '據'), ('数', '數'), ('无', '無'),
    ('时', '時'), ('术', '術'), ('机', '機'), ('权', '權'), ('条', '條'), ('来', '來'), ('极', '極'), ('构', '構'), ('标', '標'), ('栏', '欄'), ('树', '樹'), ('样', '樣'),
    ('档', '檔'), ('桥', '橋'), ('检', '檢'), ('楼', '樓'), ('欢', '歡'), ('毕', '畢'), ('气', '氣'), ('汇', '匯'), ('汉', '漢'), ('测', '測'), ('济', '濟'), ('湾', '灣'),
    ('满', '滿'), ('灯', '燈'), ('点', '點'), ('烧', '燒'), ('热', '熱'), ('爱', '愛'), ('状', '狀'), ('独', '獨'), ('环', '環'), ('现', '現'), ('电', '電'), ('画', '畫'),
    ('疗', '療'), ('疯', '瘋'), ('监', '監'), ('盖', '蓋'), ('盘', '盤'), ('着', '著'), ('码', '碼'), ('确', '確'), ('离', '離'), ('种', '種'), ('积', '積'), ('称', '稱'),
    ('稳', '穩'), ('穷', '窮'), ('竞', '競'), ('笔', '筆'), ('签', '簽'), ('简', '簡'), ('系', '係'), ('级', '級'), ('线', '線'), ('组', '組'), ('织', '織'), ('经', '經'),
    ('结', '結'), ('络', '絡'), ('统', '統'), ('网', '網'), ('胜', '勝'), ('脑', '腦'), ('脸', '臉'), ('艺', '藝'), ('节', '節'), ('苏', '蘇'), ('范', '範'), ('药', '藥'),
    ('营', '營'), ('蓝', '藍'), ('补', '補'), ('装', '裝'), ('见', '見'), ('观', '觀'), ('规', '規'), ('视', '視'), ('觉', '覺'), ('计', '計'), ('认', '認'), ('议', '議'),
    ('设', '設'), ('访', '訪'), ('证', '證'), ('评', '評'), ('识', '識'), ('词', '詞'), ('译', '譯'), ('试', '試'), ('话', '話'), ('该', '該'), ('语', '語'), ('误', '誤'),
    ('说', '說'), ('请', '請'), ('读', '讀'), ('调', '調'), ('谈', '談'), ('贝', '貝'), ('败', '敗'), ('质', '質'), ('贸', '貿'), ('费', '費'), ('资', '資'), ('赛', '賽'),
    ('赞', '贊'), ('跃', '躍'), ('车', '車'), ('转', '轉'), ('轮', '輪'), ('软', '軟'), ('轻', '輕'), ('载', '載'), ('较', '較'), ('辑', '輯'), ('输', '輸'), ('达', '達'),
    ('过', '過'), ('运', '運'), ('这', '這'), ('进', '進'), ('远', '遠'), ('违', '違'), ('连', '連'), ('迟', '遲'), ('适', '適'), ('选', '選'), ('递', '遞'), ('逻', '邏'),
    ('邮', '郵'), ('邻', '鄰'), ('郑', '鄭'), ('里', '裡'), ('针', '針'), ('钟', '鐘'), ('钢', '鋼'), ('钱', '錢'), ('铁', '鐵'), ('银', '銀'), ('链', '鏈'), ('锁', '鎖'),
    ('错', '錯'), ('键', '鍵'), ('镜', '鏡'), ('长', '長'), ('门', '門'), ('闭', '閉'), ('问', '問'), ('间', '間'), ('闻', '聞'), ('阅', '閱'), ('阳', '陽'), ('阴', '陰'),
    ('阶', '階'), ('际', '際'), ('陆', '陸'), ('陈', '陳'), ('险', '險'), ('随', '隨'), ('隐', '隱'), ('难', '難'), ('静', '靜'), ('页', '頁'), ('项', '項'), ('顺', '順'),
    ('须', '須'), ('领', '領'), ('频', '頻'), ('颗', '顆'), ('题', '題'), ('颜', '顏'), ('额', '額'), ('风', '風'), ('飞', '飛'), ('饭', '飯'), ('饮', '飲'), ('饰', '飾'),
    ('馆', '館'), ('马', '馬'), ('驾', '駕'), ('验', '驗'), ('鱼', '魚'), ('鲜', '鮮'), ('鸟', '鳥'), ('麦', '麥'), ('黄', '黃'), ('齐', '齊'), ('齿', '齒'), ('龙', '龍'),
];

#[inline]
pub fn convert_char_s2t(ch: char) -> char {
    S2T_TABLE.binary_search_by_key(&ch, |&(s, _)| s).map_or(ch, |idx| S2T_TABLE[idx].1)
}

pub fn simplified_to_traditional(text: &str) -> String {
    text.chars().map(convert_char_s2t).collect()
}

static T2S_TABLE: OnceLock<Vec<(char, char)>> = OnceLock::new();

#[inline]
pub fn convert_char_t2s(ch: char) -> char {
    let table = T2S_TABLE.get_or_init(|| {
        let mut rev: Vec<(char, char)> = S2T_TABLE.iter().map(|&(s, t)| (t, s)).collect();
        rev.sort_unstable_by_key(|&(t, _)| t);
        rev.dedup_by_key(|e| e.0);
        rev
    });
    table.binary_search_by_key(&ch, |&(t, _)| t).map_or(ch, |idx| table[idx].1)
}

pub fn traditional_to_simplified(text: &str) -> String {
    text.chars().map(convert_char_t2s).collect()
}

/// Zero-allocation borrow when `text` is already canonical Simplified; otherwise allocates
/// the Simplified form (used for Pin/Hide override comparison while preserving display text).
#[inline]
pub fn traditional_to_simplified_cow(text: &str) -> Cow<'_, str> {
    if text.chars().all(|c| convert_char_t2s(c) == c) {
        Cow::Borrowed(text)
    } else {
        Cow::Owned(traditional_to_simplified(text))
    }
}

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
        }
    }

    #[test]
    fn test_s2t_table_strictly_sorted() {
        for win in S2T_TABLE.windows(2) {
            assert!(win[0].0 < win[1].0, "{:?} >= {:?}", win[0], win[1]);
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
        let mut seen_trad = HashSet::new();
        for &(simp, trad) in S2T_TABLE {
            assert!(seen_trad.insert(trad), "duplicate trad target: {simp} -> {trad}");
            assert_eq!((convert_char_s2t(simp), convert_char_t2s(trad)), (trad, simp));
        }
        let sample = "输入法代码问题测试与逻辑";
        let trad = simplified_to_traditional(sample);
        assert!(trad != sample && traditional_to_simplified(&trad) == sample);
    }
}
