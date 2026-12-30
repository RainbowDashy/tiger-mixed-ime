use super::*;

#[test]
fn placeholder_replaces_code_compositions() {
    let cases: Vec<(&str, KeyAction)> = vec![
        (
            "UpdateComposition",
            KeyAction::UpdateComposition {
                text: "skce".into(),
                caret_pos: 4,
            },
        ),
        (
            "InsertText",
            KeyAction::InsertText {
                text: "可能".into(),
                new_composition: Some("h".into()),
                mode_changed: false,
                chinese_mode: true,
                has_new_composition: true,
            },
        ),
    ];
    for placeholder in [COMPOSITION_PLACEHOLDER, "\u{200B}", "\u{2800}"] {
        for (name, action) in cases.clone() {
            let composition = match action.with_composition_placeholder(placeholder) {
                KeyAction::UpdateComposition { text, caret_pos } => {
                    assert_eq!(caret_pos, 0, "{name}: 占位后光标须置前");
                    text
                }
                KeyAction::InsertText {
                    new_composition, ..
                } => new_composition.expect("组合串不应消失"),
                other => panic!("{name}: 变体不应改变，实际 {other:?}"),
            };
            assert_eq!(composition, placeholder);
        }
    }
}

#[test]
fn placeholder_skips_empty_compositions() {
    let empty = KeyAction::UpdateComposition {
        text: String::new(),
        caret_pos: 0,
    };
    match empty.with_composition_placeholder(COMPOSITION_PLACEHOLDER) {
        KeyAction::UpdateComposition { text, .. } => assert!(text.is_empty()),
        other => panic!("空组合串不应被改写，实际 {other:?}"),
    }
}
