//! Standalone candidate window preview helper (`render-helper`).
//!
//! Launches a live Direct2D candidate popup populated with a realistic Tiger +
//! English mixed `SessionSnapshot` (`我用虎码写 Rust 代码`) so developers can
//! iterate on candidate window styling without registering the TSF DLL.

use tiger_candwin::{sample_snapshot, CandWinLayout, CandWinTheme};

#[cfg(windows)]
fn main() {
    use tiger_candwin::CandidatePopup;
    use windows::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, GetMessageW, TranslateMessage, MSG,
    };

    let use_light = std::env::args().any(|arg| arg == "--light");
    let theme = if use_light {
        CandWinTheme::light_default()
    } else {
        CandWinTheme::dark_default()
    };

    let snapshot = sample_snapshot();
    let layout = CandWinLayout::from_snapshot(&snapshot, &theme);
    println!(
        "Tiger Mixed IME render-helper ({} theme) — {:.0}x{:.0} DIPs",
        if use_light { "light" } else { "dark" },
        layout.width,
        layout.height
    );
    println!("Preview text: {}", snapshot.candidates[0].text);
    println!("Press Ctrl+C in this console to close the preview window.");

    let mut popup = match CandidatePopup::new(theme) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("Failed to create candidate popup: {err}");
            std::process::exit(1);
        }
    };

    popup.update_and_show(240, 200, &snapshot);

    unsafe {
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

#[cfg(not(windows))]
fn main() {
    let use_light = std::env::args().any(|arg| arg == "--light");
    let theme = if use_light {
        CandWinTheme::light_default()
    } else {
        CandWinTheme::dark_default()
    };
    let snapshot = sample_snapshot();
    let layout = CandWinLayout::from_snapshot(&snapshot, &theme);
    println!(
        "render-helper layout preview ({:.0}x{:.0} DIPs, mode={})",
        layout.width, layout.height, layout.mode_label
    );
    for row in &layout.candidates {
        println!(
            "  {}. {} {}",
            row.index,
            row.text,
            row.comment.as_deref().unwrap_or("")
        );
    }
}
