use tiger_candwin::{sample_snapshot, CandWinLayout, CandWinTheme};

fn select_theme() -> CandWinTheme {
    if std::env::args().any(|a| a == "--light") {
        CandWinTheme::light_default()
    } else if std::env::args().any(|a| a == "--dark") {
        CandWinTheme::dark_default()
    } else {
        CandWinTheme::system_default()
    }
}

#[cfg(windows)]
fn main() {
    use tiger_candwin::CandidatePopup;
    use windows::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, GetMessageW, TranslateMessage, MSG,
    };

    let theme = select_theme();
    let snapshot = sample_snapshot();
    let layout = CandWinLayout::from_snapshot(&snapshot, &theme);
    println!(
        "tiger-mixed-ime render-helper ({:.0}x{:.0} DIPs): {}",
        layout.width, layout.height, snapshot.candidates[0].text
    );

    let mut popup = CandidatePopup::new(theme).unwrap_or_else(|err| {
        eprintln!("Failed to create candidate popup: {err}");
        std::process::exit(1);
    });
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
    let theme = select_theme();
    let snapshot = sample_snapshot();
    let layout = CandWinLayout::from_snapshot(&snapshot, &theme);
    println!("render-helper ({:.0}x{:.0} DIPs)", layout.width, layout.height);
    for row in &layout.candidates {
        println!("  {}. {} {}", row.index, row.text, row.comment.as_deref().unwrap_or(""));
    }
}
