use super::*;

#[test]
fn backend_follows_session_env_then_tool_order() {
    let pick = |env: &[&str], tools: &[&str]| {
        pick_backend_with(|n| env.contains(&n), |c| tools.contains(&c))
    };
    let all = ["wl-copy", "xclip", "xsel"];
    assert_eq!(pick(&[], &all), None);
    assert_eq!(
        pick(&["WAYLAND_DISPLAY", "DISPLAY"], &all),
        Some(Backend::WlClipboard)
    );
    assert_eq!(
        pick(&["WAYLAND_DISPLAY", "DISPLAY"], &["xclip", "xsel"]),
        Some(Backend::Xclip)
    );
    assert_eq!(pick(&["WAYLAND_DISPLAY"], &["xclip", "xsel"]), None);
    assert_eq!(pick(&["DISPLAY"], &["xsel"]), Some(Backend::Xsel));
    assert_eq!(pick(&["DISPLAY"], &["wl-copy"]), None);
}

fn scratch(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("wind_lh_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn hanging_tool(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let p = dir.join(name);
    std::fs::write(&p, "#!/bin/sh\nsleep 5\n").unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p
}

fn zombies_named(comm: &str) -> usize {
    let me = std::process::id().to_string();
    std::fs::read_dir("/proc")
        .unwrap()
        .flatten()
        .filter_map(|e| std::fs::read_to_string(e.path().join("stat")).ok())
        .filter(|stat| {
            let Some((head, tail)) = stat.rsplit_once(')') else {
                return false;
            };
            let name = head.split_once('(').map_or("", |(_, n)| n);
            let mut f = tail.split_whitespace();
            let (state, ppid) = (f.next(), f.next());
            name == comm && state == Some("Z") && ppid == Some(me.as_str())
        })
        .count()
}

#[test]
fn hanging_writer_times_out_and_is_reaped() {
    let dir = scratch("write");
    let tool = hanging_tool(&dir, "wifakecopy");
    let data = vec![b'x'; 1 << 20];
    let t = Instant::now();
    let r = pipe_into_within(Command::new(&tool), &data, Duration::from_millis(300));
    assert!(r.is_err(), "挂住的写入应当报错");
    assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    assert_eq!(zombies_named("wifakecopy"), 0, "超时杀掉的子进程要回收");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn well_behaved_tools_round_trip() {
    let dir = scratch("ok");
    let out = dir.join("got");
    let mut c = Command::new("sh");
    c.args(["-c", &format!("cat > '{}'", out.display())]);
    pipe_into_within(c, "清风".as_bytes(), TIMEOUT).unwrap();
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "清风");
    let mut c = Command::new("sh");
    c.args(["-c", "exit 3"]);
    assert!(pipe_into_within(c, b"x", TIMEOUT).is_err(), "退出码非零按失败");
    let _ = std::fs::remove_dir_all(&dir);
}
