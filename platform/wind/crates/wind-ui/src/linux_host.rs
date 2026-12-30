//! Linux 外部宿主形态（`linux-host`）下的系统能力：剪贴板写入、打开路径。

use std::io::Write;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(2);
const PIPE_GRACE: Duration = Duration::from_millis(200);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    WlClipboard,
    Xclip,
    Xsel,
}

fn have(cmd: &str) -> bool {
    std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).any(|d| d.join(cmd).is_file()))
        .unwrap_or(false)
}

fn env_set(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty())
}

fn pick_backend() -> Option<Backend> {
    pick_backend_with(env_set, have)
}

fn pick_backend_with(env: impl Fn(&str) -> bool, have: impl Fn(&str) -> bool) -> Option<Backend> {
    if env("WAYLAND_DISPLAY") && have("wl-copy") {
        return Some(Backend::WlClipboard);
    }
    if env("DISPLAY") {
        if have("xclip") {
            return Some(Backend::Xclip);
        }
        if have("xsel") {
            return Some(Backend::Xsel);
        }
    }
    None
}

fn no_backend() -> anyhow::Error {
    anyhow::anyhow!(
        "找不到可用的剪贴板工具（Wayland 需 wl-clipboard，X11 需 xclip 或 xsel），或会话环境变量缺失"
    )
}

fn wait_timeout(child: &mut Child, name: &str, timeout: Duration) -> anyhow::Result<ExitStatus> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(status);
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("{name} 超过 {timeout:?} 未结束，已终止");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn program_name(cmd: &Command) -> String {
    format!("{:?}", cmd.get_program())
}

fn pipe_into(cmd: Command, data: &[u8]) -> anyhow::Result<()> {
    pipe_into_within(cmd, data, TIMEOUT)
}

fn pipe_into_within(mut cmd: Command, data: &[u8], timeout: Duration) -> anyhow::Result<()> {
    let name = program_name(&cmd);
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| anyhow::anyhow!("{name} 启动失败: {e}"))?;
    let mut stdin = child.stdin.take();
    let data = data.to_vec();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let r = stdin.as_mut().map_or(Ok(()), |s| s.write_all(&data));
        drop(stdin);
        let _ = tx.send(r);
    });
    let status = wait_timeout(&mut child, &name, timeout)?;
    match rx.recv_timeout(PIPE_GRACE) {
        Ok(Ok(())) => {}
        Ok(Err(e)) => anyhow::bail!("{name} 写入失败: {e}"),
        Err(_) => anyhow::bail!("{name} 已退出，但数据没写完"),
    }
    if !status.success() {
        anyhow::bail!("{name} 退出码非零: {status}");
    }
    Ok(())
}

/// 写文本剪贴板。
pub fn set_text(text: &str) -> anyhow::Result<()> {
    match pick_backend().ok_or_else(no_backend)? {
        Backend::WlClipboard => pipe_into(Command::new("wl-copy"), text.as_bytes()),
        Backend::Xclip => {
            let mut c = Command::new("xclip");
            c.args(["-selection", "clipboard"]);
            pipe_into(c, text.as_bytes())
        }
        Backend::Xsel => {
            let mut c = Command::new("xsel");
            c.args(["--clipboard", "--input"]);
            pipe_into(c, text.as_bytes())
        }
    }
}

/// 按默认应用打开路径 / URL（不等待；后台回收，不留僵尸）。
pub fn open(target: &str) -> std::io::Result<()> {
    crate::manager::spawn_reaped(
        Command::new("xdg-open")
            .arg(target)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null()),
    )
    .map(|_| ())
}

#[cfg(test)]
#[path = "linux_host_tests.rs"]
mod tests;
