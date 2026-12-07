//! 4-byte little-endian length-prefixed JSON framing with bounded allocation guard.

use std::io::{Read, Write};

use serde::{de::DeserializeOwned, Serialize};

/// Hard upper bound on a single IPC frame payload (4 MiB).
pub const MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;

pub fn write_frame<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> Result<(), String> {
    let payload = serde_json::to_vec(msg).map_err(|e| format!("IPC serialize error: {e}"))?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(format!("IPC frame too large: {} > {MAX_FRAME_BYTES}", payload.len()));
    }
    let len = (payload.len() as u32).to_le_bytes();
    writer
        .write_all(&len)
        .and_then(|_| writer.write_all(&payload))
        .and_then(|_| writer.flush())
        .map_err(|e| format!("IPC write error: {e}"))
}

pub fn read_frame<R: Read, T: DeserializeOwned>(reader: &mut R) -> Result<Option<T>, String> {
    let mut len_buf = [0u8; 4];
    match reader.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(format!("IPC read length error: {e}")),
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(format!("Invalid IPC frame length: {len}"));
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload).map_err(|e| format!("IPC read payload error: {e}"))?;
    serde_json::from_slice(&payload)
        .map(Some)
        .map_err(|e| format!("IPC deserialize error: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IpcRequest, IpcResponse, PROTOCOL_VERSION};
    use std::io::Cursor;

    #[test]
    fn frame_round_trip_multiple_messages() {
        let mut buf = Vec::new();
        write_frame(&mut buf, &IpcRequest::Ping).unwrap();
        write_frame(&mut buf, &IpcRequest::CreateSession { config: None }).unwrap();
        write_frame(
            &mut buf,
            &IpcResponse::Pong {
                protocol_version: PROTOCOL_VERSION,
                has_fivegram: true,
                active_sessions: 2,
            },
        )
        .unwrap();

        let mut cursor = Cursor::new(buf);
        assert!(matches!(read_frame::<_, IpcRequest>(&mut cursor).unwrap(), Some(IpcRequest::Ping)));
        assert!(matches!(
            read_frame::<_, IpcRequest>(&mut cursor).unwrap(),
            Some(IpcRequest::CreateSession { config: None })
        ));
        match read_frame::<_, IpcResponse>(&mut cursor).unwrap() {
            Some(IpcResponse::Pong { protocol_version, has_fivegram, active_sessions }) => {
                assert_eq!(protocol_version, PROTOCOL_VERSION);
                assert!(has_fivegram);
                assert_eq!(active_sessions, 2);
            }
            other => panic!("unexpected resp: {other:?}"),
        }
        assert!(read_frame::<_, IpcRequest>(&mut cursor).unwrap().is_none());
    }

    #[test]
    fn read_frame_clean_eof_returns_none() {
        let mut cursor = Cursor::new(Vec::<u8>::new());
        assert!(read_frame::<_, IpcRequest>(&mut cursor).unwrap().is_none());
    }

    #[test]
    fn read_frame_rejects_oversized_and_zero_length() {
        let too_large = (MAX_FRAME_BYTES as u32 + 1).to_le_bytes();
        let err = read_frame::<_, IpcRequest>(&mut Cursor::new(too_large.to_vec())).unwrap_err();
        assert!(err.contains("Invalid IPC frame length"), "got: {err}");

        let zero = 0u32.to_le_bytes();
        let err = read_frame::<_, IpcRequest>(&mut Cursor::new(zero.to_vec())).unwrap_err();
        assert!(err.contains("Invalid IPC frame length"), "got: {err}");
    }

    #[test]
    fn write_frame_rejects_oversized_payload() {
        let huge = IpcRequest::SyncContext {
            session_id: 1,
            surrounding_left: "a".repeat(MAX_FRAME_BYTES + 1),
        };
        let mut buf = Vec::new();
        let err = write_frame(&mut buf, &huge).unwrap_err();
        assert!(err.contains("IPC frame too large"), "got: {err}");
        assert!(buf.is_empty());
    }

    #[test]
    fn read_frame_errors_on_truncated_payload() {
        let mut raw = 16u32.to_le_bytes().to_vec();
        raw.extend_from_slice(b"{\"op\":\"p");
        let err = read_frame::<_, IpcRequest>(&mut Cursor::new(raw)).unwrap_err();
        assert!(err.contains("IPC read payload error"), "got: {err}");
    }
}
