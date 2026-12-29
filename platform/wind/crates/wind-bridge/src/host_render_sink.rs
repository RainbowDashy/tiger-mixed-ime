//! host-render 推帧抽象：forwarder 经此把 push 帧 fanout 给客户端，解耦 + 可测。
pub trait HostRenderSink: Send + Sync {
    fn push_frame(&self, frame: &[u8]);

    /// 推帧并返回是否至少被一个已连接客户端成功入队。
    /// 默认转发给 [`Self::push_frame`] 并返回 `true`（兼容内存测试桩）。
    fn try_push_frame(&self, frame: &[u8]) -> bool {
        self.push_frame(frame);
        true
    }
}
