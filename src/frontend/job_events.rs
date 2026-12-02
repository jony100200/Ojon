//! Bounded worker-to-desktop mailbox. Only explicitly lossy display messages
//! may be dropped. Critical messages receive backpressure, not silent loss.
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc, Arc,
};
use ui_platform::winit::event_loop::EventLoopProxy;

pub(super) const CAPACITY: usize = 128;
pub(super) const DRAIN_BUDGET: usize = 64;
struct Shared {
    wake: AtomicBool,
    dropped: AtomicUsize,
}
pub(super) struct EventSender<T> {
    tx: mpsc::SyncSender<T>,
    shared: Arc<Shared>,
    lossy: fn(&T) -> bool,
    proxy: Option<EventLoopProxy<()>>,
}
impl<T> Clone for EventSender<T> {
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
            shared: self.shared.clone(),
            lossy: self.lossy,
            proxy: self.proxy.clone(),
        }
    }
}
impl<T> EventSender<T> {
    pub(super) fn channel(lossy: fn(&T) -> bool) -> (Self, mpsc::Receiver<T>) {
        let (tx, rx) = mpsc::sync_channel(CAPACITY);
        (
            Self {
                tx,
                shared: Arc::new(Shared {
                    wake: AtomicBool::new(false),
                    dropped: AtomicUsize::new(0),
                }),
                lossy,
                proxy: None,
            },
            rx,
        )
    }
    pub(super) fn set_proxy(&mut self, proxy: EventLoopProxy<()>) {
        self.proxy = Some(proxy);
    }
    pub(super) fn send(&self, event: T) -> Result<(), mpsc::SendError<T>> {
        if (self.lossy)(&event) {
            match self.tx.try_send(event) {
                Ok(()) => {}
                Err(mpsc::TrySendError::Full(_)) => {
                    self.shared.dropped.fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
                Err(mpsc::TrySendError::Disconnected(e)) => return Err(mpsc::SendError(e)),
            }
        } else {
            self.tx.send(event)?;
        }
        if !self.shared.wake.swap(true, Ordering::AcqRel) {
            if let Some(proxy) = &self.proxy {
                let _ = proxy.send_event(());
            }
        }
        Ok(())
    }
    // Clear before draining: a producer racing with the drain either leaves a
    // message visible now or schedules another wakeup.
    pub(super) fn begin_drain(&self) -> usize {
        self.shared.wake.store(false, Ordering::Release);
        self.shared.dropped.swap(0, Ordering::Relaxed)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_display_logs_and_reliable_terminal_event() {
        let (tx, rx) = EventSender::channel(|n: &usize| *n == 0);
        for _ in 0..10_000 {
            tx.send(0).unwrap();
        }
        assert_eq!(tx.begin_drain(), 10_000 - CAPACITY);
        let worker = tx.clone();
        let t = std::thread::spawn(move || worker.send(42).unwrap());
        for _ in 0..CAPACITY {
            assert_eq!(rx.recv().unwrap(), 0);
        }
        assert_eq!(rx.recv().unwrap(), 42);
        t.join().unwrap();
        assert!(rx.try_recv().is_err());
    }
}
