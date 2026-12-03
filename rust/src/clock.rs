//! Monotonic search clock.
//!
//! Native builds use [`std::time::Instant`] directly. Browser WebAssembly has
//! no host clock of its own, so the entry layer supplies `performance.now()`
//! through the `qbr.performance_now` import.

#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub use std::time::Instant;

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod web {
    use std::ops::{Add, Sub};
    use std::time::Duration;

    #[link(wasm_import_module = "qbr")]
    unsafe extern "C" {
        #[link_name = "performance_now"]
        fn imported_performance_now() -> f64;
    }

    /// A browser monotonic instant measured in milliseconds from an arbitrary
    /// origin, matching the semantics needed from `std::time::Instant`.
    #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
    pub struct Instant(f64);

    impl Instant {
        #[inline]
        pub fn now() -> Self {
            // SAFETY: the wasm entry crate imports this symbol from its loader,
            // which binds it to a synchronous, side-effect-free clock callback.
            let milliseconds = unsafe { imported_performance_now() };
            assert!(
                milliseconds.is_finite(),
                "qbr.performance_now returned a non-finite value"
            );
            Self(milliseconds)
        }

        #[inline]
        pub fn elapsed(&self) -> Duration {
            Self::now().saturating_duration_since(*self)
        }

        #[inline]
        pub fn duration_since(&self, earlier: Self) -> Duration {
            assert!(
                self.0 >= earlier.0,
                "supplied instant is later than self"
            );
            duration_from_milliseconds(self.0 - earlier.0)
        }

        #[inline]
        pub fn saturating_duration_since(&self, earlier: Self) -> Duration {
            duration_from_milliseconds((self.0 - earlier.0).max(0.0))
        }
    }

    impl Add<Duration> for Instant {
        type Output = Self;

        #[inline]
        fn add(self, duration: Duration) -> Self::Output {
            Self(self.0 + duration.as_secs_f64() * 1_000.0)
        }
    }

    impl Sub<Duration> for Instant {
        type Output = Self;

        #[inline]
        fn sub(self, duration: Duration) -> Self::Output {
            Self(self.0 - duration.as_secs_f64() * 1_000.0)
        }
    }

    #[inline]
    fn duration_from_milliseconds(milliseconds: f64) -> Duration {
        Duration::from_secs_f64(milliseconds / 1_000.0)
    }
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub use web::Instant;
