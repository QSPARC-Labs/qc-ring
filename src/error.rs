//! The errors of this crate, and the length check behind most of them.

use core::fmt;

/// Errors returned by this crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// `r` is zero, or so large that the scratch buffer could not exist.
    InvalidDegree,
    /// A buffer has the wrong length.
    BufferLength {
        /// Which argument was wrong.
        buffer: Buffer,
        /// The length required (for scratch, the minimum).
        expected: usize,
        /// The length given.
        actual: usize,
    },
    /// [`Ring::invert`] does not support this `r`: it needs a prime `r` for
    /// which 2 generates the multiplicative group mod `r`, as in BIKE.
    ///
    /// [`Ring::invert`]: crate::Ring::invert
    InversionUnsupported,
}

/// Names the argument an [`Error::BufferLength`] refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Buffer {
    /// The output.
    Out,
    /// The left operand.
    A,
    /// The right operand.
    B,
    /// The scratch buffer.
    Scratch,
    /// The byte string of [`Ring::load_bytes`] or [`Ring::store_bytes`].
    ///
    /// [`Ring::load_bytes`]: crate::Ring::load_bytes
    /// [`Ring::store_bytes`]: crate::Ring::store_bytes
    Bytes,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDegree => {
                f.write_str("ring degree r must be positive and fit buffer sizes")
            }
            Self::BufferLength {
                buffer,
                expected,
                actual,
            } => {
                let bound = if *buffer == Buffer::Scratch {
                    "at least "
                } else {
                    ""
                };
                let unit = if *buffer == Buffer::Bytes {
                    "bytes"
                } else {
                    "words"
                };
                write!(
                    f,
                    "{buffer} buffer has {actual} {unit}, expected {bound}{expected}"
                )
            }
            Self::InversionUnsupported => {
                f.write_str("inversion needs a prime r for which 2 generates the group mod r")
            }
        }
    }
}

impl core::error::Error for Error {}

impl fmt::Display for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Out => "output",
            Self::A => "left operand",
            Self::B => "right operand",
            Self::Scratch => "scratch",
            Self::Bytes => "byte",
        })
    }
}

/// `Ok` if `actual` is `expected`, otherwise [`Error::BufferLength`]
/// naming `buffer`.
pub(crate) fn check_exact(buffer: Buffer, actual: usize, expected: usize) -> Result<(), Error> {
    if actual == expected {
        Ok(())
    } else {
        Err(Error::BufferLength {
            buffer,
            expected,
            actual,
        })
    }
}
