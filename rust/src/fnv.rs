//! FNV-1a 64-bit state hashing used by the differential protocol.

pub fn fnv1a64(text: &str) -> u64 {
    let mut hash = 14_695_981_039_346_656_037u64;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(1_099_511_628_211);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::fnv1a64;

    #[test]
    fn known_start_hash() {
        assert_eq!(
            fnv1a64("p0=e1;p1=e9;w0=10;w1=10;h=-;v=-;t=0"),
            5_021_154_840_786_484_320
        );
    }
}
