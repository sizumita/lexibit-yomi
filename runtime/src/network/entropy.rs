//! LBE1 transport decoder. The payload is opaque to this module.
//! Reuse the runtime's existing crc32fast dependency; no allocation per symbol.

const SCALE: usize = 1 << 12;
const MASK: u32 = SCALE as u32 - 1;
const LOW: u32 = 1 << 16;
const MAX_BYTES: usize = 64 << 20;
const HEADER: usize = 16 + 256 * 2 + 4 * 4;

// A group of four symbols consumes at most four 16-bit words. An
// incomplete last lookahead is zero-filled; consumption is still checked.
#[inline(always)]
fn lookahead(input: &[u8]) -> u64 {
    if let Some(bytes) = input.first_chunk::<8>() {
        u64::from_le_bytes(*bytes)
    } else {
        let mut padded = [0u8; 8];
        padded[..input.len()].copy_from_slice(input);
        u64::from_le_bytes(padded)
    }
}

#[inline(always)]
fn symbol(state: &mut u32, table: &[u32; SCALE], look: &mut u64, consumed: &mut usize) -> u8 {
    let slot = table[(*state & MASK) as usize];
    let freq = 1 + ((slot >> 8) & MASK);
    // state >> 12 < 2^20, freq <= 4096, offset < freq. The product plus
    // offset fits u32 even for the single-symbol case (freq == 4096).
    let x = (*state >> 12) * freq + (slot >> 20);
    let refill = x < LOW;
    let filled = (x << 16) | (*look as u32 & 0xffff);
    *state = if refill { filled } else { x };
    *look >>= u32::from(refill) * 16;
    *consumed += usize::from(refill) * 2;
    slot as u8
}

/// Decode one bounded stream. The caller handles magic dispatch and parses
/// the resulting bytes in their original format.
pub fn unpack(data: &[u8]) -> Result<Vec<u8>, String> {
    let (header, mut input) = data
        .split_at_checked(HEADER)
        .ok_or("truncated LBE1 header")?;
    let word =
        |i: usize| u32::from_le_bytes([header[i], header[i + 1], header[i + 2], header[i + 3]]);
    let n = word(4) as usize;
    let size = word(8) as usize;
    if &header[..4] != b"LBE1"
        || n > MAX_BYTES
        || size > 2 * n
        || size & 1 != 0
        || size != input.len()
    {
        return Err("invalid LBE1 header".into());
    }
    let mut states = [word(528), word(532), word(536), word(540)];
    if states.iter().any(|&x| x < LOW) {
        return Err("invalid LBE1 state".into());
    }
    let mut table = [0u32; SCALE];
    let mut used = 0;
    for (symbol, pair) in header[16..528].as_chunks::<2>().0.iter().enumerate() {
        let f = usize::from(u16::from_le_bytes([pair[0], pair[1]]));
        if f == 0 {
            continue;
        }
        let end = used + f;
        let cells = table.get_mut(used..end).ok_or("invalid LBE1 frequency")?;
        let low = ((f as u32 - 1) << 8) | symbol as u32;
        for (offset, slot) in cells.iter_mut().enumerate() {
            *slot = ((offset as u32) << 20) | low;
        }
        used = end;
    }
    if used != SCALE {
        return Err("incomplete LBE1 frequency table".into());
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(n)
        .map_err(|_| "LBE1 allocation failed")?;
    output.resize(n, 0);
    let (groups, tail) = output.as_chunks_mut::<4>();
    for row in groups {
        let mut look = lookahead(input);
        let mut consumed = 0;
        // Keep independent states visible at opt-level 2, including in Wasm.
        row[0] = symbol(&mut states[0], &table, &mut look, &mut consumed);
        row[1] = symbol(&mut states[1], &table, &mut look, &mut consumed);
        row[2] = symbol(&mut states[2], &table, &mut look, &mut consumed);
        row[3] = symbol(&mut states[3], &table, &mut look, &mut consumed);
        input = input.get(consumed..).ok_or("truncated LBE1 word")?;
    }
    let mut look = lookahead(input);
    let mut consumed = 0;
    for (out, state) in tail.iter_mut().zip(&mut states) {
        *out = symbol(state, &table, &mut look, &mut consumed);
    }
    if consumed != input.len() || states != [LOW; 4] {
        return Err("invalid LBE1 stream termination".into());
    }
    let mut crc = crc32fast::Hasher::new();
    crc.update(&header[..12]);
    crc.update(&header[16..]);
    crc.update(&output);
    if word(12) != crc.finalize() {
        return Err("LBE1 checksum mismatch".into());
    }
    Ok(output)
}

/// Decode an LBE2 split-4 rANS container back into a raw LBQ byte vector.
/// `specs` yields `(groups, weight_bytes, is_q4)` in exact LBQ tensor order.
pub fn unpack_split<F>(data: &[u8], layout: F) -> Result<Vec<u8>, String>
where
    F: FnOnce(&[u8]) -> Result<Vec<(usize, usize, bool)>, String>,
{
    const SPLIT_HEADER: usize = 36;
    let (header, rest) = data
        .split_at_checked(SPLIT_HEADER)
        .ok_or("truncated LBE2 header")?;
    if &header[..4] != b"LBE2" || &header[4..7] != b"LBQ" {
        return Err("invalid LBE2 header".into());
    }
    let lbq_header = &header[4..20];
    let specs = layout(lbq_header)?;
    let word = |i: usize| {
        u32::from_le_bytes([header[i], header[i + 1], header[i + 2], header[i + 3]]) as usize
    };
    let lens = [word(20), word(24), word(28), word(32)];
    let total = lens
        .iter()
        .try_fold(0usize, |acc, &x| acc.checked_add(x))
        .ok_or("LBE2 length overflow")?;
    if total != rest.len() {
        return Err("invalid LBE2 stream lengths".into());
    }
    let mut cursor = 0;
    let mut parts = Vec::with_capacity(4);
    for len in lens {
        parts.push(unpack(&rest[cursor..cursor + len])?);
        cursor += len;
    }
    let [scale_lo, scale_hi, w4, w8] = <[Vec<u8>; 4]>::try_from(parts).unwrap();
    let out_len = 16 + scale_lo.len() + scale_hi.len() + w4.len() + w8.len();
    if out_len > MAX_BYTES {
        return Err("oversized LBE2 output".into());
    }
    let mut raw = Vec::with_capacity(out_len);
    raw.extend_from_slice(lbq_header);
    let (mut i_s, mut i_w4, mut i_w8) = (0usize, 0usize, 0usize);
    for (groups, weight_bytes, is_q4) in specs {
        let s_end = i_s.checked_add(groups).ok_or("LBE2 scale overflow")?;
        if s_end > scale_lo.len() || s_end > scale_hi.len() {
            return Err("truncated LBE2 scale stream".into());
        }
        for k in i_s..s_end {
            raw.push(scale_lo[k]);
            raw.push(scale_hi[k]);
        }
        i_s = s_end;
        if is_q4 {
            let end = i_w4.checked_add(weight_bytes).ok_or("LBE2 w4 overflow")?;
            let slice = w4.get(i_w4..end).ok_or("truncated LBE2 w4 stream")?;
            raw.extend_from_slice(slice);
            i_w4 = end;
        } else {
            let end = i_w8.checked_add(weight_bytes).ok_or("LBE2 w8 overflow")?;
            let slice = w8.get(i_w8..end).ok_or("truncated LBE2 w8 stream")?;
            raw.extend_from_slice(slice);
            i_w8 = end;
        }
    }
    if i_s != scale_lo.len() || i_s != scale_hi.len() || i_w4 != w4.len() || i_w8 != w8.len() {
        return Err("trailing LBE2 stream data".into());
    }
    Ok(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Known-answer vector encoded once by entropy.py. Includes four lanes,
    // multiple renormalization words, an incomplete group and seven symbols.
    fn example() -> Vec<u8> {
        let mut data = vec![0; HEADER];
        data[..4].copy_from_slice(b"LBE1");
        data[4..8].copy_from_slice(&37u32.to_le_bytes());
        data[8..12].copy_from_slice(&8u32.to_le_bytes());
        data[12..16].copy_from_slice(&[0x2a, 0x85, 0x1d, 0x46]);
        for (symbol, f) in [
            (32usize, 332u16),
            (33, 111),
            (97, 1661),
            (98, 664),
            (99, 332),
            (100, 332),
            (114, 664),
        ] {
            let i = 16 + 2 * symbol;
            data[i..i + 2].copy_from_slice(&f.to_le_bytes());
        }
        for (bytes, state) in data[528..].as_chunks_mut::<4>().0.iter_mut().zip([
            243_938_364u32,
            821_339,
            6_614_843,
            397_883,
        ]) {
            bytes.copy_from_slice(&state.to_le_bytes());
        }
        data.extend_from_slice(&[0xc2, 0xaf, 0xe0, 0x8f, 0x5f, 0x36, 0xb7, 0x18]);
        data
    }

    #[test]
    fn known_answer_and_single_symbol() {
        assert_eq!(
            unpack(&example()).unwrap(),
            b"abracadabra abracadabra abracadabra !"
        );
        for (len, symbol, check) in [
            (0u32, 0, [0x28, 0x94, 0xef, 0xdc]),
            (17u32, 65, [0x68, 0x60, 0x77, 0xc3]),
        ] {
            let mut data = vec![0u8; HEADER];
            data[..4].copy_from_slice(b"LBE1");
            data[4..8].copy_from_slice(&len.to_le_bytes());
            data[12..16].copy_from_slice(&check);
            let i = 16 + 2 * symbol;
            data[i..i + 2].copy_from_slice(&4096u16.to_le_bytes());
            for lane in data[528..].as_chunks_mut::<4>().0 {
                lane.copy_from_slice(&LOW.to_le_bytes());
            }
            assert_eq!(unpack(&data).unwrap(), vec![symbol as u8; len as usize]);
        }
    }

    #[test]
    fn rejects_truncation_trailing_data_and_damage() {
        let data = example();
        for cut in 0..data.len() {
            assert!(unpack(&data[..cut]).is_err());
        }
        for i in 0..data.len() {
            let mut bad = data.clone();
            bad[i] ^= 1;
            assert!(unpack(&bad).is_err(), "accepted altered byte {i}");
        }
        let mut bad = data.clone();
        bad.extend_from_slice(&[0, 0]);
        assert!(unpack(&bad).is_err());
        bad[8..12].copy_from_slice(&10u32.to_le_bytes());
        assert!(unpack(&bad).is_err());
        let mut bad = data;
        bad.truncate(HEADER + 6);
        bad[8..12].copy_from_slice(&6u32.to_le_bytes());
        assert!(unpack(&bad).is_err());
    }

    #[test]
    fn rejects_bounds_table_and_state_errors() {
        for (offset, value) in [
            (4usize, u32::MAX),
            (4, MAX_BYTES as u32 + 1),
            (4, 3),
            (8, u32::MAX),
            (8, 7),
            (16, u32::MAX),
            (528, LOW - 1),
            (532, 0),
            (536, u32::MAX),
            (540, LOW),
        ] {
            let mut data = example();
            data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            assert!(unpack(&data).is_err());
        }
        let mut data = example();
        data[16..528].fill(0);
        assert!(unpack(&data).is_err());
        data[16..18].copy_from_slice(&4096u16.to_le_bytes());
        data[528..544].fill(255);
        // Maximum frequency and state stress the exact 32-bit arithmetic
        // limit even in debug builds, where overflow would otherwise panic.
        assert!(unpack(&data).is_err());
    }
}
