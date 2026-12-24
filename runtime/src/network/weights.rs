use super::{kernel, Linear, Norm};

const KANA: usize = 128;
const PHRASE: usize = 64;
const CTX_DIM: usize = 32;
const EDGE_CTX_DIM: usize = 16;

/// Parse the 16-byte LBQ header (without verifying payload CRC).
/// Returns `(d, layers, rank, pitch_counts, arch)`.
pub(super) fn parse_header(header: &[u8]) -> Result<(usize, usize, usize, [usize; 2], u8), String> {
    let header = header.get(..16).ok_or("truncated LBQ header")?;
    let (branches, arch) = match &header[..4] {
        b"LBQ1" => ([0, 0], 1),
        b"LBQ2" => ([1, 0], 1),
        b"LBQ3" => ([3, 0], 1),
        b"LBQ4" => ([3, 1], 1),
        b"LBQ5" => ([3, 3], 1),
        b"LBQ6" => ([0, 0], 2),
        b"LBQ7" => ([1, 0], 2),
        b"LBQ8" => ([3, 0], 2),
        b"LBQ9" => ([3, 1], 2),
        b"LBQA" => ([3, 3], 2),
        _ => return Err("unrecognized LBQ format".into()),
    };
    let read = |i| u16::from_le_bytes([header[i], header[i + 1]]) as usize;
    let (d, layers, rank) = (read(4), read(6), read(8));
    if !(8..=512).contains(&d)
        || d % 2 != 0
        || !(1..=32).contains(&layers)
        || !(4..=d).contains(&rank)
        || rank % 4 != 0
        || read(10) != 64
    {
        return Err("invalid LBQ dimensions".into());
    }
    Ok((d, layers, rank, branches, arch))
}

/// Exact `(groups, weight_bytes, is_q4)` tensor layout derived from an LBQ header,
/// matching `lexibit_yomi.model.tensor_layout` for LBE2 split-stream decoding.
pub(super) fn layout_specs(header: &[u8]) -> Result<Vec<(usize, usize, bool)>, String> {
    let (d, layers, rank, pitch_counts, arch) = parse_header(header)?;
    let p = d / 2;
    let h = 2 * d;
    let mut specs = Vec::new();
    let push_spec = |specs: &mut Vec<(usize, usize, bool)>, count: usize, q4: bool| {
        let groups = count.div_ceil(64);
        let weight_bytes = if q4 { count.div_ceil(2) } else { count };
        specs.push((groups, weight_bytes, q4));
    };
    let push_matrix = |specs: &mut Vec<(usize, usize, bool)>, rows: usize, cols: usize| {
        let count = rows * cols;
        push_spec(specs, count, count >= 8192);
    };
    let push_linear = |specs: &mut Vec<(usize, usize, bool)>, out: usize, inp: usize, bias: bool| {
        push_matrix(specs, out, inp);
        if bias {
            push_spec(specs, out, false);
        }
    };
    let push_norm = |specs: &mut Vec<(usize, usize, bool)>, dim: usize| {
        push_spec(specs, dim, false);
        push_spec(specs, dim, false);
    };

    push_matrix(&mut specs, 1024, d); // chars
    push_spec(&mut specs, 1024 * p, false); // parts (always int8)
    push_linear(&mut specs, d, p, false); // compose
    push_linear(&mut specs, d, 8, false); // inject
    for _ in 0..layers {
        push_norm(&mut specs, d);
        push_linear(&mut specs, 2 * h, d, true);
        push_spec(&mut specs, 5 * h, false); // dw weight (3D -> int8)
        push_spec(&mut specs, h, false); // dw bias
        push_linear(&mut specs, d, h, true);
    }
    push_norm(&mut specs, d);
    push_linear(&mut specs, 3 * rank, d, false);
    push_linear(&mut specs, d, rank, false);
    push_norm(&mut specs, d);
    push_linear(&mut specs, h, d, true);
    push_linear(&mut specs, d, h, true);
    push_norm(&mut specs, d);
    push_matrix(&mut specs, KANA, 32);
    if arch == 2 {
        push_matrix(&mut specs, 256, EDGE_CTX_DIM);
    }
    let tail = 32 + if arch == 2 { EDGE_CTX_DIM } else { 0 } + 8;
    push_linear(&mut specs, p, 3 * d + tail, true);
    push_linear(&mut specs, 7, p, true);
    push_linear(&mut specs, 64, d, true);
    push_linear(&mut specs, 4 * KANA, 64, true);

    for pitch_count in pitch_counts.into_iter().filter(|&n| n != 0) {
        push_matrix(&mut specs, 256, 16);
        push_matrix(&mut specs, KANA, 12);
        if arch == 2 {
            push_linear(&mut specs, CTX_DIM, d, true);
            push_linear(&mut specs, PHRASE, PHRASE + CTX_DIM, true);
        } else {
            push_linear(&mut specs, PHRASE, PHRASE, true);
        }
        for _ in 0..pitch_count {
            for _ in 0..4 {
                push_norm(&mut specs, PHRASE);
                push_linear(&mut specs, PHRASE, 3 * PHRASE, true);
            }
            push_norm(&mut specs, PHRASE);
            push_linear(&mut specs, 5, PHRASE, true);
        }
    }
    Ok(specs)
}

/// The LBQ tensor order determines shapes, bit widths and scale counts.
pub(super) struct Reader<'a>(&'a [u8]);

pub(super) type OpenResult<'a> = (Reader<'a>, usize, usize, usize, [usize; 2], u8);

impl<'a> Reader<'a> {
    pub fn open(data: &'a [u8]) -> Result<OpenResult<'a>, String> {
        let (d, layers, rank, branches, arch) = parse_header(data)?;
        let header = &data[..16];
        let mut crc = crc32fast::Hasher::new();
        crc.update(&header[..12]);
        crc.update(&data[16..]);
        if crc.finalize().to_le_bytes() != header[12..16] {
            return Err("LBQ checksum mismatch".into());
        }
        Ok((Self(&data[16..]), d, layers, rank, branches, arch))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (head, rest) = self.0.split_at_checked(n).ok_or("truncated LBQ tensor")?;
        self.0 = rest;
        Ok(head)
    }

    fn tensor(&mut self, count: usize, q4: bool) -> Result<Vec<f32>, String> {
        let scales = self.take(count.div_ceil(64) * 2)?;
        let packed = self.take(if q4 { count.div_ceil(2) } else { count })?;
        let mut result = Vec::with_capacity(count);
        let block = if q4 { 32 } else { 64 };
        for (s, values) in scales.as_chunks::<2>().0.iter().zip(packed.chunks(block)) {
            let scale = decode_scale(u16::from_le_bytes([s[0], s[1]]))?;
            for &byte in values {
                let v = byte as i8;
                if q4 {
                    result.push(f32::from((v << 4) >> 4) * scale);
                    if result.len() < count {
                        result.push(f32::from(v >> 4) * scale);
                    }
                } else {
                    result.push(f32::from(v) * scale);
                }
            }
        }
        Ok(result)
    }

    pub fn int8(&mut self, count: usize) -> Result<Vec<f32>, String> {
        self.tensor(count, false)
    }

    pub fn matrix(&mut self, rows: usize, columns: usize) -> Result<Vec<f32>, String> {
        self.tensor(rows * columns, rows * columns >= 8192)
    }

    pub fn norm(&mut self, d: usize) -> Result<Norm, String> {
        Ok(Norm {
            gain: self.int8(d)?,
            bias: self.int8(d)?,
        })
    }

    pub fn linear_raw(
        &mut self,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let weight = self.matrix(output, input)?;
        let bias = if bias {
            self.int8(output)?
        } else {
            vec![0.; output]
        };
        Ok((weight, bias))
    }

    pub fn linear(&mut self, input: usize, output: usize, bias: bool) -> Result<Linear, String> {
        let (raw, bias) = self.linear_raw(input, output, bias)?;
        let weight = kernel::pack(raw, input, output);
        Ok(Linear {
            input,
            output,
            weight,
            bias,
        })
    }

    pub fn finish(self) -> Result<(), String> {
        if !self.0.is_empty() {
            return Err("trailing LBQ data".into());
        }
        Ok(())
    }
}

fn decode_scale(s: u16) -> Result<f32, String> {
    match s {
        // Positive, finite binary16 only. Subnormals are multiples of 2^-24.
        1..=1023 => Ok(f32::from(s) / 16_777_216.),
        1024..=0x7bff => Ok(f32::from_bits((u32::from(s) + (112 << 10)) << 13)),
        _ => Err("invalid LBQ scale".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_scale_and_signed_nibbles() {
        assert_eq!(decode_scale(1), Ok(2f32.powi(-24)));
        assert_eq!(decode_scale(1024), Ok(2f32.powi(-14)));
        assert_eq!(decode_scale(0x3c00), Ok(1.0));
        assert_eq!(decode_scale(0x7bff), Ok(65504.));
        for s in [0, 0x8000, 0x7c00, 0x7e00, 0xbc00] {
            assert!(decode_scale(s).is_err());
        }
        let mut r = Reader(&[0, 0x38, 0x79, 0xf1, 0x0a]);
        assert_eq!(r.tensor(5, true).unwrap(), [-3.5, 3.5, 0.5, -0.5, -3.]);
        r.finish().unwrap();
    }
}
