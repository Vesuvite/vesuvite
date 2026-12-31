use super::*;

// Packets.

pub fn packet(data: &[u8], index: usize) -> Option<Packet> {
    let start = index.checked_mul(PACKET_BYTES)?;
    let b = data.get(start..)?.get(..4)?;
    let h = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    Some(Packet {
        frames: h >> 26,
        first_frame_bit: (h >> 11) & 0x7fff,
        skip: h & 0xff,
    })
}

/// On-demand source of 2 KiB XMA packets for frame traversal without copying an entire input run.
pub trait PacketSource {
    fn total_len(&self) -> usize;

    fn packet_header(&mut self, index: usize) -> Option<Packet> {
        packet(self.packet_bytes(index)?, 0)
    }

    fn packet_bytes(&mut self, index: usize) -> Option<&[u8]>;
}

impl PacketSource for &[u8] {
    #[inline]
    fn total_len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn packet_header(&mut self, index: usize) -> Option<Packet> {
        packet(self, index)
    }

    #[inline]
    fn packet_bytes(&mut self, index: usize) -> Option<&[u8]> {
        let start = index.checked_mul(PACKET_BYTES)?;
        let rest = self.get(start..)?;
        Some(&rest[..rest.len().min(PACKET_BYTES)])
    }
}

impl PacketSource for Cursor<'_> {
    #[inline]
    fn total_len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    fn packet_header(&mut self, index: usize) -> Option<Packet> {
        packet(self.data, index)
    }

    #[inline]
    fn packet_bytes(&mut self, index: usize) -> Option<&[u8]> {
        let start = index.checked_mul(PACKET_BYTES)?;
        let rest = self.data.get(start..)?;
        Some(&rest[..rest.len().min(PACKET_BYTES)])
    }
}

struct SourceCursor<'a, S: PacketSource> {
    source: &'a mut S,
    pos: usize,
}

impl<S: PacketSource> SourceCursor<'_, S> {
    fn bit(&mut self) -> Option<u32> {
        if self.pos.is_multiple_of(PACKET_BITS) {
            let previous = self.pos / PACKET_BITS;
            if previous > 0 {
                let skip = self.source.packet_header(previous - 1)?.skip as usize;
                self.pos = (previous + skip) * PACKET_BITS;
            }
            self.pos += HEADER_BITS;
        }
        let pkt = self.pos / PACKET_BITS;
        let off = (self.pos % PACKET_BITS) / 8;
        let byte = *self.source.packet_bytes(pkt)?.get(off)?;
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(bit as u32)
    }

    #[inline(always)]
    fn bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        let in_packet = self.pos % PACKET_BITS;
        if n <= 24 && in_packet > 0 && in_packet + (n as usize) <= PACKET_BITS {
            let pkt = self.pos / PACKET_BITS;
            let off = in_packet >> 3;
            if let Some(chunk) = self.source.packet_bytes(pkt)?.get(off..off + 4) {
                let shift = self.pos & 7;
                let raw = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                self.pos += n as usize;
                return Some((raw << shift) >> (32 - n));
            }
        }
        (0..n).try_fold(0, |v, _| Some(v << 1 | self.bit()?))
    }
}

#[cfg(test)]
impl Cursor<'_> {
    fn bit(&mut self) -> Option<u32> {
        if self.pos.is_multiple_of(PACKET_BITS) {
            // Leaving a packet: jump over the other streams' packets.
            let previous = self.pos / PACKET_BITS;
            if previous > 0 {
                let skip = packet(self.data, previous - 1)?.skip as usize;
                self.pos = (previous + skip) * PACKET_BITS;
            }
            self.pos += HEADER_BITS;
        }
        let byte = *self.data.get(self.pos / 8)?;
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(bit as u32)
    }

    #[inline(always)]
    pub(super) fn bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        let in_packet = self.pos % PACKET_BITS;
        if n <= 24
            && in_packet > 0
            && in_packet + (n as usize) <= PACKET_BITS
            && let Some(chunk) = self.data.get((self.pos >> 3)..(self.pos >> 3) + 4)
        {
            let shift = self.pos & 7;
            let raw = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            self.pos += n as usize;
            return Some((raw << shift) >> (32 - n));
        }
        (0..n).try_fold(0, |v, _| Some(v << 1 | self.bit()?))
    }

    /// A payload byte, MSB first. At a packet edge the individual bits
    /// may be separated by a header and other streams' packets.
    #[cfg(test)]
    pub(super) fn byte(&mut self) -> Option<u8> {
        let in_packet = self.pos % PACKET_BITS;
        if in_packet == 0 || in_packet > PACKET_BITS - 8 {
            return self.bits(8).map(|v| v as u8);
        }
        let at = self.pos / 8;
        let shift = self.pos % 8;
        let first = *self.data.get(at)?;
        let byte = if shift == 0 {
            first
        } else {
            (first << shift) | (self.data.get(at + 1)? >> (8 - shift))
        };
        self.pos += 8;
        Some(byte)
    }
}

/// Reads the frame starting at bit `start` from an on-demand `PacketSource` into `out`.
pub fn read_frame_from_into<S: PacketSource>(
    source: &mut S,
    start: usize,
    out: &mut Vec<u8>,
) -> Option<FrameMeta> {
    out.clear();
    let bits = {
        let mut cursor = SourceCursor { source, pos: start };
        cursor.bits(LENGTH_BITS)? as usize
    };
    if bits <= LENGTH_BITS as usize || bits == 0x7fff {
        return None;
    }
    let need = bits.div_ceil(8);
    out.reserve(need);
    let end = {
        let mut cursor = SourceCursor { source, pos: start };
        let mut rem_bytes = bits / 8;
        while rem_bytes > 0 {
            let in_packet = cursor.pos % PACKET_BITS;
            if in_packet == 0 {
                let previous = cursor.pos / PACKET_BITS;
                if previous > 0 {
                    let skip = cursor.source.packet_header(previous - 1)?.skip as usize;
                    cursor.pos = (previous + skip) * PACKET_BITS;
                }
                cursor.pos += HEADER_BITS;
            }
            let in_packet = cursor.pos % PACKET_BITS;
            let avail_bytes = (PACKET_BITS - in_packet) / 8;
            if avail_bytes == 0 {
                out.push(cursor.bits(8)? as u8);
                rem_bytes -= 1;
                continue;
            }
            let n = rem_bytes.min(avail_bytes);
            let pkt = cursor.pos / PACKET_BITS;
            let off = in_packet / 8;
            let shift = cursor.pos & 7;
            let bytes = cursor.source.packet_bytes(pkt)?;
            if shift == 0 {
                out.extend_from_slice(bytes.get(off..off + n)?);
            } else {
                let src = bytes.get(off..off + n + 1)?;
                let rshift = 8 - shift;
                out.extend(src.windows(2).map(|pair| (pair[0] << shift) | (pair[1] >> rshift)));
            }
            cursor.pos += n * 8;
            rem_bytes -= n;
        }
        let tail = (bits % 8) as u32;
        if tail != 0 {
            out.push((cursor.bits(tail)? << (8 - tail)) as u8);
        }
        cursor.pos
    };
    let next = next_frame_from(source, start, end);
    Some(FrameMeta { bits, start, next })
}

/// Reads the frame starting at bit `start` into `out` (cleared and reused), returning its length and next-frame offset.
pub fn read_frame_into(data: &[u8], start: usize, out: &mut Vec<u8>) -> Option<FrameMeta> {
    let mut cursor = Cursor { data, pos: start };
    let at = cursor.pos;
    read_frame_from_into(&mut cursor, at, out)
}

/// Reads the frame starting at bit `start` (a frame start inside a packet's
/// payload) of `data`, a buffer of whole packets of one stream.
pub fn read_frame(data: &[u8], start: usize) -> Option<Frame> {
    let mut out = Vec::new();
    let meta = read_frame_into(data, start, &mut out)?;
    Some(Frame {
        data: out,
        bits: meta.bits,
        start: meta.start,
        next: meta.next,
    })
}

/// Where the frame after the one at `start`..`end` begins: right after it,
/// unless it was the last frame to begin in its packet and the rest of that
/// packet is padding.
fn next_frame_from<S: PacketSource>(source: &mut S, start: usize, end: usize) -> Option<usize> {
    let index = start / PACKET_BITS;
    let header = source.packet_header(index)?;
    let mut at = index * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    let mut number = 0;
    let packet_end = (index + 1) * PACKET_BITS;
    while at < start {
        let bits = if at + LENGTH_BITS as usize <= packet_end
            && let Some(chunk) = source.packet_bytes(index)?.get((at % PACKET_BITS) >> 3..((at % PACKET_BITS) >> 3) + 4)
        {
            let raw = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            ((raw << (at & 7)) >> (32 - LENGTH_BITS)) as usize
        } else {
            let mut cursor = SourceCursor { source, pos: at };
            cursor.bits(LENGTH_BITS)? as usize
        };
        // The same rule as `read_frame`: a length that does not cover its own
        // field is not a frame. A zero length would never move `at`, so a
        // damaged packet would loop here for good.
        if bits <= LENGTH_BITS as usize {
            return None;
        }
        at += bits;
        number += 1;
    }
    let last = number + 1 >= header.frames;
    let mut end = end;
    let end_packet = end / PACKET_BITS;
    // A frame that ends in a packet where no frame begins (the tail of a frame
    // that crossed packets, then padding) is the last one before the next
    // packet that has frames.
    let ends_in_packet_without_frames =
        end_packet != index && !end.is_multiple_of(PACKET_BITS) && source.packet_header(end_packet)?.frames == 0;
    if end.is_multiple_of(PACKET_BITS) || (last && end_packet == index) || ends_in_packet_without_frames {
        // The next frame begins in the next packet of this stream that has one;
        // a packet with none (a frame spans all of it) holds no start.
        let last_packet = (end - 1) / PACKET_BITS;
        let skip = if last_packet == index {
            header.skip
        } else {
            source.packet_header(last_packet)?.skip
        } as usize;
        let mut next = last_packet + 1 + skip;
        let mut header = source.packet_header(next)?;
        while header.frames == 0 {
            next += 1 + header.skip as usize;
            header = source.packet_header(next)?;
        }
        end = next * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    }
    (end / 8 < source.total_len()).then_some(end)
}
