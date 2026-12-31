//! What streamed textures ask of the card's memory, in order, for a file (`VSV_STREAMED_TRACE`): one line `+ <memory> <offset> <size> <alignment>` for each that is placed and `- <memory> <offset> <size>` for each that goes. `what_a_trace_leaves_free_by_block_size` runs such a file through the blocks at other sizes.

use std::io::Write;
use std::sync::{Mutex, OnceLock};

use super::AllocToken;

fn file() -> Option<&'static Mutex<std::io::BufWriter<std::fs::File>>> {
    static FILE: OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = OnceLock::new();
    FILE.get_or_init(|| {
        let path = std::env::var_os("VSV_STREAMED_TRACE")?;
        match std::fs::File::create(&path) {
            Ok(file) => Some(Mutex::new(std::io::BufWriter::new(file))),
            Err(error) => {
                tracing::error!(path = %path.to_string_lossy(), %error, "VSV_STREAMED_TRACE: the file could not be made; nothing is written");
                None
            }
        }
    })
    .as_ref()
}

fn write(line: impl FnOnce() -> String) {
    static FAILED: std::sync::Once = std::sync::Once::new();
    let Some(file) = file() else { return };
    if let Err(error) = writeln!(file.lock().unwrap_or_else(|e| e.into_inner()), "{}", line()) {
        FAILED.call_once(|| tracing::error!(%error, "VSV_STREAMED_TRACE: a line could not be written; the file is not whole"));
    }
}

fn place(token: &AllocToken) -> String {
    use ash::vk::Handle;
    format!("{:x} {:x} {}", token.memory.as_raw(), token.offset, token.size)
}

/// Called before the place can be freed.
pub(super) fn placed(token: &AllocToken, align: u64) {
    write(|| format!("+ {} {align}", place(token)));
}

/// Called before another can be placed there.
pub(super) fn goes(token: &AllocToken) {
    write(|| format!("- {}", place(token)));
}

#[cfg(test)]
mod tests {
    use super::super::manager::{PlacedRange, streamed_route_for};
    use super::super::*;

    const MIB: u64 = 1 << 20;

    /// The memory held and asked for, MiB: at each eighth of the trace, at its end, and the most held.
    #[derive(Debug, Default, PartialEq)]
    struct Outcome {
        held: Vec<u64>,
        asked: Vec<u64>,
        most: u64,
        /// Pieces of memory made.
        made: u64,
        alone_most: u64,
    }

    /// Large blocks of `block` bytes, else as the game has them.
    fn run(trace: &str, block: u64) -> Outcome {
        run_with(trace, |size, align| match streamed_route_for(size, align, block) {
            manager::StreamedRoute::Dedicated => None,
            manager::StreamedRoute::Block { bucket, block_size } => Some((u32::from(bucket), block_size)),
        })
    }

    /// `route` gives a texture's class and the size of that class's blocks; none: it is alone.
    fn run_with(trace: &str, route: impl Fn(u64, u64) -> Option<(u32, u64)>) -> Outcome {
        let mut pool = SlabPoolInner { next_slab_id: 1, slabs: HashMap::new(), by_bucket: HashMap::new() };
        let mut live: HashMap<(&str, &str), (Option<PlacedRange>, u64)> = HashMap::new();
        let mut out = Outcome::default();
        let (mut held, mut asked, mut alone) = (0, 0, 0);
        let lines: Vec<&str> = trace.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let mut words = line.split(' ');
            let mut word = || words.next().unwrap_or_else(|| panic!("line {i} is not whole: {line}"));
            let (sign, at, size) = (word(), (word(), word()), word().parse::<u64>().unwrap());
            if sign == "+" {
                let align = word().parse().unwrap();
                let range = match route(size, align) {
                    None => {
                        (held, alone, out.made) = (held + size, alone + size, out.made + 1);
                        None
                    }
                    Some((class, block_size)) => {
                        // By memory type, which keeps any number of classes apart.
                        let key = (class, false, false, BUCKET_STREAMED_SMALL);
                        let range = pool.place(key, size, align).or_else(|| {
                            pool.insert(key, Slab::new(vk::DeviceMemory::null(), block_size, class, None, false, BUCKET_STREAMED_SMALL));
                            (held, out.made) = (held + block_size, out.made + 1);
                            pool.place(key, size, align)
                        });
                        Some(range.expect("fits a new block"))
                    }
                };
                asked += size;
                assert!(live.insert(at, (range, size)).is_none(), "line {i}: a place twice");
            } else {
                let (range, was) = live.remove(&at).unwrap_or_else(|| panic!("line {i}: not placed"));
                assert_eq!(was, size);
                asked -= size;
                match range {
                    None => (held, alone) = (held - size, alone - size),
                    Some(r) => held -= pool.release(r.slab_id, r.offset, size, |_| true).unwrap().returned.map_or(0, |s| s.size),
                }
            }
            out.most = out.most.max(held);
            out.alone_most = out.alone_most.max(alone);
            if (i + 1) * 8 / lines.len() != i * 8 / lines.len() {
                out.held.push(held / MIB);
                out.asked.push(asked / MIB);
            }
        }
        out.most /= MIB;
        out.alone_most /= MIB;
        out
    }

    #[test]
    fn a_trace_gives_the_memory_held_at_each_block_size() {
        // 24 MiB thrice, a small one, then two of the large go.
        let mb = 24 * MIB;
        let trace = format!("+ 1 0 {mb} 65536\n+ 1 1 {mb} 65536\n+ 2 0 {mb} 65536\n+ 3 0 4096 4096\n- 1 0 {mb}\n- 1 1 {mb}\n+ 1 0 4096 4096\n- 3 0 4096");
        assert_eq!(run(&trace, 64 * MIB), Outcome { held: vec![64, 64, 128, 144, 144, 80, 80, 80], asked: vec![24, 48, 72, 72, 48, 24, 24, 24], most: 144, made: 3, alone_most: 0 });
        assert_eq!(run(&trace, 32 * MIB), Outcome { held: vec![24, 48, 72, 88, 64, 40, 40, 40], asked: vec![24, 48, 72, 72, 48, 24, 24, 24], most: 88, made: 4, alone_most: 72 }, "over half a block: alone");
    }

    /// `VSV_STREAMED_TRACE_READ=<file>`: what that run's textures would take by block size.
    #[test]
    #[ignore = "needs a trace of a run"]
    fn what_a_trace_leaves_free_by_block_size() {
        let path = std::env::var_os("VSV_STREAMED_TRACE_READ").expect("VSV_STREAMED_TRACE_READ names a trace");
        let trace = std::fs::read_to_string(path).unwrap();
        // The last line of a run that was ended is cut.
        let whole = &trace[..trace.rfind('\n').expect("a whole line")];
        for block in [16, 24, 32, 48, 64] {
            let o = run(whole, block * MIB);
            let over: Vec<u64> = o.held.iter().zip(&o.asked).map(|(held, asked)| held - asked).collect();
            println!("{block} MiB: held {:?} unused {over:?} most {} memory made {} alone at most {} MiB", o.held, o.most, o.made, o.alone_most);
        }
        // Classes by size in KiB with blocks in MiB; what is larger is alone.
        let layouts: [&[(u64, u64)]; 9] = [
            &[(128, 16), (32 << 10, 64)],
            &[(128, 16), (1 << 10, 16), (32 << 10, 64)],
            &[(128, 16), (1 << 10, 16), (16 << 10, 32)],
            &[(128, 16), (1 << 10, 8), (16 << 10, 32)],
            &[(128, 8), (1 << 10, 8), (16 << 10, 32)],
            &[(128, 8), (512, 8), (4 << 10, 16)],
            &[(128, 16), (1 << 10, 16)],
            &[(128, 16), (2 << 10, 16)],
            &[(32, 8), (128, 8), (512, 8), (2 << 10, 16)],
        ];
        for layout in layouts {
            let o = run_with(whole, |size, _| layout.iter().zip(0..).find(|((most, _), _)| size <= most << 10).map(|(&(_, block), class)| (class, block * MIB)));
            let over: Vec<u64> = o.held.iter().zip(&o.asked).map(|(held, asked)| held - asked).collect();
            println!("{layout:?}: held {:?} unused {over:?} most {} memory made {} alone at most {} MiB", o.held, o.most, o.made, o.alone_most);
        }
    }
}
