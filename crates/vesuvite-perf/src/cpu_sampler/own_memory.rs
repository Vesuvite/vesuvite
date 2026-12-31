//! Fault-safe reads of our own address space: a bad address is an error, never a SIGSEGV or SIGBUS.

use std::io;

pub(super) fn read(address: usize, buffer: &mut [u8]) -> io::Result<()> {
    let local = libc::iovec {
        iov_base: buffer.as_mut_ptr().cast(),
        iov_len: buffer.len(),
    };
    let remote = libc::iovec {
        iov_base: address as *mut libc::c_void,
        iov_len: buffer.len(),
    };
    // SAFETY: the kernel writes only into `buffer` and validates the remote range itself.
    let read = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
    match usize::try_from(read) {
        Err(_) => Err(io::Error::last_os_error()),
        Ok(read) if read == buffer.len() => Ok(()),
        Ok(read) => Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "{read} of {} bytes at {address:#x} are readable",
                buffer.len()
            ),
        )),
    }
}
