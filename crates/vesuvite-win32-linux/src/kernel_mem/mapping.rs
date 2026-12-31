use super::*;

pub(super) fn create_memfd_mapping(max_high: u32, max_low: u32) -> usize {
    let size = ((u64::from(max_high) << 32) | u64::from(max_low)) as usize;
    let aligned = align_up(size.max(PAGE_SIZE), PAGE_SIZE);
    let name = CString::new("vesuvite_xmem").unwrap();
    let fd = unsafe {
        libc::syscall(libc::SYS_memfd_create, name.as_ptr(), libc::MFD_CLOEXEC) as libc::c_int
    };
    if fd < 0 {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return 0;
    }
    let rc = unsafe { libc::ftruncate(fd, aligned as libc::off_t) };
    if rc != 0 {
        unsafe {
            libc::close(fd);
        }
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return 0;
    }
    handles::insert_custom(Arc::new(MemfdSection { fd, size: aligned }))
}

pub(super) fn create_file_mapping(file: usize, protect: u32, max_high: u32, max_low: u32) -> usize {
    if file != 0 && file != handles::INVALID_HANDLE_VALUE {
        let Some((fd, file_size)) = crate::kernel_fs::dup_file_fd_and_size(file) else {
            set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        let req_size = ((u64::from(max_high) << 32) | u64::from(max_low)) as usize;
        let map_size = if req_size == 0 {
            file_size as usize
        } else {
            req_size
        };
        if map_size == 0 {
            unsafe { libc::close(fd) };
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let base_prot = protect & 0xFF;
        if req_size > file_size as usize
            && matches!(base_prot, PAGE_READWRITE | PAGE_EXECUTE_READWRITE)
            && unsafe { libc::ftruncate(fd, req_size as libc::off_t) } != 0
        {
            unsafe { libc::close(fd) };
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        }
        return handles::insert_custom(Arc::new(MemfdSection { fd, size: map_size }));
    }
    create_memfd_mapping(max_high, max_low)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateFileMappingW(
    file: usize,
    _sa: *const c_void,
    protect: u32,
    max_high: u32,
    max_low: u32,
    _name: *const u16,
) -> usize {
    create_file_mapping(file, protect, max_high, max_low)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateFileMappingA(
    file: usize,
    _sa: *const c_void,
    protect: u32,
    max_high: u32,
    max_low: u32,
    _name: *const i8,
) -> usize {
    create_file_mapping(file, protect, max_high, max_low)
}

pub(super) fn map_view_internal(
    mapping: usize,
    base_hint: usize,
    offset: u64,
    view_size: usize,
    alloc_type: u32,
    posix_prot: libc::c_int,
    win_prot: u32,
    copy_on_write: bool,
) -> *mut c_void {
    let Some(sec) = handles::get_custom::<MemfdSection>(mapping) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return ptr::null_mut();
    };
    let len = if view_size == 0 {
        align_up(sec.size.saturating_sub(offset as usize), PAGE_SIZE)
    } else {
        align_up(view_size, PAGE_SIZE)
    };
    if len == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let replace_placeholder = base_hint != 0 && (alloc_type & MEM_REPLACE_PLACEHOLDER) != 0;
    let mut flags = if copy_on_write {
        libc::MAP_PRIVATE
    } else {
        libc::MAP_SHARED
    };
    if base_hint != 0 {
        if replace_placeholder {
            flags |= libc::MAP_FIXED;
        } else {
            flags |= libc::MAP_FIXED_NOREPLACE;
        }
    }
    let hint_end = base_hint.saturating_add(len);
    let mut table = loop {
        let book = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
        if base_hint == 0 {
            break book;
        }
        if has_overlapping_retiring(&book.pending, base_hint, hint_end) {
            wait_for_retire_epoch(
                book,
                #[cfg(test)]
                Some(TestSite::RecommitWaiting),
            );
            continue;
        }
        if has_overlapping_release(&book.pending, base_hint, hint_end) {
            set_last_error(ERROR_INVALID_ADDRESS);
            return ptr::null_mut();
        }
        break book;
    };
    if replace_placeholder {
        let Some(existing) = find_vma_entry(&table, base_hint) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return ptr::null_mut();
        };
        if existing.state != MEM_RESERVE || hint_end > existing.base.saturating_add(existing.len) {
            set_last_error(ERROR_INVALID_ADDRESS);
            return ptr::null_mut();
        }
    }
    let mapped = unsafe {
        libc::mmap(
            base_hint as *mut c_void,
            len,
            posix_prot,
            flags,
            sec.fd,
            offset as libc::off_t,
        )
    };
    if mapped == libc::MAP_FAILED {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    }
    let base = mapped as usize;
    if replace_placeholder {
        // A retired decommit still pending here must not take the view's pages later.
        let _ = carve_pending(&mut table.pending, base, base.saturating_add(len));
        // The view splits the placeholder: what is left either side becomes an allocation of its own, which a private release cannot reach across the view.
        split_allocation(&mut table, base, base.saturating_add(len));
    }
    let _ = update_vma_range(
        &mut table,
        base,
        base.saturating_add(len),
        Some(MEM_COMMIT),
        win_prot,
    );
    table.insert(
        base,
        VmaEntry {
            base,
            len,
            state: MEM_COMMIT,
            mem_type: MEM_MAPPED,
            protect: win_prot,
            alloc_base: base,
            alloc_protect: win_prot,
        },
    );
    mapped
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn MapViewOfFile(
    mapping: usize,
    desired_access: u32,
    offset_high: u32,
    offset_low: u32,
    bytes_to_map: usize,
) -> *mut c_void {
    let offset = (u64::from(offset_high) << 32) | u64::from(offset_low);
    let (posix_prot, win_prot) = file_map_access_to_prot(desired_access);
    let cow = (desired_access & FILE_MAP_COPY) != 0;
    map_view_internal(mapping, 0, offset, bytes_to_map, 0, posix_prot, win_prot, cow)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn MapViewOfFileEx(
    mapping: usize,
    desired_access: u32,
    offset_high: u32,
    offset_low: u32,
    bytes_to_map: usize,
    base_address: *mut c_void,
) -> *mut c_void {
    let offset = (u64::from(offset_high) << 32) | u64::from(offset_low);
    let (posix_prot, win_prot) = file_map_access_to_prot(desired_access);
    let cow = (desired_access & FILE_MAP_COPY) != 0;
    map_view_internal(
        mapping,
        base_address as usize,
        offset,
        bytes_to_map,
        0,
        posix_prot,
        win_prot,
        cow,
    )
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn MapViewOfFile3(
    mapping: usize,
    _process: usize,
    base_address: *mut c_void,
    offset: u64,
    view_size: usize,
    alloc_type: u32,
    page_protection: u32,
    _ext_params: *mut MemExtendedParameter,
    _param_count: u32,
) -> *mut c_void {
    let posix_prot = win_prot_to_posix(page_protection);
    let cow = matches!(page_protection & 0xFF, PAGE_WRITECOPY | PAGE_EXECUTE_WRITECOPY);
    map_view_internal(
        mapping,
        base_address as usize,
        offset,
        view_size,
        alloc_type,
        posix_prot,
        page_protection,
        cow,
    )
}

pub(super) fn unmap_view_internal(base_addr: usize, flags: u32) -> i32 {
    if base_addr == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    let keys: Vec<usize> = table
        .range(base_addr..)
        .map_while(|(&k, v)| (v.alloc_base == base_addr && v.mem_type == MEM_MAPPED).then_some(k))
        .collect();
    let Some(&last) = keys.last() else {
        set_last_error(ERROR_INVALID_ADDRESS);
        return 0;
    };
    let alloc_protect = table[&last].alloc_protect;
    let full_len = table[&last].base.saturating_add(table[&last].len) - base_addr;
    let preserve = (flags & MEM_PRESERVE_PLACEHOLDER) != 0;
    let rc = if preserve {
        let p = unsafe {
            libc::mmap(
                base_addr as *mut c_void,
                full_len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED { -1 } else { 0 }
    } else {
        unsafe { libc::munmap(base_addr as *mut c_void, full_len) }
    };
    if rc != 0 {
        set_last_error(if preserve { ERROR_NOT_ENOUGH_MEMORY } else { ERROR_INVALID_ADDRESS });
        return 0;
    }
    for k in &keys {
        table.remove(k);
    }
    update_guard_pages(base_addr, base_addr.saturating_add(full_len), 0);
    if preserve {
        table.insert(
            base_addr,
            VmaEntry {
                base: base_addr,
                len: full_len,
                state: MEM_RESERVE,
                mem_type: MEM_PRIVATE,
                protect: PAGE_NOACCESS,
                alloc_base: base_addr,
                alloc_protect,
            },
        );
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn UnmapViewOfFile(base_addr: *const c_void) -> i32 {
    unmap_view_internal(base_addr as usize, 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn UnmapViewOfFile2(
    _process: usize,
    base_addr: *mut c_void,
    unmap_flags: u32,
) -> i32 {
    unmap_view_internal(base_addr as usize, unmap_flags)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn UnmapViewOfFileEx(base_addr: *mut c_void, unmap_flags: u32) -> i32 {
    unmap_view_internal(base_addr as usize, unmap_flags)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn FlushViewOfFile(addr: *const c_void, bytes: usize) -> i32 {
    if addr.is_null() {
        return 1;
    }
    let start = page_down(addr as usize);
    let len = align_up(bytes.max(PAGE_SIZE), PAGE_SIZE);
    if unsafe { libc::msync(start as *mut c_void, len, libc::MS_SYNC) } != 0 {
        set_last_error(ERROR_INVALID_ADDRESS);
        return 0;
    }
    1
}
