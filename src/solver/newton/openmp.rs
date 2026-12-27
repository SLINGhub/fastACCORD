use std::sync::LazyLock;

use libloading::os::unix::Library;

struct OpenMp {
    get: unsafe extern "C" fn() -> i32,
    set: unsafe extern "C" fn(i32),
    _torch: Library,
}

static OPENMP: LazyLock<Option<OpenMp>> = LazyLock::new(|| {
    if !tch::utils::has_openmp() {
        return None;
    }
    // only look in the loaded libtorch and its dependencies, a second openmp runtime can conflict with torch
    let flags = libc::RTLD_NOLOAD | libc::RTLD_LOCAL | libc::RTLD_LAZY;
    // these are the openmp c signatures, keep the handle alive for as long as we use the symbols
    unsafe {
        let torch = Library::open(Some("@rpath/libtorch_cpu.dylib"), flags).ok()?;
        Some(OpenMp {
            get: *torch.get(b"omp_get_max_threads\0").ok()?,
            set: *torch.get(b"omp_set_num_threads\0").ok()?,
            _torch: torch,
        })
    }
});

pub(super) fn single_thread() -> Option<impl Drop> {
    // openmp stores this limit on the calling thread, keep the guard there too
    struct Restore(&'static OpenMp, i32, std::marker::PhantomData<*mut ()>);

    impl Drop for Restore {
        fn drop(&mut self) {
            unsafe { (self.0.set)(self.1) }
        }
    }

    let omp = OPENMP.as_ref()?;
    let previous = unsafe { (omp.get)() };
    if previous <= 1 {
        return None;
    }
    unsafe { (omp.set)(1) };
    Some(Restore(omp, previous, std::marker::PhantomData))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restores_the_worker_limit_after_a_nested_call() {
        if !tch::utils::has_openmp() {
            assert!(single_thread().is_none());
            return;
        }
        let before = tch::get_num_threads();
        {
            let _outer = single_thread();
            assert_eq!(tch::get_num_threads(), 1);
            assert!(single_thread().is_none());
        }
        assert_eq!(tch::get_num_threads(), before);
    }
}
