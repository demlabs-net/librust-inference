//! OpenCL-бэкенд (этап 2). Минимум для замеров на Mali и первого ядра:
//! загрузка `libOpenCL` через `dlopen`, контекст/очередь, буферы, сборка
//! программы из исходника и запуск ядра.
//!
//! Почему dlopen, а не линковка: на телефоне Mali доступен только
//! bionic-процессам (`/vendor/lib64/libOpenCL.so` собран против bionic), а
//! ICD-лоадер Debian (`/usr/lib/aarch64-linux-gnu/libOpenCL.so.1`) в chroot
//! не видит ни одной платформы. Поэтому движок собирается под
//! `aarch64-linux-android` и грузит вендорский .so сам.
//!
//! Правило бэкендов: всё здесь — явный OpenCL, никаких CPU-фолбэков.
#![allow(non_snake_case)]
// Хендлы OpenCL — непрозрачные указатели, создать их можно только внутри
// `Ocl`; проверять каждый на валидность в рантайме смысла нет.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;

pub mod attn;
pub mod backend;
pub mod eltwise;
pub mod experts_cache;
pub mod gemm_dev;
pub mod inkling_ops;
pub mod iq3s;
pub mod moe_dev;
pub mod ops;
pub mod route_head;
pub mod tensor;

#[cfg(test)]
mod dotbench;

/// Опции сборки горячих ядер (`-DNT=..`, `-DROWS=..`): замеры и тюнинг.
/// Хранится в статике (ревью О5: `env::var` не в горячем цикле), меняется
/// программно — чтобы один процесс мог прогнать один и тот же forward с
/// РАЗНЫМ деревом редукции и сравнить логиты (одно-переменный опыт).
pub fn set_opts_override(v: Option<&str>) {
    let slot = OPTS_OVERRIDE.get_or_init(|| std::sync::Mutex::new(String::new()));
    let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
    g.clear();
    match v {
        Some(s) => g.push_str(s),
        None => {
            if let Ok(s) = std::env::var("INFER_OCL_OPTS") {
                g.push_str(&s);
            }
        }
    }
}

pub fn opts_override() -> String {
    let slot = OPTS_OVERRIDE
        .get_or_init(|| std::sync::Mutex::new(std::env::var("INFER_OCL_OPTS").unwrap_or_default()));
    slot.lock().unwrap_or_else(|e| e.into_inner()).clone()
}
static OPTS_OVERRIDE: std::sync::OnceLock<std::sync::Mutex<String>> = std::sync::OnceLock::new();

pub const CL_SUCCESS: i32 = 0;
const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
const CL_MEM_READ_ONLY: u64 = 1 << 2;
const CL_MEM_WRITE_ONLY: u64 = 1 << 1;
const CL_MEM_COPY_HOST_PTR: u64 = 1 << 5;
const CL_TRUE: u32 = 1;
const RTLD_NOW: i32 = 2;

pub type ClPlatformId = *mut c_void;
pub type ClDeviceId = *mut c_void;
pub type ClContext = *mut c_void;
pub type ClQueue = *mut c_void;
pub type ClProgram = *mut c_void;
pub type ClKernel = *mut c_void;
pub type ClMem = *mut c_void;
pub type ClEvent = *mut c_void;
/// Функции освобождения — нужны владельцам ядер (например `iq3s::Iq3sGemv`).
pub type ReleaseKernelFn = unsafe extern "C" fn(ClKernel) -> i32;
pub type ReleaseProgramFn = unsafe extern "C" fn(ClProgram) -> i32;
pub type ReleaseMemFn = unsafe extern "C" fn(ClMem) -> i32;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}

/// Загруженные точки входа OpenCL.
struct Fns {
    clGetPlatformIDs: unsafe extern "C" fn(u32, *mut ClPlatformId, *mut u32) -> i32,
    clGetDeviceIDs: unsafe extern "C" fn(ClPlatformId, u64, u32, *mut ClDeviceId, *mut u32) -> i32,
    clCreateContext: unsafe extern "C" fn(
        *const isize,
        u32,
        *const ClDeviceId,
        *const c_void,
        *mut c_void,
        *mut i32,
    ) -> ClContext,
    clCreateCommandQueue: unsafe extern "C" fn(ClContext, ClDeviceId, u64, *mut i32) -> ClQueue,
    clCreateBuffer: unsafe extern "C" fn(ClContext, u64, usize, *mut c_void, *mut i32) -> ClMem,
    clCreateProgramWithSource: unsafe extern "C" fn(
        ClContext,
        u32,
        *const *const c_char,
        *const usize,
        *mut i32,
    ) -> ClProgram,
    clBuildProgram: unsafe extern "C" fn(
        ClProgram,
        u32,
        *const ClDeviceId,
        *const c_char,
        *const c_void,
        *mut c_void,
    ) -> i32,
    clGetProgramBuildInfo:
        unsafe extern "C" fn(ClProgram, ClDeviceId, u32, usize, *mut c_void, *mut usize) -> i32,
    clCreateKernel: unsafe extern "C" fn(ClProgram, *const c_char, *mut i32) -> ClKernel,
    clSetKernelArg: unsafe extern "C" fn(ClKernel, u32, usize, *const c_void) -> i32,
    clEnqueueNDRangeKernel: unsafe extern "C" fn(
        ClQueue,
        ClKernel,
        u32,
        *const usize,
        *const usize,
        *const usize,
        u32,
        *const ClEvent,
        *mut ClEvent,
    ) -> i32,
    clEnqueueReadBuffer: unsafe extern "C" fn(
        ClQueue,
        ClMem,
        u32,
        usize,
        usize,
        *mut c_void,
        u32,
        *const ClEvent,
        *mut ClEvent,
    ) -> i32,
    clEnqueueWriteBuffer: unsafe extern "C" fn(
        ClQueue,
        ClMem,
        u32,
        usize,
        usize,
        *const c_void,
        u32,
        *const ClEvent,
        *mut ClEvent,
    ) -> i32,
    clFinish: unsafe extern "C" fn(ClQueue) -> i32,
    clReleaseMemObject: unsafe extern "C" fn(ClMem) -> i32,
    clReleaseKernel: unsafe extern "C" fn(ClKernel) -> i32,
    clReleaseProgram: unsafe extern "C" fn(ClProgram) -> i32,
    clReleaseCommandQueue: unsafe extern "C" fn(ClQueue) -> i32,
    clReleaseContext: unsafe extern "C" fn(ClContext) -> i32,
}

// SAFETY: хендлы OpenCL (платформа/девайс/контекст/очередь) по спецификации
// потокобезопасны; мы используем один контекст и очередь, а `Backend` требует
// Send+Sync от реализующего типа.
unsafe impl Send for Ocl {}
unsafe impl Sync for Ocl {}

/// Контекст OpenCL на GPU платформы 0.
pub struct Ocl {
    lib: *mut c_void,
    f: Fns,
    pub platform_name: String,
    pub device_name: String,
    ctx: ClContext,
    queue: ClQueue,
    dev: ClDeviceId,
}

fn ck(rc: i32, what: &str) -> Result<(), String> {
    if rc == CL_SUCCESS {
        Ok(())
    } else {
        Err(format!("{what}: OpenCL error {rc}"))
    }
}

impl Ocl {
    /// Открывает `libOpenCL.so.1` (или `libOpenCL.so`), берёт GPU-девайс.
    pub fn new() -> Result<Self, String> {
        let mut lib = ptr::null_mut();
        for name in [
            "libOpenCL.so.1",
            "libOpenCL.so",
            "/vendor/lib64/libOpenCL.so",
        ] {
            let c = CString::new(name).unwrap();
            unsafe { lib = dlopen(c.as_ptr(), RTLD_NOW) };
            if !lib.is_null() {
                break;
            }
        }
        if lib.is_null() {
            return Err("dlopen(libOpenCL) не удался".into());
        }
        unsafe fn sym<T>(lib: *mut c_void, name: &str) -> Result<T, String> {
            let c = CString::new(name).unwrap();
            let p = unsafe { dlsym(lib, c.as_ptr()) };
            if p.is_null() {
                let e = unsafe { dlerror() };
                let msg = if e.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
                };
                return Err(format!("dlsym({name}): {msg}"));
            }
            Ok(unsafe { std::mem::transmute_copy(&p) })
        }
        unsafe {
            let f = Fns {
                clGetPlatformIDs: sym(lib, "clGetPlatformIDs")?,
                clGetDeviceIDs: sym(lib, "clGetDeviceIDs")?,
                clCreateContext: sym(lib, "clCreateContext")?,
                clCreateCommandQueue: sym(lib, "clCreateCommandQueue")?,
                clCreateBuffer: sym(lib, "clCreateBuffer")?,
                clCreateProgramWithSource: sym(lib, "clCreateProgramWithSource")?,
                clBuildProgram: sym(lib, "clBuildProgram")?,
                clGetProgramBuildInfo: sym(lib, "clGetProgramBuildInfo")?,
                clCreateKernel: sym(lib, "clCreateKernel")?,
                clSetKernelArg: sym(lib, "clSetKernelArg")?,
                clEnqueueNDRangeKernel: sym(lib, "clEnqueueNDRangeKernel")?,
                clEnqueueReadBuffer: sym(lib, "clEnqueueReadBuffer")?,
                clEnqueueWriteBuffer: sym(lib, "clEnqueueWriteBuffer")?,
                clFinish: sym(lib, "clFinish")?,
                clReleaseMemObject: sym(lib, "clReleaseMemObject")?,
                clReleaseKernel: sym(lib, "clReleaseKernel")?,
                clReleaseProgram: sym(lib, "clReleaseProgram")?,
                clReleaseCommandQueue: sym(lib, "clReleaseCommandQueue")?,
                clReleaseContext: sym(lib, "clReleaseContext")?,
            };
            let mut np = 0u32;
            ck(
                (f.clGetPlatformIDs)(0, ptr::null_mut(), &mut np),
                "clGetPlatformIDs",
            )?;
            if np == 0 {
                return Err("платформ OpenCL нет".into());
            }
            let mut plats = vec![ptr::null_mut(); np as usize];
            ck(
                (f.clGetPlatformIDs)(np, plats.as_mut_ptr(), &mut np),
                "clGetPlatformIDs",
            )?;
            let plat = plats[0];
            let mut nd = 0u32;
            ck(
                (f.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut nd),
                "clGetDeviceIDs",
            )?;
            if nd == 0 {
                return Err("GPU-девайсов нет".into());
            }
            let mut devs = vec![ptr::null_mut(); nd as usize];
            ck(
                (f.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, nd, devs.as_mut_ptr(), &mut nd),
                "clGetDeviceIDs",
            )?;
            let dev = devs[0];
            let mut e = 0i32;
            let ctx =
                (f.clCreateContext)(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut e);
            ck(e, "clCreateContext")?;
            let queue = (f.clCreateCommandQueue)(ctx, dev, 0, &mut e);
            ck(e, "clCreateCommandQueue")?;
            Ok(Self {
                lib,
                f,
                platform_name: String::new(),
                device_name: String::new(),
                ctx,
                queue,
                dev,
            })
        }
    }

    /// Читает строковый параметр девайса (`clGetDeviceInfo`).
    pub fn device_info(&self, param: u32) -> String {
        // CL_DEVICE_NAME = 0x102B, CL_DEVICE_VERSION = 0x102F,
        // CL_DEVICE_EXTENSIONS = 0x1030 (длинный список — спрашиваем размер)
        type GetInfo = unsafe extern "C" fn(ClDeviceId, u32, usize, *mut c_void, *mut usize) -> i32;
        let p = unsafe {
            let c = CString::new("clGetDeviceInfo").unwrap();
            dlsym(self.lib, c.as_ptr())
        };
        if p.is_null() {
            return String::new();
        }
        let f: GetInfo = unsafe { std::mem::transmute_copy(&p) };
        let mut need = 0usize;
        let rc = unsafe { f(self.dev, param, 0, ptr::null_mut(), &mut need) };
        if rc != CL_SUCCESS || need == 0 {
            return String::new();
        }
        let mut buf = vec![0u8; need.max(1)];
        let mut n = 0usize;
        let rc = unsafe {
            f(
                self.dev,
                param,
                buf.len(),
                buf.as_mut_ptr() as *mut c_void,
                &mut n,
            )
        };
        if rc != CL_SUCCESS || n == 0 {
            return String::new();
        }
        let s = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) };
        s.to_string_lossy().into_owned()
    }

    /// Числовой параметр девайса (`cl_uint`/`cl_ulong` — по размеру).
    pub fn device_u64(&self, param: u32) -> Option<u64> {
        type GetInfo = unsafe extern "C" fn(ClDeviceId, u32, usize, *mut c_void, *mut usize) -> i32;
        let p = unsafe {
            let c = CString::new("clGetDeviceInfo").unwrap();
            dlsym(self.lib, c.as_ptr())
        };
        if p.is_null() {
            return None;
        }
        let f: GetInfo = unsafe { std::mem::transmute_copy(&p) };
        let mut v = 0u64;
        let mut n = 0usize;
        let rc = unsafe {
            f(
                self.dev,
                param,
                std::mem::size_of::<u64>(),
                &mut v as *mut u64 as *mut c_void,
                &mut n,
            )
        };
        (rc == CL_SUCCESS && n > 0).then_some(v)
    }

    pub fn buffer<T: Copy>(&self, data: &[T], write_only: bool) -> Result<ClMem, String> {
        let mut e = 0i32;
        let flags = if write_only {
            CL_MEM_WRITE_ONLY
        } else {
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR
        };
        let b = unsafe {
            (self.f.clCreateBuffer)(
                self.ctx,
                flags,
                std::mem::size_of_val(data),
                data.as_ptr() as *mut c_void,
                &mut e,
            )
        };
        ck(e, "clCreateBuffer")?;
        Ok(b)
    }

    /// Буфер только на запись (без копирования с хоста).
    pub fn buffer_out<T: Copy>(&self, len: usize) -> Result<ClMem, String> {
        let mut e = 0i32;
        let b = unsafe {
            (self.f.clCreateBuffer)(
                self.ctx,
                CL_MEM_WRITE_ONLY,
                len * std::mem::size_of::<T>(),
                ptr::null_mut(),
                &mut e,
            )
        };
        ck(e, "clCreateBuffer(out)")?;
        Ok(b)
    }

    /// Собирает программу; при ошибке возвращает лог сборки.
    pub fn program(&self, src: &str) -> Result<ClProgram, String> {
        self.program_opts(src, "")
    }

    /// Собирает программу с опциями компилятора (`-DROWS=8 -DNT=64 …`).
    /// Нужно для замеров вариантов одного ядра без правки исходника.
    pub fn program_opts(&self, src: &str, opts: &str) -> Result<ClProgram, String> {
        let cs = CString::new(src).map_err(|e| e.to_string())?;
        let copts = CString::new(opts).map_err(|e| e.to_string())?;
        let ptrs = [cs.as_ptr()];
        let mut e = 0i32;
        let prog = unsafe {
            (self.f.clCreateProgramWithSource)(self.ctx, 1, ptrs.as_ptr(), ptr::null(), &mut e)
        };
        ck(e, "clCreateProgramWithSource")?;
        let rc = unsafe {
            (self.f.clBuildProgram)(
                prog,
                1,
                &self.dev,
                copts.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
            )
        };
        if rc != CL_SUCCESS {
            const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;
            let mut log = vec![0u8; 8192];
            let mut n = 0usize;
            unsafe {
                (self.f.clGetProgramBuildInfo)(
                    prog,
                    self.dev,
                    CL_PROGRAM_BUILD_LOG,
                    log.len(),
                    log.as_mut_ptr() as *mut c_void,
                    &mut n,
                );
            }
            let msg = String::from_utf8_lossy(&log[..n.min(log.len())]).into_owned();
            return Err(format!("clBuildProgram rc={rc}\n{msg}"));
        }
        Ok(prog)
    }

    pub fn kernel(&self, prog: ClProgram, name: &str) -> Result<ClKernel, String> {
        let c = CString::new(name).unwrap();
        let mut e = 0i32;
        let k = unsafe { (self.f.clCreateKernel)(prog, c.as_ptr(), &mut e) };
        ck(e, "clCreateKernel")?;
        Ok(k)
    }

    /// `args`: (размер, указатель на значение) в порядке объявления ядра.
    pub fn set_args(&self, k: ClKernel, args: &[(usize, *const c_void)]) -> Result<(), String> {
        for (i, (sz, p)) in args.iter().enumerate() {
            ck(
                unsafe { (self.f.clSetKernelArg)(k, i as u32, *sz, *p) },
                "clSetKernelArg",
            )?;
        }
        Ok(())
    }

    pub fn run(&self, k: ClKernel, global: usize, local: usize) -> Result<(), String> {
        let g = [global];
        let l = [local];
        ck(
            unsafe {
                (self.f.clEnqueueNDRangeKernel)(
                    self.queue,
                    k,
                    1,
                    ptr::null(),
                    g.as_ptr(),
                    l.as_ptr(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                )
            },
            "clEnqueueNDRangeKernel",
        )
    }

    /// Двумерная сетка (например «строка × группа экспертов») с одинаковым
    /// локальным размером по обоим измерениям.
    pub fn run2d(&self, k: ClKernel, g0: usize, g1: usize, local: &[usize]) -> Result<(), String> {
        let g = [g0, g1];
        ck(
            unsafe {
                (self.f.clEnqueueNDRangeKernel)(
                    self.queue,
                    k,
                    2,
                    ptr::null(),
                    g.as_ptr(),
                    local.as_ptr(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                )
            },
            "clEnqueueNDRangeKernel(2d)",
        )
    }

    /// Аргумент-скаляр `float` по индексу.
    pub fn set_arg_f32(&self, k: ClKernel, idx: u32, v: f32) -> Result<(), String> {
        ck(
            unsafe {
                (self.f.clSetKernelArg)(
                    k,
                    idx,
                    std::mem::size_of::<f32>(),
                    &v as *const f32 as *const c_void,
                )
            },
            "clSetKernelArg(f32)",
        )
    }

    /// Аргумент-скаляр `long` (64-битный) по индексу.
    pub fn set_arg_i64(&self, k: ClKernel, idx: u32, v: i64) -> Result<(), String> {
        ck(
            unsafe {
                (self.f.clSetKernelArg)(
                    k,
                    idx,
                    std::mem::size_of::<i64>(),
                    &v as *const i64 as *const c_void,
                )
            },
            "clSetKernelArg(i64)",
        )
    }

    pub fn read<T: Copy>(&self, buf: ClMem, out: &mut [T]) -> Result<(), String> {
        ck(
            unsafe {
                (self.f.clEnqueueReadBuffer)(
                    self.queue,
                    buf,
                    CL_TRUE,
                    0,
                    std::mem::size_of_val(out),
                    out.as_mut_ptr() as *mut c_void,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                )
            },
            "clEnqueueReadBuffer",
        )
    }

    pub fn finish(&self) -> Result<(), String> {
        ck(unsafe { (self.f.clFinish)(self.queue) }, "clFinish")
    }

    /// Функции освобождения ядра/программы/буфера (для владеющих ими структур).
    pub fn release_fns(&self) -> (ReleaseKernelFn, ReleaseProgramFn, ReleaseMemFn) {
        (
            self.f.clReleaseKernel,
            self.f.clReleaseProgram,
            self.f.clReleaseMemObject,
        )
    }

    // ── device-хранилище (см. `tensor.rs`) ──────────────────────────────

    /// Буфер в VRAM под `len` элементов по `elem_bytes` байт.
    pub fn alloc(&self, len: usize, elem_bytes: usize) -> Result<tensor::OclTensor, String> {
        let mut e = 0i32;
        let buf = unsafe {
            (self.f.clCreateBuffer)(
                self.ctx,
                CL_MEM_READ_ONLY,
                len * elem_bytes,
                ptr::null_mut(),
                &mut e,
            )
        };
        ck(e, "clCreateBuffer(alloc)")?;
        Ok(tensor::OclTensor {
            buf,
            len,
            elem_bytes,
            rel: self.f.clReleaseMemObject,
        })
    }

    /// Записать данные хоста в буфер устройства.
    pub fn write_buf<T: Copy>(&self, t: &tensor::OclTensor, data: &[T]) -> Result<(), String> {
        let want = t.len * t.elem_bytes;
        let got = std::mem::size_of_val(data);
        if want != got {
            return Err(format!("write_buf: буфер {want} Б, данные {got} Б"));
        }
        ck(
            unsafe {
                (self.f.clEnqueueWriteBuffer)(
                    self.queue,
                    t.buf,
                    CL_TRUE,
                    0,
                    got,
                    data.as_ptr() as *const c_void,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                )
            },
            "clEnqueueWriteBuffer",
        )
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<tensor::OclTensor, String> {
        let t = self.alloc(data.len(), 4)?;
        self.write_buf(&t, data)?;
        Ok(t)
    }

    /// Сырые байты (квантованные веса).
    pub fn upload_bytes(&self, data: &[u8]) -> Result<tensor::OclTensor, String> {
        let t = self.alloc(data.len(), 1)?;
        self.write_buf(&t, data)?;
        Ok(t)
    }

    pub fn download_f32(&self, t: &tensor::OclTensor) -> Result<Vec<f32>, String> {
        if t.elem_bytes != 4 {
            return Err(format!(
                "download_f32: буфер по {} Б на элемент",
                t.elem_bytes
            ));
        }
        let mut v = vec![0f32; t.len];
        self.read(t.buf, &mut v)?;
        self.finish()?;
        Ok(v)
    }
}

impl Drop for Ocl {
    fn drop(&mut self) {
        unsafe {
            (self.f.clReleaseCommandQueue)(self.queue);
            (self.f.clReleaseContext)(self.ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opencl_lib_loads_and_gpu_present() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let name = o.device_info(0x102B); // CL_DEVICE_NAME
        let ver = o.device_info(0x102F); // CL_DEVICE_VERSION
        eprintln!("OpenCL GPU: {name} | {ver}");
        // Что важно для ядер IQ3_S: int8-dot (ARM-расширение), fp16, subgroup.
        let ext = o.device_info(0x1030); // CL_DEVICE_EXTENSIONS
        let has = |pat: &str| ext.split_whitespace().any(|e| e.contains(pat));
        for pat in [
            "cl_arm_integer_dot_product_int8",
            "cl_khr_integer_dot_product",
            "cl_khr_fp16",
            "cl_khr_subgroups",
            "cl_arm_printf",
        ] {
            eprintln!("  {pat:36} {}", if has(pat) { "да" } else { "нет" });
        }
        // CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES (OpenCL 2.0+ ядро), 0x1083
        if let Some(caps) = o.device_u64(0x1083) {
            eprintln!("  int-dot capabilities: 0x{caps:x}");
        }
        eprintln!("  расширения целиком: {ext}");
        assert!(!name.is_empty(), "имя девайса пустое");
    }
}
