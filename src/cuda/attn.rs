//! внимание (AR/decode, prefill, mhsa), KV-кэш и его сдвиги, codebook — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

macro_rules! cuda_backend_attn {
    () => {

    fn attn_ar(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        y: &Tensor,
        n_heads: usize,
        kv_heads: usize,
        hd: usize,
    ) -> Result<(), BackendError> {
        let (b, tq, _) = (q.shape()[0], q.shape()[1], q.shape()[2]);
        let tkv = k.shape()[1];
        let n_rep = n_heads / kv_heads;
        // D8 (mirror of the CPU oracle): the mask is indexed as [tq, tkv] —
        // a too-small mask would read OOB device memory (garbage bias, no
        // panic to catch it on the GPU).
        if let Some(m) = mask
            && m.numel() < tq * tkv
        {
            return Err(BackendError::Shape(format!(
                "attn_ar: mask numel {} < tq·tkv {tq}·{tkv}",
                m.numel()
            )));
        }
        // Q20: the v4 kernel stages one warp per 32 columns in an 8-warp
        // block — hd > 256 would overflow sh_p[8][64] (and nwarps > 8).
        if hd > 256 {
            return Err(BackendError::UnsupportedFormat(format!(
                "attn_ar: head_dim {hd} > 256 not supported by attn_ar_v4"
            )));
        }
        if tkv == 0 {
            // Q24: zero the output — a stale pool buffer must not come back
            // as "attention result" for an empty cache.
            self.stream.memset_zeros(y.as_cuda_mut()).map_err(map_err)?;
            return Ok(());
        }
        // Two-kernel warp-chunked attention (attn_ar_v4): each (chunk, warp)
        // writes a 34-f32 partial (max, sum-exp, weighted-V[32]) with ZERO
        // block-level syncs in the hot loop; attn_ar_v4_combine merges them.
        let nwarps = hd.div_ceil(32);
        let nchunks = tkv.div_ceil(64).max(1);
        // CUDA grid.z is limited to 65535 — a huge batch × chunk product
        // would fail the launch with CUDA_ERROR_INVALID_VALUE (or be
        // silently truncated by a wrap in the cast) instead of Err.
        let grid_z = b * nchunks;
        if grid_z > 65535 {
            return Err(BackendError::Shape(format!(
                "attn_ar: grid.z {grid_z} (b={b} · nchunks={nchunks}) exceeds the CUDA limit 65535"
            )));
        }

        // K/V storage dtype: 0=f32, 1=f16/bf16, 2=q8_0 — the v4 kernels
        // dequantize inline on read (f16 → float, q8_0 block-scale).
        let kfmt = match &k.inner {
            crate::backend::TensorInner::Cuda(_) => 0,
            crate::backend::TensorInner::CudaF16(_) | crate::backend::TensorInner::CudaBF16(_) => 1,
            crate::backend::TensorInner::CudaI8 { .. } => 2,
            _ => unreachable!(),
        };
        let vfmt = match &v.inner {
            crate::backend::TensorInner::Cuda(_) => 0,
            crate::backend::TensorInner::CudaF16(_) | crate::backend::TensorInner::CudaBF16(_) => 1,
            crate::backend::TensorInner::CudaI8 { .. } => 2,
            _ => unreachable!(),
        };
        // P18b: the v4 kernels have f32/f16/q8_0 KV variants ONLY (KV_READ
        // decodes __half2float for fmt=1). A CudaBF16 K/V buffer must never
        // be passed to the f16 kernel — bf16 and f16 are different exponent
        // layouts, so every value would decode as garbage. There is no
        // bf16→f16 conversion kernel (cast_f32_f16/cast_f32_bf16 both read
        // f32) and the cache-creation path is f32/f16/q8_0 only, so a bf16
        // KV cache cannot exist; refuse loudly if one ever appears (same
        // contract as kv_update's P18a guard).
        if matches!(k.inner, crate::backend::TensorInner::CudaBF16(_))
            || matches!(v.inner, crate::backend::TensorInner::CudaBF16(_))
        {
            return Err(BackendError::UnsupportedFormat(
                "attn_ar: bf16 KV storage is not supported on CUDA (no bf16 kernel — the f16 kernels would decode bf16 bits as f16)".into(),
            ));
        }
        // Префилл на f16-тензорных ядрах: score материализуется, но GEMM идёт
        // на tensor cores. Основной путь; отключается CUDA_NO_ATTN_BLAS.
        // Не взялись (бюджет/формат/нет cuBLAS) — падаем на тайловое ядро.
        if tq >= 32
            && !crate::flags::cuda_no_attn_blas()
            && hd <= 256
            && hd.is_multiple_of(8)
            && n_heads.is_multiple_of(kv_heads)
            && let (
                crate::backend::TensorInner::CudaF16(k16),
                crate::backend::TensorInner::CudaF16(v16),
            ) = (&k.inner, &v.inner)
            && self.attn_prefill_blas(q, k16, v16, mask, y, tq, tkv, n_heads, kv_heads, hd, None)?
        {
            return Ok(());
        }
        // Префилл: тайловое внимание (8 запросов одной головы, K/V в shared,
        // онлайн-softmax) — attn_ar_v4 перечитывает весь KV на каждую пару
        // (запрос, голова), на 4.8K это O(K²) глобального трафика.
        if tq >= 8
            && hd <= 256
            && hd.is_multiple_of(32)
            && n_heads.is_multiple_of(kv_heads)
            && !crate::flags::cuda_no_attn_tiled()
            && let (
                crate::backend::TensorInner::CudaF16(k16),
                crate::backend::TensorInner::CudaF16(v16),
            ) = (&k.inner, &v.inner)
        {
            let f = self.function("attn_prefill_tiled_f16")?;
            // Kt (hd·66 f16) + Vt (64·hd f16) — dynamic shared.
            let smem = (hd * (64 + 2) + 64 * hd) * 2;
            let _ = f.set_attribute(
                cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem as i32,
            );
            let cfg = LaunchConfig {
                grid_dim: (tq.div_ceil(16) as u32, n_heads as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: smem as u32,
            };
            let (mslice, has_mask) = match mask {
                Some(m) => (m.as_cuda(), 1i32),
                None => (q.as_cuda(), 0i32),
            };
            let q_stride = q.shape()[2] as i32;
            let kv_stride = (kv_heads * hd) as i32;
            let (tq32, tkv32) = (tq as i32, tkv as i32);
            let (nh32, nkv32, hd32) = (n_heads as i32, kv_heads as i32, hd as i32);
            let mut la = self.launcher(&f);
            la.arg(q.as_cuda());
            la.arg(k16);
            la.arg(v16);
            la.arg(mslice);
            la.arg(y.as_cuda_mut());
            la.arg(&tq32);
            la.arg(&tkv32);
            la.arg(&nh32);
            la.arg(&nkv32);
            la.arg(&hd32);
            la.arg(&q_stride);
            la.arg(&kv_stride);
            la.arg(&has_mask);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            return Ok(());
        }
        let fname: &'static str = match (kfmt, vfmt) {
            (0, 0) => "attn_ar_v4_f32f32",
            (0, 1) => "attn_ar_v4_f32f16",
            (0, 2) => "attn_ar_v4_f32q8",
            (1, 0) => "attn_ar_v4_f16f32",
            (1, 1) => "attn_ar_v4_f16f16",
            (1, 2) => "attn_ar_v4_f16q8",
            (2, 0) => "attn_ar_v4_q8f32",
            (2, 1) => "attn_ar_v4_q8f16",
            (2, 2) => "attn_ar_v4_q8q8",
            _ => unreachable!(),
        };
        let f = self.function(fname)?;
        // v4 partial buffer нужен ТОЛЬКО этому фолбэку: прежний безусловный
        // take_pooled сверху аллоцировал b·tq·nh·nchunks·nwarps·34 f32
        // (сотни МБ на 2К-префилле) даже когда сработал prefill_blas/tiled.
        let scratch = self.take_pooled(b * tq * n_heads * nchunks * nwarps * 34)?;
        // N (iter-10): size the block to the ACTIVE warps (nwarps = hd/32) —
        // the old fixed 256-thread block left 4 of 8 warps idle at hd=128
        // (the real qwen3/DFlash dim) — half the issue slots wasted on a
        // latency-bound kernel.
        let block_w = (nwarps * 32).max(32) as u32;
        let cfg = LaunchConfig {
            grid_dim: (tq as u32, n_heads as u32, (b * nchunks) as u32),
            block_dim: (block_w, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        match &k.inner {
            crate::backend::TensorInner::Cuda(_) => {
                la.arg(k.as_cuda());
            }
            crate::backend::TensorInner::CudaF16(b) => {
                la.arg(b);
            }
            crate::backend::TensorInner::CudaBF16(b) => {
                la.arg(b);
            }
            crate::backend::TensorInner::CudaI8 { data, .. } => {
                la.arg(data);
            }
            _ => unreachable!(),
        }
        match &v.inner {
            crate::backend::TensorInner::Cuda(_) => {
                la.arg(v.as_cuda());
            }
            crate::backend::TensorInner::CudaF16(b) => {
                la.arg(b);
            }
            crate::backend::TensorInner::CudaBF16(b) => {
                la.arg(b);
            }
            crate::backend::TensorInner::CudaI8 { data, .. } => {
                la.arg(data);
            }
            _ => unreachable!(),
        }
        if let Some(m) = mask {
            la.arg(m.as_cuda());
        } else {
            la.arg(q.as_cuda()); // dummy — kernel guards via has_mask
        }
        la.arg(&scratch);
        let __a84 = b as i32;
        la.arg(&__a84);
        let __a85 = tq as i32;
        la.arg(&__a85);
        let __a86 = tkv as i32;
        la.arg(&__a86);
        let __a87 = n_heads as i32;
        la.arg(&__a87);
        let __a88 = kv_heads as i32;
        la.arg(&__a88);
        let __a89 = hd as i32;
        la.arg(&__a89);
        let __a90 = n_rep as i32;
        la.arg(&__a90);
        let has_mask = if mask.is_some() { 1i32 } else { 0i32 };
        la.arg(&has_mask);
        let nw32 = nwarps as i32;
        la.arg(&nw32);
        let nc32 = nchunks as i32;
        la.arg(&nc32);
        // Block scales for q8_0 K/V (dummy f32 slice for non-q8 — unused;
        // a per-call alloc of 4 bytes is cheaper than a borrow juggle).
        let dummy = self.take_pooled(1)?;
        let dummy2 = dummy.clone();
        match &k.inner {
            crate::backend::TensorInner::CudaI8 { scale, .. } => {
                la.arg(scale);
            }
            _ => {
                la.arg(&dummy);
            }
        }
        match &v.inner {
            crate::backend::TensorInner::CudaI8 { scale, .. } => {
                la.arg(scale);
            }
            _ => {
                la.arg(&dummy2);
            }
        }
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        // C6: return the dummy scales to the pool — they leaked per call.
        lock_poison_resilient(&self.pool)
            .entry(1)
            .or_default()
            .push(dummy);
        // Merge the partials into the output.
        let f = self.function("attn_ar_v4_combine")?;
        let cfg = LaunchConfig {
            grid_dim: (tq as u32, n_heads as u32, b as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(&scratch);
        la.arg(y.as_cuda_mut());
        la.arg(&__a84);
        la.arg(&__a85);
        let nh32 = n_heads as i32;
        la.arg(&nh32);
        let hd32 = hd as i32;
        la.arg(&hd32);
        la.arg(&nw32);
        la.arg(&nc32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        // Q19: return the scratch to the pool WITH the byte/per-bucket caps
        // (the old code pushed unconditionally via `.unwrap()` — a poisoned
        // lock aborted the process, and unbounded buckets grew VRAM on long
        // generations: every new tkv created a new bucket entry forever).
        push_capped(&self.pool, scratch, 4);
        Ok(())
    }

    fn attn_ar_prefill_causal(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        y: &Tensor,
        n_heads: usize,
        kv_heads: usize,
        hd: usize,
        q_pos0: usize,
    ) -> Result<(), BackendError> {
        let tq = q.shape()[1];
        let tkv = k.shape()[1];
        if tq >= 32
            && !crate::flags::cuda_no_attn_blas()
            && hd <= 256
            && hd.is_multiple_of(8)
            && n_heads.is_multiple_of(kv_heads)
            && let (
                crate::backend::TensorInner::CudaF16(k16),
                crate::backend::TensorInner::CudaF16(v16),
            ) = (&k.inner, &v.inner)
            && self.attn_prefill_blas(
                q,
                k16,
                v16,
                mask,
                y,
                tq,
                tkv,
                n_heads,
                kv_heads,
                hd,
                Some(q_pos0),
            )?
        {
            return Ok(());
        }
        self.attn_ar(q, k, v, mask, y, n_heads, kv_heads, hd)
    }

    fn attn_prefill_flash_bits_supported(&self, hd: usize, n_heads: usize, kv_heads: usize) -> bool {
        if std::env::var("QWEN4_ATTN_FLASH").is_ok_and(|v| v == "0" || v == "off") {
            return false;
        }
        hd == 256
            && kv_heads > 0
            && n_heads % kv_heads == 0
            && self
                .dev
                .compute_capability()
                .map(|(maj, _)| maj >= 12)
                .unwrap_or(false)
    }

    fn attn_ar_prefill_flash_bits(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        bits: &Tensor,
        gate: &Tensor,
        y: &Tensor,
        n_heads: usize,
        kv_heads: usize,
        hd: usize,
        q_pos0: usize,
    ) -> Result<bool, BackendError> {
        let gs = n_heads * hd;
        self.attn_ar_prefill_flash_bits_strided(
            q, k, v, bits, gate, y, n_heads, kv_heads, hd, q_pos0, 0, gs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_ar_prefill_flash_bits_strided(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        bits: &Tensor,
        gate: &Tensor,
        y: &Tensor,
        n_heads: usize,
        kv_heads: usize,
        hd: usize,
        q_pos0: usize,
        gate_off: usize,
        gate_stride: usize,
    ) -> Result<bool, BackendError> {
        if !self.attn_prefill_flash_bits_supported(hd, n_heads, kv_heads) {
            return Ok(false);
        }
        if q.shape().len() != 3 || q.shape()[0] != 1 || k.shape().len() != 3 {
            return Ok(false);
        }
        if !is_cuda_f32(q) || !is_cuda_f32(bits) || !is_cuda_f32(gate) {
            return Ok(false);
        }
        let Some(yb) = y.as_cuda_bf16_rows_opt() else {
            return Ok(false);
        };
        let (tq, q_stride) = (q.shape()[1], q.shape()[2]);
        let tkv = k.shape()[1];
        let words = tkv.div_ceil(32);
        if q_stride != n_heads * hd
            || k.shape()[2] != kv_heads * hd
            || gate_stride < q_stride
            || gate.numel() < gate_off + (tq.saturating_sub(1)) * gate_stride + q_stride
            || yb.len() < tq * q_stride
            || bits.numel() < tq * words
        {
            return Ok(false);
        }
        let k16 = match &k.inner {
            crate::backend::TensorInner::CudaF16(b) => b,
            _ => return Ok(false),
        };
        let v16 = match &v.inner {
            crate::backend::TensorInner::CudaF16(b) => b,
            _ => return Ok(false),
        };
        let f = self.function("attn_prefill_flash_bits_f16")?;
        let f_attr = f.set_attribute(
            cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            100864,
        );
        let _ = f_attr;
        let cfg = LaunchConfig {
            grid_dim: (tq.div_ceil(128) as u32, n_heads as u32, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 100864,
        };
        let (tq32, tkv32, nh32, nkv32) = (
            tq as i32,
            tkv as i32,
            n_heads as i32,
            kv_heads as i32,
        );
        let (qs32, kvs32, bs32, p032) = (
            q_stride as i32,
            (kv_heads * hd) as i32,
            words as i32,
            q_pos0 as i32,
        );
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        la.arg(k16);
        la.arg(v16);
        la.arg(bits.as_cuda());
        la.arg(gate.as_cuda());
        la.arg(yb);
        la.arg(&tq32);
        la.arg(&tkv32);
        la.arg(&nh32);
        la.arg(&nkv32);
        la.arg(&qs32);
        la.arg(&kvs32);
        la.arg(&bs32);
        la.arg(&p032);
        let go32 = gate_off as i32;
        let gs32 = gate_stride as i32;
        la.arg(&go32);
        la.arg(&gs32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(true)
    }

    fn mhsa(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        sc: &Tensor,
        mask: Option<&Tensor>,
        mode: u32,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        // mode 0 = leader (scores → SC + mask), 1 = non-leader (reuse SC),
        // 2 = uniform (mean V) — matches the Metal kernel.
        let (b, t, d) = (q.shape()[0], q.shape()[1], q.shape()[2]);
        let h = sc.shape()[1];
        let hd = d / h;
        // D8 (mirror of the CPU oracle): the mask is indexed as [t, t] — a
        // too-small mask would read OOB device memory.
        if let Some(m) = mask
            && m.numel() < t * t
        {
            return Err(BackendError::Shape(format!(
                "mhsa: mask numel {} < t·t {t}·{t}",
                m.numel()
            )));
        }
        let f = self.function("mhsa_f32")?;
        // 3D grid: (b, h, t) — one block per (batch, head, query).
        let cfg = LaunchConfig {
            grid_dim: (b as u32, h as u32, t as u32),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        la.arg(k.as_cuda());
        la.arg(v.as_cuda());
        la.arg(sc.as_cuda());
        if let Some(m) = mask {
            la.arg(m.as_cuda());
        } else {
            la.arg(q.as_cuda()); // dummy — kernel guards via has_mask
        }
        la.arg(y.as_cuda());
        let __a91 = b as i32;
        la.arg(&__a91);
        let __a92 = t as i32;
        la.arg(&__a92);
        let __a93 = h as i32;
        la.arg(&__a93);
        let __a94 = hd as i32;
        la.arg(&__a94);
        let __a95 = mode as i32;
        la.arg(&__a95);
        let has_mask = if mask.is_some() { 1i32 } else { 0i32 };
        la.arg(&has_mask);
        // Block scales for q8_0 K/V (dummy f32 slice for non-q8 — unused;
        // a per-call alloc of 4 bytes is cheaper than a borrow juggle).
        let dummy = self.take_pooled(1)?;
        let dummy2 = dummy.clone();
        match &k.inner {
            crate::backend::TensorInner::CudaI8 { scale, .. } => {
                la.arg(scale);
            }
            _ => {
                la.arg(&dummy);
            }
        }
        match &v.inner {
            crate::backend::TensorInner::CudaI8 { scale, .. } => {
                la.arg(scale);
            }
            _ => {
                la.arg(&dummy2);
            }
        }
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
        // C6: return the dummy scales to the pool (they leaked per call).
        lock_poison_resilient(&self.pool)
            .entry(1)
            .or_default()
            .push(dummy);
        Ok(())
    }

    fn mhsa_rel_pos(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        qp: &Tensor,
        p: &Tensor,
        u: &Tensor,
        vb: &Tensor,
        y: &Tensor,
        wfull: Option<&Tensor>,
        dk: usize,
        dp: usize,
        mode: u32,
        scale: f32,
    ) -> Result<(), BackendError> {
        let (t, d) = (q.shape()[0], q.shape()[1]);
        let h = d / dk;
        // The kernel stages per-chunk score rows in
        // `__shared__ float scs[Q][2048]` — T > 2048 would index past the
        // shared array (OOB). Guard before launch (the CPU reference errors
        // on the same contract).
        if t > 2048 {
            return Err(BackendError::Shape(format!(
                "mhsa_rel_pos: T {t} exceeds the kernel's 2048-element shared-memory score limit"
            )));
        }
        // The kernel's weighted-V stage is one thread per column in a
        // 256-thread block (`if (tid < dk)`) — dk > 256 would SILENTLY DROP
        // the columns past 256 instead of failing. Real callers use
        // dk ≤ 128 (NeMo/zipformer); refuse anything larger loudly.
        if dk > 256 {
            return Err(BackendError::Shape(format!(
                "mhsa_rel_pos: dk {dk} exceeds the kernel's 256-thread weighted-V limit"
            )));
        }
        let f = self.function("mhsa_rel_pos_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (t.div_ceil(4) as u32, h as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        la.arg(k.as_cuda());
        la.arg(v.as_cuda());
        la.arg(qp.as_cuda());
        la.arg(p.as_cuda());
        la.arg(u.as_cuda());
        la.arg(vb.as_cuda());
        la.arg(y.as_cuda_mut());
        if let Some(w) = wfull {
            la.arg(w.as_cuda_mut());
        } else {
            la.arg(y.as_cuda()); // dummy pointer — never NULL, see has_wfull below (O4)
        }
        let t32 = t as i32;
        la.arg(&t32);
        let dk32 = dk as i32;
        la.arg(&dk32);
        let dp32 = dp as i32;
        la.arg(&dp32);
        let h32 = h as i32;
        la.arg(&h32);
        let m32 = mode as i32;
        la.arg(&m32);
        la.arg(&scale);
        // O4: the kernel must know whether the wfull pointer is REAL — the
        // dummy above is never NULL, and the old `wfull != NULL` guard made
        // wfull=None (NeMo mode 0) write post-softmax weights into the
        // output buffer y (concurrent blocks raced it; OOB past y when T > d).
        let has_wfull = i32::from(wfull.is_some());
        la.arg(&has_wfull);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn mhsa_apply_weights(
        &self,
        w: &Tensor,
        x: &Tensor,
        y: &Tensor,
        vh: usize,
    ) -> Result<(), BackendError> {
        let (t, d) = (x.shape()[0], x.shape()[1]);
        let h = d / vh;
        let f = self.function("mhsa_apply_weights_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (1, h as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(w.as_cuda());
        la.arg(x.as_cuda());
        la.arg(y.as_cuda_mut());
        let t32 = t as i32;
        la.arg(&t32);
        let vh32 = vh as i32;
        la.arg(&vh32);
        let h32 = h as i32;
        la.arg(&h32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn uniform_attn(&self, v: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let (b, t, c) = (v.shape()[0], v.shape()[1], v.shape()[2]);
        let n = b * c;
        let f = self.function("uniform_attn_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(v.as_cuda());
        la.arg(y.as_cuda());
        let __a96 = b as i32;
        la.arg(&__a96);
        let __a97 = t as i32;
        la.arg(&__a97);
        let __a98 = c as i32;
        la.arg(&__a98);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn kv_shifted(&self, buf: &Tensor, shift: usize, pos: usize) -> Result<Tensor, BackendError> {
        let (b, cap, d) = (buf.shape()[0], buf.shape()[1], buf.shape()[2]);
        let _shape = buf.shape().to_vec();
        let (bi, si, pi, di, ci) = (b as i32, shift as i32, pos as i32, d as i32, cap as i32);
        // In-place shift on the same buffer (the regions are disjoint;
        // the kernels write through the handle — the returned tensor is a
        // shallow clone of the mutated buffer).
        match &buf.inner {
            crate::backend::TensorInner::Cuda(_) => {
                let f = self.function("kv_shift_f32")?;
                let cfg = LaunchConfig::for_num_elems((b * (pos - shift) * d) as u32);
                let mut la = self.launcher(&f);
                la.arg(buf.as_cuda());
                la.arg(&bi);
                la.arg(&si);
                la.arg(&pi);
                la.arg(&di);
                la.arg(&ci);
                unsafe { la.launch(cfg).map_err(map_err)? };
                Ok(buf.clone())
            }
            crate::backend::TensorInner::CudaF16(s) => {
                let f = self.function("kv_shift_f16")?;
                let cfg = LaunchConfig::for_num_elems((b * (pos - shift) * d) as u32);
                let mut la = self.launcher(&f);
                la.arg(s);
                la.arg(&bi);
                la.arg(&si);
                la.arg(&pi);
                la.arg(&di);
                la.arg(&ci);
                unsafe { la.launch(cfg).map_err(map_err)? };
                Ok(buf.clone())
            }
            crate::backend::TensorInner::CudaI8 { data, scale } => {
                let f = self.function("kv_shift_q8")?;
                let cfg = LaunchConfig::for_num_elems((b * (pos - shift) * d) as u32);
                let mut la = self.launcher(&f);
                la.arg(data);
                la.arg(scale);
                la.arg(&bi);
                la.arg(&si);
                la.arg(&pi);
                la.arg(&di);
                la.arg(&ci);
                unsafe { la.launch(cfg).map_err(map_err)? };
                Ok(buf.clone())
            }
            _ => Err(BackendError::Shape(format!(
                "kv_shifted: unsupported storage {:?}",
                buf.dtype
            ))),
        }
    }

    fn kv_rerotated(
        &self,
        k: &Tensor,
        shift: usize,
        head_dim: usize,
        theta: f32,
        mrope_sections: Option<[usize; 4]>,
    ) -> Result<Tensor, BackendError> {
        let (b, cap, d) = (k.shape()[0], k.shape()[1], k.shape()[2]);
        let nheads = d / head_dim;
        let pairs = head_dim / 2;
        let _shape = k.shape().to_vec();
        // The rotation table (hd/2 entries): angle_i = −shift·theta^(−2i/hd).
        let mut cos_tab = vec![0.0f32; pairs];
        let mut sin_tab = vec![0.0f32; pairs];
        for pi in 0..pairs {
            let ang = -(shift as f32) * theta.powf(-2.0 * pi as f32 / head_dim as f32);
            cos_tab[pi] = ang.cos();
            sin_tab[pi] = ang.sin();
        }
        let cos_g = self.from_cpu_f32(&cos_tab, vec![pairs])?;
        let sin_g = self.from_cpu_f32(&sin_tab, vec![pairs])?;
        let total = b * cap * nheads * pairs;
        let (bi, ci, hdi, nhi, si, pai) = (
            b as i32,
            cap as i32,
            head_dim as i32,
            nheads as i32,
            shift as i32,
            pairs as i32,
        );
        let (s0, s1, s2, sect_dims) = mrope_sections
            .map(|s| {
                (
                    s[0] as i32,
                    s[1] as i32,
                    s[2] as i32,
                    (s[0] + s[1] + s[2]) as i32,
                )
            })
            .unwrap_or((0, 0, 0, 0));
        match &k.inner {
            crate::backend::TensorInner::Cuda(_) => {
                let f = self.function("kv_rerotate_f32")?;
                let cfg = LaunchConfig::for_num_elems(total as u32);
                let mut la = self.launcher(&f);
                la.arg(k.as_cuda());
                la.arg(cos_g.as_cuda());
                la.arg(sin_g.as_cuda());
                la.arg(&bi);
                la.arg(&ci);
                la.arg(&hdi);
                la.arg(&nhi);
                la.arg(&si);
                la.arg(&pai);
                la.arg(&s0);
                la.arg(&s1);
                la.arg(&s2);
                la.arg(&sect_dims);
                unsafe { la.launch(cfg).map_err(map_err)? };
                Ok(k.clone())
            }
            crate::backend::TensorInner::CudaF16(s) => {
                let f = self.function("kv_rerotate_f16")?;
                let cfg = LaunchConfig::for_num_elems(total as u32);
                let mut la = self.launcher(&f);
                la.arg(s);
                la.arg(cos_g.as_cuda());
                la.arg(sin_g.as_cuda());
                la.arg(&bi);
                la.arg(&ci);
                la.arg(&hdi);
                la.arg(&nhi);
                la.arg(&si);
                la.arg(&pai);
                la.arg(&s0);
                la.arg(&s1);
                la.arg(&s2);
                la.arg(&sect_dims);
                unsafe { la.launch(cfg).map_err(map_err)? };
                Ok(k.clone())
            }
            crate::backend::TensorInner::CudaI8 { data, scale } => {
                let f = self.function("kv_rerotate_q8")?;
                let cfg = LaunchConfig::for_num_elems((b * cap * nheads) as u32);
                let mut la = self.launcher(&f);
                la.arg(data);
                la.arg(scale);
                la.arg(cos_g.as_cuda());
                la.arg(sin_g.as_cuda());
                la.arg(&bi);
                la.arg(&ci);
                la.arg(&hdi);
                la.arg(&nhi);
                la.arg(&si);
                la.arg(&s0);
                la.arg(&s1);
                la.arg(&s2);
                la.arg(&sect_dims);
                unsafe { la.launch(cfg).map_err(map_err)? };
                Ok(k.clone())
            }
            _ => Err(BackendError::Shape(format!(
                "kv_rerotated: unsupported storage {:?}",
                k.dtype
            ))),
        }
    }

    /// CUDA has no nonzero-offset views (`view_offset` panics by design), so
    /// the row read/write pair copies device-side instead. Both are tiny
    /// (one head row per call) and only the offset differs from Metal.
    fn row_view(
        &self,
        x: &Tensor,
        rows: usize,
        d: usize,
        row: usize,
    ) -> Result<Tensor, BackendError> {
        let n: usize = x.shape().iter().product();
        if n != rows * d || row >= rows {
            return Err(BackendError::Shape(format!(
                "row_view: {:?} is not ({rows}, {d}) or row {row} out of range",
                x.shape()
            )));
        }
        let crate::backend::TensorInner::Cuda(_) = &x.inner else {
            return Err(BackendError::UnsupportedFormat(
                "row_view: non-CUDA tensor on the CUDA backend".into(),
            ));
        };
        let dst = self.take_pooled(d)?;
        let f = self.function("copy_tail_f32")?;
        let cfg = LaunchConfig::for_num_elems(d as u32);
        let off = (row * d) as i32;
        let d32 = d as i32;
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(&dst);
        la.arg(&off);
        la.arg(&d32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(Tensor::from_cuda(self.wrap_pooled(dst), vec![1, 1, d]))
    }

    fn row_write(&self, dst: &Tensor, src: &Tensor, row: usize) -> Result<(), BackendError> {
        let d = dst.shape()[2];
        if src.shape() != [1, 1, d] {
            return Err(BackendError::Shape(format!(
                "row_write: src {:?} is not (1, 1, {d})",
                src.shape()
            )));
        }
        let cap = dst.shape()[1];
        if row >= cap {
            return Err(BackendError::Shape(format!(
                "row_write: row {row} outside (1, {cap}, {d})"
            )));
        }
        if let (crate::backend::TensorInner::Cuda(_), crate::backend::TensorInner::Cuda(_)) =
            (&dst.inner, &src.inner)
        {
            let f = self.function("copy_into_f32")?;
            let cfg = LaunchConfig::for_num_elems(d as u32);
            let off = (row * d) as i32;
            let d32 = d as i32;
            let mut la = self.launcher(&f);
            la.arg(src.as_cuda());
            la.arg(dst.as_cuda());
            la.arg(&off);
            la.arg(&d32);
            return unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err);
        }
        Err(BackendError::UnsupportedFormat(
            "row_write: non-CUDA tensor on the CUDA backend".into(),
        ))
    }

    /// Детерминированный top-k блоков QSA (radix-select порога).
    fn qsa_scores(
        &self,
        q: &Tensor,
        pooled: &Tensor,
        scores: &Tensor,
        nb: usize,
        heads: usize,
        idx_dim: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        let (rows, qw) = (q.shape()[0], q.shape()[1]);
        let (prows, pdim) = (pooled.shape()[0], pooled.shape()[1]);
        let (srows, sb) = (scores.shape()[0], scores.shape()[1]);
        if rows != srows || qw != heads * idx_dim || pdim != idx_dim {
            return Err(BackendError::Shape(format!(
                "qsa_scores: q {:?}, pooled {:?}, scores {:?}, heads={heads}, idx_dim={idx_dim}",
                q.shape(),
                pooled.shape(),
                scores.shape()
            )));
        }
        if nb > prows || nb > sb || heads == 0 || idx_dim == 0 {
            return Err(BackendError::Shape(format!(
                "qsa_scores: nb={nb} > pooled {prows}/stride {sb}, heads={heads}, idx_dim={idx_dim}"
            )));
        }
        if nb == 0 || rows == 0 {
            return Ok(());
        }
        if rows > 65535 {
            return Err(BackendError::Shape(format!(
                "qsa_scores: rows={rows} > 65535 (grid.y)"
            )));
        }
        let f = self.function("qsa_scores_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (nb.div_ceil(8) as u32, rows as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (nb32, sb32, h32, d32) = (nb as i32, sb as i32, heads as i32, idx_dim as i32);
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        la.arg(pooled.as_cuda());
        la.arg(scores.as_cuda());
        la.arg(&nb32);
        la.arg(&sb32);
        la.arg(&h32);
        la.arg(&d32);
        la.arg(&scale);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn qsa_select(
        &self,
        scores: &Tensor,
        nb: usize,
        sel: &Tensor,
        pos0_abs: usize,
        ratio: usize,
        topk: usize,
    ) -> Result<(), BackendError> {
        let (rows, sb) = (scores.shape()[0], scores.shape()[1]);
        if sel.shape() != [rows, topk] {
            return Err(BackendError::Shape(format!(
                "qsa_select: sel {:?} не ({rows}, {topk})",
                sel.shape()
            )));
        }
        if ratio == 0 || topk == 0 || nb == 0 || nb > sb {
            return Err(BackendError::Shape(format!(
                "qsa_select: ratio={ratio}, topk={topk}, nb={nb}, stride={sb}"
            )));
        }
        if rows > 65535 {
            return Err(BackendError::Shape(format!(
                "qsa_select: rows={rows} > 65535 (grid.x)"
            )));
        }
        let f = self.function("qsa_select_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (nb32, sb32, pos32, r32, k32) =
            (nb as i32, sb as i32, pos0_abs as i32, ratio as i32, topk as i32);
        let mut la = self.launcher(&f);
        la.arg(scores.as_cuda());
        la.arg(sel.as_cuda());
        la.arg(&nb32);
        la.arg(&sb32);
        la.arg(&pos32);
        la.arg(&r32);
        la.arg(&k32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    /// Разреженное внимание QSA по выбранным блокам KV-кэша (f32/f16).
    #[allow(clippy::too_many_arguments)]
    fn qsa_attn(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        sel: &Tensor,
        out: &Tensor,
        row0: usize,
        pos0_abs: usize,
        ratio: usize,
        topk: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
    ) -> Result<(), BackendError> {
        if nh == 0 || nkv == 0 || nh % nkv != 0 || hd == 0 || hd > 256 {
            return Err(BackendError::Shape(format!(
                "qsa_attn: геометрия nh={nh} nkv={nkv} hd={hd}"
            )));
        }
        let rows = sel.shape()[0];
        if sel.shape()[1] != topk {
            return Err(BackendError::Shape(format!(
                "qsa_attn: sel {:?} не (rows, {topk})",
                sel.shape()
            )));
        }
        let qdim = nh * hd;
        let kvdim = nkv * hd;
        if q.shape()[1] != qdim
            || out.shape()[0] < row0 + rows
            || out.shape()[1] != qdim
            || k.shape()[2] != kvdim
            || v.shape()[2] != kvdim
        {
            return Err(BackendError::Shape(format!(
                "qsa_attn: формы q {:?} out {:?} k {:?} v {:?} (nh·hd={qdim}, nkv·hd={kvdim}, row0={row0}, rows={rows})",
                q.shape(),
                out.shape(),
                k.shape(),
                v.shape()
            )));
        }
        // Блок на (строка, голова); внутри — wph варпов делят выбранные
        // блоки и сводят онлайн-softmax через shared. Для декода (rows=1)
        // wph=8: было 1 варп на блок — память/латентность не прятались
        // (3.9 мс/слой); префилл получает 2 варпа на голову.
        let wph = if rows <= 4 {
            8usize
        } else if rows * nh < 64 {
            4usize
        } else {
            2usize
        };
        if nh > 65535 {
            return Err(BackendError::Shape(format!(
                "qsa_attn: grid_y={nh} > 65535"
            )));
        }
        let sh_bytes = if wph > 1 {
            ((wph * hd + 2 * wph) * 4) as u32
        } else {
            0
        };
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, nh as u32, 1),
            block_dim: ((32 * wph) as u32, 1, 1),
            shared_mem_bytes: sh_bytes,
        };
        let (r0, p0, rat, tk, nh32, nkv32, hd32) = (
            row0 as i32,
            pos0_abs as i32,
            ratio as i32,
            topk as i32,
            nh as i32,
            nkv as i32,
            hd as i32,
        );
        macro_rules! launch_qsa {
            ($fname:literal, $k:expr, $v:expr) => {{
                let f = self.function($fname)?;
                let mut la = self.launcher(&f);
                la.arg(q.as_cuda());
                la.arg($k);
                la.arg($v);
                la.arg(sel.as_cuda());
                la.arg(out.as_cuda());
                la.arg(&r0);
                la.arg(&p0);
                la.arg(&rat);
                la.arg(&tk);
                la.arg(&nh32);
                la.arg(&nkv32);
                la.arg(&hd32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }};
        }
        match (&k.inner, &v.inner) {
            (crate::backend::TensorInner::Cuda(_), crate::backend::TensorInner::Cuda(_)) => {
                launch_qsa!("qsa_sparse_attn_f32", k.as_cuda(), v.as_cuda())
            }
            (
                crate::backend::TensorInner::CudaF16(_),
                crate::backend::TensorInner::CudaF16(_),
            ) => launch_qsa!("qsa_sparse_attn_f16", k.as_cuda_f16(), v.as_cuda_f16()),
            _ => Err(BackendError::UnsupportedFormat(
                "qsa_attn: KV должен быть f32 или f16 (одинаково у K и V)".into(),
            )),
        }
    }

    fn kv_update(&self, dst: &Tensor, src: &Tensor, pos: usize) -> Result<(), BackendError> {
        let (b, tq, d) = (src.shape()[0], src.shape()[1], src.shape()[2]);
        // K44: the q8_0 KV format stores one f32 scale per 32-element
        // block — a head_dim not divisible by 32 would silently drop the
        // tail elements in kv_update_q8 (the make_kv_tensor q8_0 branch
        // already rejects this; the update path must too).
        if matches!(dst.inner, crate::backend::TensorInner::CudaI8 { .. }) && d % 32 != 0 {
            return Err(BackendError::Shape(format!(
                "kv_update q8_0: head_dim {d} not a multiple of 32"
            )));
        }
        let cap = dst.shape()[1];
        // Mirror of the CPU reference guard: dst (B, cap, D), src (B, Tq, D)
        // — pos + tq must fit within the capacity (the kernel writes rows
        // [pos, pos+tq) of dst; past-cap rows would be OOB) and the batches
        // must match: a mismatched dst batch would let the kernel write past
        // the dst buffer (silent OOB on the GPU, where the CPU slice-copy
        // would panic).
        if dst.shape()[0] != b || dst.shape()[2] != d || pos + tq > cap {
            return Err(BackendError::Shape(format!(
                "kv_update: dst batch {} / dim {} != src batch {b} / dim {d}, or pos {pos} + tq {tq} > cap {cap}",
                dst.shape()[0],
                dst.shape()[2]
            )));
        }
        let n = b * tq * d;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let k32 = b as i32;
        let t32 = tq as i32;
        let p32 = pos as i32;
        let d32 = d as i32;
        let c32 = cap as i32;
        // P18a: bf16 KV storage has no real kernels — the old (f32→bf16)
        // arm ran the f16 kernel (f16 bits written into a bf16 buffer →
        // garbage on read), (bf16→f16) did a raw 16-bit copy (different
        // exponent layouts) and (bf16→bf16) fell into the generic Err.
        // Fail loudly until a proper __float2bfloat16 kernel exists.
        if matches!(src.inner, crate::backend::TensorInner::CudaBF16(_))
            || matches!(dst.inner, crate::backend::TensorInner::CudaBF16(_))
        {
            return Err(BackendError::UnsupportedFormat(
                "kv_update: bf16 KV storage is not supported on CUDA (no bf16 kernel — the f16 kernels corrupted cross-format data)".into(),
            ));
        }
        // Explicit per-pair branches: writes quantize (f32 → f16/q8_0),
        // grows copy in the same format (f16→f16, q8_0→q8_0).
        match (&src.inner, &dst.inner) {
            (crate::backend::TensorInner::Cuda(_), crate::backend::TensorInner::Cuda(_)) => {
                let f = self.function("kv_update_f32")?;
                let mut la = self.launcher(&f);
                la.arg(src.as_cuda());
                la.arg(dst.as_cuda());
                la.arg(&k32);
                la.arg(&t32);
                la.arg(&p32);
                la.arg(&d32);
                la.arg(&c32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }
            (crate::backend::TensorInner::Cuda(_), crate::backend::TensorInner::CudaF16(b)) => {
                let f = self.function("kv_update_f16")?;
                let mut la = self.launcher(&f);
                la.arg(src.as_cuda());
                la.arg(b);
                la.arg(&k32);
                la.arg(&t32);
                la.arg(&p32);
                la.arg(&d32);
                la.arg(&c32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }
            (
                crate::backend::TensorInner::Cuda(_),
                crate::backend::TensorInner::CudaI8 { data, scale },
            ) => {
                let f = self.function("kv_update_q8")?;
                let mut la = self.launcher(&f);
                la.arg(src.as_cuda());
                la.arg(data);
                la.arg(scale);
                la.arg(&k32);
                la.arg(&t32);
                la.arg(&p32);
                la.arg(&d32);
                la.arg(&c32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }
            (crate::backend::TensorInner::CudaF16(a), crate::backend::TensorInner::CudaF16(b)) => {
                let f = self.function("kv_update_f16_f16")?;
                let mut la = self.launcher(&f);
                la.arg(a);
                la.arg(b);
                la.arg(&k32);
                la.arg(&t32);
                la.arg(&p32);
                la.arg(&d32);
                la.arg(&c32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }
            (crate::backend::TensorInner::CudaF16(a), crate::backend::TensorInner::Cuda(_)) => {
                let f = self.function("kv_update_f16_f32")?;
                let mut la = self.launcher(&f);
                la.arg(a);
                la.arg(dst.as_cuda());
                la.arg(&k32);
                la.arg(&t32);
                la.arg(&p32);
                la.arg(&d32);
                la.arg(&c32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }
            (
                crate::backend::TensorInner::CudaI8 {
                    data: sa,
                    scale: ss,
                },
                crate::backend::TensorInner::CudaI8 {
                    data: da,
                    scale: ds,
                },
            ) => {
                let f = self.function("kv_update_q8_q8")?;
                let mut la = self.launcher(&f);
                la.arg(sa);
                la.arg(ss);
                la.arg(da);
                la.arg(ds);
                la.arg(&k32);
                la.arg(&t32);
                la.arg(&p32);
                la.arg(&d32);
                la.arg(&c32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }
            _ => Err(BackendError::Shape(
                "kv_update: unsupported format pair".to_string(),
            )),
        }
    }

    fn codebook_search(
        &self,
        x: &Tensor,
        table: &Tensor,
        idx: &mut [u32],
    ) -> Result<(), BackendError> {
        let rows = x.shape()[0] * x.shape()[1];
        let d = x.shape()[2];
        let v = table.shape()[0];
        // A2: validate before launching — copy_from_slice below panics on a
        // length mismatch, and a mismatched idx would tear the whole bridge
        // down (the CPU reference returns Err on the same contract). The
        // table width must also match d: the kernel indexes tbl[vi·d + j],
        // so a narrower/wider table reads OOB device memory.
        if table.shape()[1] != d {
            return Err(BackendError::Shape(format!(
                "codebook_search: table dim {} != x dim {d}",
                table.shape()[1]
            )));
        }
        if idx.len() != rows {
            return Err(BackendError::Shape(format!(
                "codebook_search: idx {} != rows {rows}",
                idx.len()
            )));
        }
        let idx_dev = self.stream.alloc_zeros::<u32>(rows).map_err(map_err)?;
        let f = self.function("codebook_search_f32")?;
        // One block per row — the kernel indexes rows via blockIdx.x.
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(table.as_cuda());
        la.arg(&idx_dev);
        let __a104 = rows as i32;
        la.arg(&__a104);
        let __a105 = v as i32;
        la.arg(&__a105);
        let __a106 = d as i32;
        la.arg(&__a106);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
        let got = self.stream.clone_dtoh(&idx_dev).map_err(map_err)?;
        idx.copy_from_slice(&got);
        Ok(())
    }
    };
}
