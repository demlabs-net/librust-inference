//! свёртки, im2col, maxpool — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

macro_rules! cuda_backend_conv {
    () => {

    fn dflash2_conv(
        &self,
        x: &Tensor,
        base: &Tensor,
        dynamic: &Tensor,
        y: &Tensor,
        kernel: usize,
        group_size: usize,
        block_size: usize,
        side: usize,
    ) -> Result<(), BackendError> {
        let (n_tokens, n_embd) = (y.shape()[0] as i32, y.shape()[1] as i32);
        let n_groups = n_embd / group_size as i32;
        let f = self.function("dflash2_conv_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (
                (n_tokens as u32).div_ceil(32),
                (n_embd as u32).div_ceil(8),
                1,
            ),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(base.as_cuda());
        la.arg(dynamic.as_cuda());
        la.arg(y.as_cuda());
        la.arg(&n_tokens);
        la.arg(&n_embd);
        // N1 (build fix): the `&(expr as i32)` temporaries were dropped while
        // borrowed (E0716); bind to locals so the launch builder can borrow them.
        let kernel32 = kernel as i32;
        let group32 = group_size as i32;
        let block32 = block_size as i32;
        la.arg(&kernel32);
        la.arg(&group32);
        la.arg(&block32);
        la.arg(&n_groups);
        let side32 = side as i32;
        la.arg(&side32);
        unsafe { la.launch(cfg).map_err(map_err)? };
        Ok(())
    }
    fn conv1d(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        pad_l: usize,
        pad_r: usize,
        dil: usize,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        self.conv1d_groups(x, w, bias, stride, pad_l, pad_r, dil, 1, y)
    }

    fn conv1d_groups(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        pad_l: usize,
        pad_r: usize,
        dil: usize,
        groups: usize,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        let (b, t, cin) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let (cout, _, k) = (w.shape()[0], w.shape()[1], w.shape()[2]);
        // Q22 (mirror of the CPU reference): groups == 0 divides by zero in
        // the kernel (`cin / groups`, `cout / groups`); groups > cin or a
        // cin not divisible by groups reads wrong weight rows; the weight
        // row count cin_g must equal cin / groups.
        let cin_g = w.shape()[1];
        if groups == 0
            || groups > cin
            || cin % groups != 0
            || cout % groups != 0
            || cin_g != cin / groups
        {
            return Err(BackendError::Shape(format!(
                "conv1d_groups: group mismatch (cout={cout}, cin={cin}, groups={groups}, cin_g={cin_g})"
            )));
        }
        // Q22b: stride == 0 divides by zero, and a padded input smaller
        // than the dilated kernel window underflowed the usize `tout`
        // (wrapped → nonsense shape / huge grid). Guard BEFORE computing
        // tout — the CPU oracle shares the same arithmetic.
        if stride == 0 {
            return Err(BackendError::Shape(format!(
                "conv1d_groups: stride 0 (t={t}, pad_l={pad_l}, pad_r={pad_r}, dil={dil}, k={k})"
            )));
        }
        if t + pad_l + pad_r < dil * (k - 1) + 1 {
            return Err(BackendError::Shape(format!(
                "conv1d_groups: padded input {} smaller than the dilated kernel window {} (t={t}, pad_l={pad_l}, pad_r={pad_r}, dil={dil}, k={k})",
                t + pad_l + pad_r,
                dil * (k - 1) + 1
            )));
        }
        let tout = (t + pad_l + pad_r - dil * (k - 1) - 1) / stride + 1;
        if tout == 0 {
            // Unreachable since the Q22b window guard (the CPU now returns
            // Err for this case as well) — kept as belt-and-braces against a
            // 0-element launch (invalid 0-block grid).
            self.stream.memset_zeros(y.as_cuda_mut()).map_err(map_err)?;
            return Ok(());
        }
        let n = b * tout * cout;
        let f = self.function("conv1d_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        if let Some(bi) = bias {
            la.arg(bi.as_cuda());
        } else {
            la.arg(x.as_cuda()); // dummy — kernel guards via has_bias
        }
        la.arg(y.as_cuda());
        let b32 = b as i32;
        let t32 = t as i32;
        let cin32 = cin as i32;
        let cout32 = cout as i32;
        let cin_g32 = (cin / groups) as i32;
        let k32 = k as i32;
        let s32 = stride as i32;
        let pl32 = pad_l as i32;
        let pr32 = pad_r as i32;
        let dil32 = dil as i32;
        let tout32 = tout as i32;
        let has_bias = if bias.is_some() { 1i32 } else { 0i32 };
        let groups32 = groups as i32;
        la.arg(&b32);
        la.arg(&t32);
        la.arg(&cin32);
        la.arg(&cout32);
        la.arg(&cin_g32);
        la.arg(&k32);
        la.arg(&s32);
        la.arg(&pl32);
        la.arg(&pr32);
        la.arg(&dil32);
        la.arg(&tout32);
        la.arg(&has_bias);
        la.arg(&groups32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn conv2d_nchw(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        pad_h: usize,
        pad_w: usize,
        stride_t: usize,
        stride_f: usize,
        time_major_out: bool,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        let (n, ci, h, wdim) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
        let (co, _, kh, kw) = (w.shape()[0], w.shape()[1], w.shape()[2], w.shape()[3]);
        if ci != w.shape()[1] {
            return Err(BackendError::Shape("conv2d: channel mismatch".into()));
        }
        if stride_t == 0 || stride_f == 0 {
            return Err(BackendError::Shape("conv2d: stride 0".into()));
        }
        // R (iter-8 review): the same usize-underflow class conv1d guarded —
        // a window larger than the padded input wrapped oh/ow to a huge
        // value and the launch OOB-wrote y (no shape check here).
        if h + pad_h < kh || wdim + pad_w < kw {
            return Err(BackendError::Shape(format!(
                "conv2d: padded input {}x{} smaller than the kernel {}x{}",
                h + pad_h,
                wdim + pad_w,
                kh,
                kw
            )));
        }
        // LEFT padding (Metal conv2d_f32 semantics) — symmetric padding here
        // would make the kernel write past the output buffer (oh too big).
        let (oh, ow) = (
            (h + pad_h - kh) / stride_t + 1,
            (wdim + pad_w - kw) / stride_f + 1,
        );
        let n_elems = if time_major_out {
            n * oh * co * ow
        } else {
            n * co * oh * ow
        };
        let f = self.function("conv2d_nchw_f32")?;
        let cfg = LaunchConfig::for_num_elems(n_elems as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        if let Some(bi) = bias {
            la.arg(bi.as_cuda());
        } else {
            la.arg(x.as_cuda());
        }
        la.arg(y.as_cuda());
        let n32 = n as i32;
        let ci32 = ci as i32;
        let h32 = h as i32;
        let w32 = wdim as i32;
        let co32 = co as i32;
        let kh32 = kh as i32;
        let kw32 = kw as i32;
        let ph32 = pad_h as i32;
        let pw32 = pad_w as i32;
        let st32 = stride_t as i32;
        let sf32 = stride_f as i32;
        let oh32 = oh as i32;
        let ow32 = ow as i32;
        let has_bias = if bias.is_some() { 1i32 } else { 0i32 };
        let tmo = if time_major_out { 1i32 } else { 0i32 };
        la.arg(&n32);
        la.arg(&ci32);
        la.arg(&h32);
        la.arg(&w32);
        la.arg(&co32);
        la.arg(&kh32);
        la.arg(&kw32);
        la.arg(&ph32);
        la.arg(&pw32);
        la.arg(&st32);
        la.arg(&sf32);
        la.arg(&oh32);
        la.arg(&ow32);
        la.arg(&has_bias);
        la.arg(&tmo);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn maxpool2d(&self, x: &Tensor, y: &Tensor, kh: usize, kw: usize) -> Result<(), BackendError> {
        let (n, c, h, wdim) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
        let (oh, ow) = (h / kh, wdim / kw);
        let n_elems = n * c * oh * ow;
        let f = self.function("maxpool2d_f32")?;
        let cfg = LaunchConfig::for_num_elems(n_elems as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let __a24 = n as i32;
        la.arg(&__a24);
        let __a25 = c as i32;
        la.arg(&__a25);
        let __a26 = h as i32;
        la.arg(&__a26);
        let __a27 = wdim as i32;
        la.arg(&__a27);
        let __a28 = kh as i32;
        la.arg(&__a28);
        let __a29 = kw as i32;
        la.arg(&__a29);
        let __a30 = oh as i32;
        la.arg(&__a30);
        let __a31 = ow as i32;
        la.arg(&__a31);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn conv_transpose1d(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        let (b, t, cin) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let (_, cout, k) = (w.shape()[0], w.shape()[1], w.shape()[2]);
        let tout = (t - 1) * stride + k;
        // Детерминированный вариант (аудит 2026-10-13): поток на выход,
        // аккумулятор в регистре, bias слит — без memset и без atomicAdd.
        let n = b * tout * cout;
        let f = self.function("conv_transpose1d_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        let hb = bias.is_some() as i32;
        if let Some(bi) = bias {
            la.arg(bi.as_cuda());
        } else {
            la.arg(x.as_cuda()); // dummy — kernel guards via has_bias
        }
        la.arg(&hb);
        la.arg(y.as_cuda());
        let __a32 = b as i32;
        la.arg(&__a32);
        let __a33 = t as i32;
        la.arg(&__a33);
        let __a34 = cin as i32;
        la.arg(&__a34);
        let __a35 = cout as i32;
        la.arg(&__a35);
        let __a36 = k as i32;
        la.arg(&__a36);
        let __a37 = stride as i32;
        la.arg(&__a37);
        let __a38 = tout as i32;
        la.arg(&__a38);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
        Ok(())
    }

    fn im2col1d(
        &self,
        x: &Tensor,
        xc: &Tensor,
        k: usize,
        stride: usize,
        pad_l: usize,
        dil: usize,
        tout: usize,
    ) -> Result<(), BackendError> {
        let (b, t, cin) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let n = b * tout * cin * k;
        let f = self.function("im2col1d_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(xc.as_cuda());
        let __a = b as i32;
        la.arg(&__a);
        let __b = t as i32;
        la.arg(&__b);
        let __c = cin as i32;
        la.arg(&__c);
        let __d = k as i32;
        la.arg(&__d);
        let __e = stride as i32;
        la.arg(&__e);
        let __f = pad_l as i32;
        la.arg(&__f);
        let __g = dil as i32;
        la.arg(&__g);
        let __h = tout as i32;
        la.arg(&__h);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn im2col_t1d(
        &self,
        x: &Tensor,
        xc: &Tensor,
        k: usize,
        stride: usize,
        tout: usize,
    ) -> Result<(), BackendError> {
        let (b, tin, cin) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let n = b * tout * cin * k;
        let f = self.function("im2col_t1d_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(xc.as_cuda());
        let __a = b as i32;
        la.arg(&__a);
        let __b = tin as i32;
        la.arg(&__b);
        let __c = cin as i32;
        la.arg(&__c);
        let __d = k as i32;
        la.arg(&__d);
        let __e = stride as i32;
        la.arg(&__e);
        let __f = tout as i32;
        la.arg(&__f);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
    };
}
