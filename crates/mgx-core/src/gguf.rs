//! Pure-Rust zero-copy mmap GGUF v2/v3 reader for NVFP4 Muse-Glimmer-1.5-30B & DFlash-2 checkpoints.

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array { elem_type: u32, len: usize },
}

#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub name: String,
    pub dims: Vec<usize>, // GGML order: dims[0] = ne0 (innermost / K), dims[1] = ne1 (rows / N)
    pub ggml_type: u32,
    pub offset: u64,
    pub nbytes: usize,
}

pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub alignment: usize,
    pub data_base: usize,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, GgufTensor>,
    pub tensor_order: Vec<String>,
    mmap: Mmap,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            bail!("GGUF unexpected EOF at offset {} (need {n})", self.pos);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.read_bytes(1)?[0]) }
    fn i8(&mut self) -> Result<i8> { Ok(self.read_bytes(1)?[0] as i8) }
    fn u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into()?)) }
    fn i16(&mut self) -> Result<i16> { Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into()?)) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn i32(&mut self) -> Result<i32> { Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn i64(&mut self) -> Result<i64> { Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn f32(&mut self) -> Result<f32> { Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn f64(&mut self) -> Result<f64> { Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn skip_value(&mut self, vtype: u32) -> Result<()> {
        match vtype {
            0 | 1 | 7 => { self.read_bytes(1)?; }
            2 | 3 => { self.read_bytes(2)?; }
            4 | 5 | 6 => { self.read_bytes(4)?; }
            8 => { let len = self.u64()? as usize; self.read_bytes(len)?; }
            9 => {
                let et = self.u32()?;
                let len = self.u64()? as usize;
                for _ in 0..len {
                    self.skip_value(et)?;
                }
            }
            10 | 11 | 12 => { self.read_bytes(8)?; }
            _ => bail!("unknown GGUF value type {vtype}"),
        }
        Ok(())
    }
    fn read_value(&mut self, vtype: u32) -> Result<GgufValue> {
        Ok(match vtype {
            0 => GgufValue::U8(self.u8()?),
            1 => GgufValue::I8(self.i8()?),
            2 => GgufValue::U16(self.u16()?),
            3 => GgufValue::I16(self.i16()?),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.i32()?),
            6 => GgufValue::F32(self.f32()?),
            7 => GgufValue::Bool(self.u8()? != 0),
            8 => GgufValue::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let len = self.u64()? as usize;
                match et {
                    0 | 1 | 7 => { self.read_bytes(len)?; }
                    2 | 3 => { self.read_bytes(len * 2)?; }
                    4 | 5 | 6 => { self.read_bytes(len * 4)?; }
                    10 | 11 | 12 => { self.read_bytes(len * 8)?; }
                    _ => {
                        for _ in 0..len {
                            self.skip_value(et)?;
                        }
                    }
                }
                GgufValue::Array { elem_type: et, len }
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.i64()?),
            12 => GgufValue::F64(self.f64()?),
            _ => bail!("unknown GGUF value type {vtype}"),
        })
    }
}

/// Known GGML tensor type sizes `(block_elems, block_bytes)`.
pub fn ggml_type_info(t: u32) -> (&'static str, Option<(usize, usize)>) {
    match t {
        0 => ("F32", Some((1, 4))),
        1 => ("F16", Some((1, 2))),
        2 => ("Q4_0", Some((32, 18))),
        3 => ("Q4_1", Some((32, 20))),
        6 => ("Q5_0", Some((32, 22))),
        7 => ("Q5_1", Some((32, 24))),
        8 => ("Q8_0", Some((32, 34))),
        9 => ("Q8_1", Some((32, 36))),
        10 => ("Q2_K", Some((256, 84))),
        11 => ("Q3_K", Some((256, 110))),
        12 => ("Q4_K", Some((256, 144))),
        13 => ("Q5_K", Some((256, 176))),
        14 => ("Q6_K", Some((256, 210))),
        15 => ("Q8_K", Some((256, 292))),
        16 => ("IQ2_XXS", Some((256, 66))),
        17 => ("IQ2_XS", Some((256, 74))),
        18 => ("IQ3_XXS", Some((256, 98))),
        19 => ("IQ1_S", Some((256, 50))),
        20 => ("IQ4_NL", Some((32, 18))),
        21 => ("IQ3_S", Some((256, 110))),
        22 => ("IQ2_S", Some((256, 82))),
        23 => ("IQ4_XS", Some((256, 136))),
        29 => ("IQ1_M", Some((256, 56))),
        30 => ("BF16", Some((1, 2))),
        39 => ("MXFP4", Some((32, 17))),
        40 => ("NVFP4", Some((64, 36))), // 64 elems = 4 sub-blocks of 16: 4x UE4M3 scales + 32B E2M1 = 36B (verified via offset!)
        42 => ("Q2_0", Some((64, 18))),  // 64 elems = 2B f16 scale + 16B packed 2-bit quants = 18B
        _ => ("UNKNOWN", None),
    }
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file).with_context(|| format!("mmap {}", path.display()))? };
        let mut cur = Cursor { buf: &mmap, pos: 0 };
        if cur.read_bytes(4)? != GGUF_MAGIC {
            bail!("{}: invalid GGUF magic", path.display());
        }
        let version = cur.u32()?;
        if version != 2 && version != 3 {
            bail!("{}: unsupported GGUF version {version}", path.display());
        }
        let n_tensors = cur.u64()? as usize;
        let n_kv = cur.u64()? as usize;

        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(GgufValue::U32(a)) => *a as usize,
            Some(GgufValue::U64(a)) => *a as usize,
            Some(GgufValue::I32(a)) => *a as usize,
            _ => 32usize,
        };

        let mut raw_tensors = Vec::with_capacity(n_tensors);
        let mut tensor_order = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.u64()? as usize);
            }
            let ggml_type = cur.u32()?;
            let offset = cur.u64()?;
            tensor_order.push(name.clone());
            raw_tensors.push(GgufTensor {
                name,
                dims,
                ggml_type,
                offset,
                nbytes: 0,
            });
        }

        let data_base = (cur.pos + alignment - 1) & !(alignment - 1);
        let data_len = mmap.len().saturating_sub(data_base);

        // Compute exact byte sizes via sorted offsets (works even for novel ggml_type IDs!)
        let mut idx_by_off: Vec<usize> = (0..raw_tensors.len()).collect();
        idx_by_off.sort_by_key(|&i| raw_tensors[i].offset);
        for w in 0..idx_by_off.len() {
            let i = idx_by_off[w];
            let start = raw_tensors[i].offset as usize;
            let end = if w + 1 < idx_by_off.len() {
                raw_tensors[idx_by_off[w + 1]].offset as usize
            } else {
                data_len
            };
            let ne: usize = raw_tensors[i].dims.iter().product::<usize>().max(1);
            let exact = ggml_type_info(raw_tensors[i].ggml_type)
                .1
                .map(|(be, bb)| (ne / be) * bb);
            raw_tensors[i].nbytes = exact.unwrap_or_else(|| end.saturating_sub(start));
        }

        let mut tensors = BTreeMap::new();
        for t in raw_tensors {
            tensors.insert(t.name.clone(), t);
        }

        Ok(Self {
            path,
            version,
            alignment,
            data_base,
            metadata,
            tensors,
            tensor_order,
            mmap,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<(&GgufTensor, &[u8])> {
        let meta = self
            .tensors
            .get(name)
            .with_context(|| format!("GGUF tensor `{name}` not found in {}", self.path.display()))?;
        let start = self.data_base + meta.offset as usize;
        let end = start + meta.nbytes;
        if end > self.mmap.len() {
            bail!("GGUF tensor `{name}` out of bounds ({end} > {})", self.mmap.len());
        }
        Ok((meta, &self.mmap[start..end]))
    }

    /// Raw span up to the next tensor's offset (useful for inspecting unknown ggml_type layouts).
    pub fn tensor_raw_span(&self, name: &str) -> Result<(&GgufTensor, usize, &[u8])> {
        let meta = self
            .tensors
            .get(name)
            .with_context(|| format!("GGUF tensor `{name}` not found"))?;
        let start = meta.offset as usize;
        let mut next = self.mmap.len() - self.data_base;
        for t in self.tensors.values() {
            let off = t.offset as usize;
            if off > start && off < next {
                next = off;
            }
        }
        let span = next - start;
        let abs0 = self.data_base + start;
        Ok((meta, span, &self.mmap[abs0..abs0 + span]))
    }

    pub fn inspect_summary(&self) {
        println!(
            "=== GGUF: {} (v{}, align={}, data_base={}, tensors={}, kv={}) ===",
            self.path.display(),
            self.version,
            self.alignment,
            self.data_base,
            self.tensors.len(),
            self.metadata.len()
        );
        println!("--- Metadata (non-array & array sizes) ---");
        for (k, v) in &self.metadata {
            match v {
                GgufValue::Str(s) if s.len() > 120 => println!("  {k} = Str(len={}) {:?}...", s.len(), &s[..80]),
                _ => println!("  {k} = {v:?}"),
            }
        }
        let mut by_type: BTreeMap<u32, (usize, u64, u64)> = BTreeMap::new();
        for name in &self.tensor_order {
            if let Ok((t, span, _)) = self.tensor_raw_span(name) {
                let ne: u64 = t.dims.iter().map(|&d| d as u64).product();
                let e = by_type.entry(t.ggml_type).or_insert((0, 0, 0));
                e.0 += 1;
                e.1 += ne;
                e.2 += span as u64;
            }
        }
        println!("--- Tensor Types ---");
        for (tid, (cnt, ne, bytes)) in &by_type {
            let (tname, _) = ggml_type_info(*tid);
            let bpe = if *ne > 0 { *bytes as f64 / *ne as f64 } else { 0.0 };
            println!(
                "  type={tid:2} ({tname:8}): count={cnt:4}, total_elems={ne:12}, total_bytes={:.2} MB, bytes/elem={bpe:.6} (bits/elem={:.4})",
                *bytes as f64 / 1e6,
                bpe * 8.0
            );
        }
        println!("--- First 45 Tensors ---");
        for name in self.tensor_order.iter().take(45) {
            if let Ok((t, span, raw)) = self.tensor_raw_span(name) {
                let ne: usize = t.dims.iter().product();
                let (tname, _) = ggml_type_info(t.ggml_type);
                print!(
                    "  {:48} dims={:<18?} type={:2}({:6}) span={:10} bpe={:.5}",
                    t.name,
                    t.dims,
                    t.ggml_type,
                    tname,
                    span,
                    span as f64 / ne.max(1) as f64
                );
                if t.ggml_type == 0 && ne == 1 && raw.len() >= 4 {
                    let v = f32::from_le_bytes(raw[0..4].try_into().unwrap());
                    print!(" val={v:.6e}");
                } else if t.ggml_type == 0 && ne <= 8192 && raw.len() >= ne * 4 {
                    let fs = bytemuck::cast_slice::<u8, f32>(&raw[..ne * 4]);
                    let mean = fs.iter().sum::<f32>() / fs.len() as f32;
                    print!(" f32[0..4]=[{:.4},{:.4},{:.4},{:.4}] mean={mean:.4}", fs[0], fs[1], fs[2], fs[3]);
                } else if t.ggml_type >= 35 && raw.len() >= 36 {
                    print!(" hex[0..36]={:02x?}", &raw[..36]);
                }
                println!();
            }
        }
        println!("--- Last 15 Tensors ---");
        for name in self.tensor_order.iter().rev().take(15).rev() {
            if let Ok((t, span, raw)) = self.tensor_raw_span(name) {
                let ne: usize = t.dims.iter().product();
                let (tname, _) = ggml_type_info(t.ggml_type);
                print!(
                    "  {:48} dims={:<18?} type={:2}({:6}) span={:10}",
                    t.name, t.dims, t.ggml_type, tname, span
                );
                if t.ggml_type == 0 && ne == 1 && raw.len() >= 4 {
                    let v = f32::from_le_bytes(raw[0..4].try_into().unwrap());
                    print!(" val={v:.6e}");
                } else if t.ggml_type == 0 && ne <= 8192 && raw.len() >= ne * 4 {
                    let fs = bytemuck::cast_slice::<u8, f32>(&raw[..ne * 4]);
                    let mean = fs.iter().sum::<f32>() / fs.len() as f32;
                    print!(" mean={mean:.4}");
                }
                println!();
            }
        }
    }

    pub fn read_str_array(&self, target_key: &str) -> Result<Vec<String>> {
        let mut cur = Cursor { buf: &self.mmap, pos: 8 };
        let _n_tensors = cur.u64()?;
        let n_kv = cur.u64()?;
        for _ in 0..n_kv {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            if key == target_key && vtype == 9 {
                let et = cur.u32()?;
                let len = cur.u64()? as usize;
                if et != 8 { bail!("{target_key}: expected string array, got et={et}"); }
                let mut out = Vec::with_capacity(len);
                for _ in 0..len { out.push(cur.string()?); }
                return Ok(out);
            }
            cur.skip_value(vtype)?;
        }
        bail!("{target_key} not found")
    }

    pub fn read_bool_array(&self, target_key: &str) -> Result<Vec<bool>> {
        let mut cur = Cursor { buf: &self.mmap, pos: 8 };
        let _n_tensors = cur.u64()?;
        let n_kv = cur.u64()?;
        for _ in 0..n_kv {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            if key == target_key && vtype == 9 {
                let et = cur.u32()?;
                let len = cur.u64()? as usize;
                if et != 7 { bail!("{target_key}: expected bool array, got et={et}"); }
                let b = cur.read_bytes(len)?;
                return Ok(b.iter().map(|&x| x != 0).collect());
            }
            cur.skip_value(vtype)?;
        }
        bail!("{target_key} not found")
    }

    pub fn read_i32_array(&self, target_key: &str) -> Result<Vec<i32>> {
        let mut cur = Cursor { buf: &self.mmap, pos: 8 };
        let _n_tensors = cur.u64()?;
        let n_kv = cur.u64()?;
        for _ in 0..n_kv {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            if key == target_key && vtype == 9 {
                let et = cur.u32()?;
                let len = cur.u64()? as usize;
                if et != 5 && et != 4 { bail!("{target_key}: expected i32/u32 array, got et={et}"); }
                let mut out = Vec::with_capacity(len);
                for _ in 0..len { out.push(cur.i32()?); }
                return Ok(out);
            }
            cur.skip_value(vtype)?;
        }
        bail!("{target_key} not found")
    }

    pub fn meta_u32(&self, key: &str) -> Result<u32> {
        match self.metadata.get(key) {
            Some(GgufValue::U32(v)) => Ok(*v),
            Some(GgufValue::I32(v)) => Ok(*v as u32),
            Some(GgufValue::U64(v)) => Ok(*v as u32),
            Some(GgufValue::I64(v)) => Ok(*v as u32),
            other => bail!("GGUF key `{key}` expected integer, got {other:?}"),
        }
    }

    pub fn meta_f32(&self, key: &str) -> Result<f32> {
        match self.metadata.get(key) {
            Some(GgufValue::F32(v)) => Ok(*v),
            Some(GgufValue::F64(v)) => Ok(*v as f32),
            other => bail!("GGUF key `{key}` expected float, got {other:?}"),
        }
    }

    pub fn is_nvfp4_model(&self) -> bool {
        self.tensors
            .get("blk.0.ffn_gate.weight")
            .map(|t| t.ggml_type == 40)
            .unwrap_or(false)
    }

    pub fn tensor_f32_scalar(&self, name: &str) -> Result<f32> {
        let (meta, raw) = self.tensor(name)?;
        if meta.ggml_type != 0 || raw.len() < 4 {
            bail!("GGUF tensor `{name}` expected F32 scalar, got type={} len={}", meta.ggml_type, raw.len());
        }
        Ok(f32::from_le_bytes(raw[0..4].try_into()?))
    }

    pub fn muse_config(&self) -> Result<crate::MuseGlimmerConfig> {
        let arch = match self.metadata.get("general.architecture") {
            Some(GgufValue::Str(s)) => s.as_str(),
            _ => "muse-glimmer",
        };
        if arch != "muse-glimmer" {
            bail!("GGUF general.architecture expected `muse-glimmer`, got `{arch}`");
        }
        let hidden_size = self.meta_u32("muse-glimmer.embedding_length")? as usize;
        let intermediate_size = self.meta_u32("muse-glimmer.feed_forward_length")? as usize;
        let num_hidden_layers = self.meta_u32("muse-glimmer.block_count")? as usize;
        let num_attention_heads = self.meta_u32("muse-glimmer.attention.head_count")? as usize;
        let num_key_value_heads = self.meta_u32("muse-glimmer.attention.head_count_kv")? as usize;
        let head_dim = self.meta_u32("muse-glimmer.attention.key_length")? as usize;
        let max_position_embeddings = self.meta_u32("muse-glimmer.context_length")? as usize;
        let sliding_window = self.meta_u32("muse-glimmer.attention.sliding_window")? as usize;
        let rms_norm_eps = self.meta_f32("muse-glimmer.attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let output_multiplier = self.meta_f32("muse-glimmer.logit_scale").unwrap_or(0.19611613513818404);
        let final_logit_softcapping = self.meta_f32("muse-glimmer.final_logit_softcapping").unwrap_or(20.0);
        let rope_base = self.meta_f32("muse-glimmer.rope.freq_base").unwrap_or(500000.0) as f64;
        let swa_pat = self.read_bool_array("muse-glimmer.attention.sliding_window_pattern")?;
        if swa_pat.len() != num_hidden_layers {
            bail!("sliding_window_pattern len {} != block_count {num_hidden_layers}", swa_pat.len());
        }
        let mut layer_types = Vec::with_capacity(num_hidden_layers);
        let mut layer_rope_theta = Vec::with_capacity(num_hidden_layers);
        for &is_swa in &swa_pat {
            if is_swa {
                layer_types.push("sliding_attention".to_string());
                layer_rope_theta.push(rope_base);
            } else {
                layer_types.push("full_attention".to_string());
                layer_rope_theta.push(0.0);
            }
        }
        let qk_scale_factor = self
            .tensor("blk.0.attn_q_norm.weight")
            .ok()
            .and_then(|(_, raw)| (raw.len() >= 4).then(|| f32::from_le_bytes(raw[0..4].try_into().unwrap())))
            .unwrap_or(3.87);
        let (emb_meta, _) = self.tensor("token_embd.weight")?;
        let vocab_size = *emb_meta.dims.get(1).context("token_embd.weight dims[1]")?;
        Ok(crate::MuseGlimmerConfig {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            sliding_window,
            layer_types,
            layer_rope_theta,
            rms_norm_eps,
            post_norm_eps: 1e-8,
            qk_scale_factor,
            output_multiplier,
            final_logit_softcapping,
            bos_token_id: self.meta_u32("tokenizer.ggml.bos_token_id").unwrap_or(200000),
            eos_token_id: self.meta_u32("tokenizer.ggml.eos_token_id").unwrap_or(200001),
            pad_token_id: self.meta_u32("tokenizer.ggml.padding_token_id").unwrap_or(200018),
        })
    }

    pub fn dflash2_config(&self) -> Result<crate::DFlash2Config> {
        let hidden_size = self.meta_u32("dflash.embedding_length")? as usize;
        let intermediate_size = self.meta_u32("dflash.feed_forward_length")? as usize;
        let num_hidden_layers = self.meta_u32("dflash.block_count")? as usize;
        let num_attention_heads = self.meta_u32("dflash.attention.head_count")? as usize;
        let num_key_value_heads = self.meta_u32("dflash.attention.head_count_kv")? as usize;
        let head_dim = self.meta_u32("dflash.attention.key_length")? as usize;
        let rms_norm_eps = self.meta_f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let sliding_window = self.meta_u32("dflash.attention.sliding_window").unwrap_or(2048) as usize;
        let block_size = self.meta_u32("dflash.block_size").unwrap_or(16) as usize;
        let conv_kernel_size = self.meta_u32("dflash.conv_kernel_size").unwrap_or(2) as usize;
        let conv_group_size = self.meta_u32("dflash.conv_group_size").unwrap_or(16) as usize;
        let selector_rank = self.meta_u32("dflash.selector_rank").unwrap_or(256) as usize;
        let selector_top_k = self.meta_u32("dflash.selector_top_k").unwrap_or(16) as usize;
        let mask_token_id = self.meta_u32("tokenizer.ggml.mask_token_id").unwrap_or(201818);
        let target_layer_ids: Vec<usize> = self
            .read_i32_array("dflash.target_layers")
            .unwrap_or_else(|_| vec![1, 13, 25, 37, 49])
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let (pred_meta, _) = self.tensor("selector_predecessor.weight")?;
        let vocab_size = *pred_meta.dims.get(1).context("selector_predecessor.weight dims[1]")?;
        Ok(crate::DFlash2Config {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            rms_norm_eps,
            is_causal: false,
            sliding_window,
            dflash_config: crate::config::DFlash2InnerConfig {
                block_size,
                mask_token_id,
                target_layer_ids,
                conv_kernel_size,
                conv_group_size,
                selector_rank,
                selector_top_k,
            },
        })
    }

    /// Construct an exact HuggingFace `tokenizers::Tokenizer` directly from GGUF metadata
    /// (`tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`) — ZERO Python!
    /// Matches Meta Muse-Glimmer-1.5-30B `inkling2` BPE + `ignore_merges: true` + 2048 special tokens bit-for-bit.
    pub fn build_tokenizer(&self) -> Result<tokenizers::Tokenizer> {
        let tokens = self.read_str_array("tokenizer.ggml.tokens")?;
        let merges = self.read_str_array("tokenizer.ggml.merges")?;
        let token_types = self.read_i32_array("tokenizer.ggml.token_type")?;
        let bos_id = self.meta_u32("tokenizer.ggml.bos_token_id").unwrap_or(200000);
        let bos_tok = tokens
            .get(bos_id as usize)
            .cloned()
            .unwrap_or_else(|| "<|begin_of_text|>".to_string());

        let mut added_tokens = Vec::new();
        let mut vocab = serde_json::Map::with_capacity(tokens.len());
        for (id, tok) in tokens.iter().enumerate() {
            let tt = token_types.get(id).copied().unwrap_or(1);
            if tt == 3 {
                added_tokens.push(serde_json::json!({
                    "id": id,
                    "content": tok,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }));
            } else {
                vocab.insert(tok.clone(), serde_json::Value::from(id as u64));
            }
        }
        let merges_val: Vec<serde_json::Value> = merges.into_iter().map(serde_json::Value::String).collect();

        let regex = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": regex },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": true,
                        "use_regex": false
                    }
                ]
            },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    { "SpecialToken": { "id": bos_tok, "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } }
                ],
                "pair": [
                    { "SpecialToken": { "id": bos_tok, "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "SpecialToken": { "id": bos_tok, "type_id": 1 } },
                    { "Sequence": { "id": "B", "type_id": 1 } }
                ],
                "special_tokens": {
                    bos_tok.clone(): {
                        "id": bos_tok,
                        "ids": [bos_id],
                        "tokens": [bos_tok]
                    }
                }
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": true,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": true,
                "vocab": vocab,
                "merges": merges_val
            }
        });
        let bytes = serde_json::to_vec(&tok_json)?;
        tokenizers::from_bytes(&bytes).map_err(|e| anyhow::anyhow!("GGUF tokenizer build: {e}"))
    }

    /// Compare NVFP4 GGUF layout, scales, norms, and embeddings against reference `.mgx` file.
    pub fn verify_layout_against_mgx(&self, mgx: &crate::MgxFile) -> Result<()> {
        const E2M1: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        fn ue4m3_to_f32(b: u8) -> f32 {
            let exp = ((b >> 3) & 0x0F) as i32;
            let mant = (b & 0x07) as f32;
            if exp == 0 { (mant / 8.0) * 2.0f32.powi(-6) }
            else { (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7) }
        }
        fn cosine(a: &[f32], b: &[f32]) -> (f32, f32) {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            ((dot / (na.sqrt() * nb.sqrt()).max(1e-18)) as f32, (na.sqrt() / nb.sqrt().max(1e-18)) as f32)
        }

        if let (Ok(names), Ok(flags)) = (
            self.read_str_array("general.tensor_extra.name"),
            self.read_bool_array("general.tensor_extra.prec_a4"),
        ) {
            let n_true = flags.iter().filter(|&&x| x).count();
            println!("=== prec_a4: {n_true}/{} true ===", flags.len());
            for (nm, fl) in names.iter().zip(flags.iter()).take(20) {
                println!("  {nm:40} prec_a4={fl}");
            }
        }

        let is_df = self.tensors.contains_key("fc.weight");
        // 1. Check norms
        if !is_df {
            for (gn, mn) in [
                ("blk.0.attn_norm.weight", "layers.0.input_layernorm.weight"),
                ("blk.0.post_attention_norm.weight", "layers.0.post_attention_layernorm.weight"),
                ("blk.0.ffn_norm.weight", "layers.0.pre_feedforward_layernorm.weight"),
                ("blk.0.post_ffw_norm.weight", "layers.0.post_feedforward_layernorm.weight"),
                ("output_norm.weight", "norm.weight"),
            ] {
                let (_, gr) = self.tensor(gn)?;
                let (_, mr) = mgx.tensor(mn)?;
                let gf = bytemuck::cast_slice::<u8, f32>(gr);
                let mf = bytemuck::cast_slice::<u8, f32>(mr);
                let (c_raw, r_raw) = cosine(gf, mf);
                let gf_p1: Vec<f32> = gf.iter().map(|&v| v + 1.0).collect();
                let (c_p1, r_p1) = cosine(&gf_p1, mf);
                println!("NORM {gn:34} vs {mn:38}: raw=(cos={c_raw:.5}, norm_ratio={r_raw:.4}) | +1=(cos={c_p1:.5}, norm_ratio={r_p1:.4}) | mgx[0..3]=[{:.4},{:.4},{:.4}] gguf[0..3]=[{:.4},{:.4},{:.4}]",
                    mf[0], mf[1], mf[2], gf[0], gf[1], gf[2]);
            }
        }

        // 2. Check NVFP4 nibble ordering on row 0..4 of blk.0.ffn_gate.weight vs layers.0.mlp.gate_proj.weight
        let (gm, graw) = self.tensor("blk.0.ffn_gate.weight")?;
        let (_, gsc_raw) = self.tensor("blk.0.ffn_gate.scale")?;
        let gsc = f32::from_le_bytes(gsc_raw[0..4].try_into()?);
        let (mm, mraw) = mgx.tensor("layers.0.mlp.gate_proj.weight")?;
        let k = gm.dims[0];
        let full_n = mm.shape[0];
        let sc_off = mm.meta_u64("sc_off")? as usize;
        let off_off = mm.meta_u64("off_off")? as usize;
        let sc_m = bytemuck::cast_slice::<u8, u16>(&mraw[sc_off..sc_off + full_n * (k / 256) * 2]);
        let of_m = bytemuck::cast_slice::<u8, u16>(&mraw[off_off..off_off + full_n * (k / 256) * 2]);

        let mut ref_row = vec![0.0f32; k];
        for j in 0..k / 2 {
            let b = mraw[j];
            let g0 = (2 * j) / 256;
            let s = half::f16::from_bits(sc_m[g0]).to_f32();
            let o = half::f16::from_bits(of_m[g0]).to_f32();
            ref_row[2 * j] = s * ((b & 0x0F) as f32 + o);
            ref_row[2 * j + 1] = s * ((b >> 4) as f32 + o);
        }

        let n_blk = k / 64;
        let mut v_inter = vec![0.0f32; k];
        let mut v_split8 = vec![0.0f32; k];
        let mut v_split32 = vec![0.0f32; k];
        for bi in 0..n_blk {
            let blk = &graw[bi * 36..(bi + 1) * 36];
            let ds = [ue4m3_to_f32(blk[0]), ue4m3_to_f32(blk[1]), ue4m3_to_f32(blk[2]), ue4m3_to_f32(blk[3])];
            let qs = &blk[4..36];
            for sb in 0..4 {
                let sc = ds[sb] * gsc;
                for j in 0..8 {
                    let b = qs[sb * 8 + j];
                    let lo = E2M1[(b & 0x0F) as usize] * sc;
                    let hi = E2M1[(b >> 4) as usize] * sc;
                    v_inter[bi * 64 + sb * 16 + 2 * j] = lo;
                    v_inter[bi * 64 + sb * 16 + 2 * j + 1] = hi;
                    v_split8[bi * 64 + sb * 16 + j] = lo;
                    v_split8[bi * 64 + sb * 16 + j + 8] = hi;
                }
            }
            for j in 0..32 {
                let b = qs[j];
                v_split32[bi * 64 + j] = E2M1[(b & 0x0F) as usize] * ds[j / 16] * gsc;
                v_split32[bi * 64 + j + 32] = E2M1[(b >> 4) as usize] * ds[2 + j / 16] * gsc;
            }
        }
        let (ci, ri) = cosine(&v_inter, &ref_row);
        let (cs8, rs8) = cosine(&v_split8, &ref_row);
        let (cs32, rs32) = cosine(&v_split32, &ref_row);
        println!("NVFP4 blk.0.ffn_gate row0 vs MGX:");
        println!("  interleaved (2j, 2j+1): cos={ci:.6}, norm_ratio={ri:.5}");
        println!("  split-8     (j, j+8)  : cos={cs8:.6}, norm_ratio={rs8:.5}");
        println!("  split-32    (j, j+32) : cos={cs32:.6}, norm_ratio={rs32:.5}");

        // 3. Check sliding_window_pattern, token_embd, attn_q/k/v/gate/o, output.weight vs MGX!
        if let Ok(pat) = self.read_bool_array("muse-glimmer.attention.sliding_window_pattern") {
            let n_true = pat.iter().filter(|&&b| b).count();
            println!("SWA pattern: {n_true}/{} true, first 8 = {:?}", pat.len(), &pat[..pat.len().min(8)]);
        }
        // Check token_embd row 65811 ("Paris")
        if !is_df {
            let e_mgx = crate::HostEmbedTable::from_mgx(mgx)?;
            let e_gguf = crate::HostEmbedTable::from_gguf(self)?;
            let r_m: Vec<f32> = e_mgx.row(65811).iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
            let r_g: Vec<f32> = e_gguf.row(65811).iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
            let (ce, re) = cosine(&r_g, &r_m);
            println!("EMBED row 65811 vs MGX: cos={ce:.6}, norm_ratio={re:.5}");
        }
        // Helper to dequantize row `r` of MGX FQ4 and row `r` of GGUF NVFP4 (split-8)
        let deq_mgx_row = |name: &str, r: usize| -> Result<Vec<f32>> {
            let (mm, mraw) = mgx.tensor(name)?;
            let full_n = mm.shape[0];
            let k = mm.shape[1];
            let ng = k / 256;
            let sc_off = mm.meta_u64("sc_off")? as usize;
            let off_off = mm.meta_u64("off_off")? as usize;
            let sc_m = bytemuck::cast_slice::<u8, u16>(&mraw[sc_off..sc_off + full_n * ng * 2]);
            let of_m = bytemuck::cast_slice::<u8, u16>(&mraw[off_off..off_off + full_n * ng * 2]);
            let mut out = vec![0.0f32; k];
            let rb = &mraw[r * (k / 2)..(r + 1) * (k / 2)];
            for j in 0..k / 2 {
                let b = rb[j];
                let g0 = (2 * j) / 256;
                let s = half::f16::from_bits(sc_m[r * ng + g0]).to_f32();
                let o = half::f16::from_bits(of_m[r * ng + g0]).to_f32();
                out[2 * j] = s * ((b & 0x0F) as f32 + o);
                out[2 * j + 1] = s * ((b >> 4) as f32 + o);
            }
            Ok(out)
        };
        let deq_gguf_row = |wname: &str, sname: &str, r: usize| -> Result<Vec<f32>> {
            let (gm, graw) = self.tensor(wname)?;
            let gsc = self.tensor_f32_scalar(sname)?;
            let k = gm.dims[0];
            let n_blk = k / 64;
            let mut out = vec![0.0f32; k];
            let rb = &graw[r * n_blk * 36..(r + 1) * n_blk * 36];
            for bi in 0..n_blk {
                let blk = &rb[bi * 36..(bi + 1) * 36];
                let ds = [ue4m3_to_f32(blk[0]), ue4m3_to_f32(blk[1]), ue4m3_to_f32(blk[2]), ue4m3_to_f32(blk[3])];
                let qs = &blk[4..36];
                for sb in 0..4 {
                    let sc = ds[sb] * gsc;
                    for j in 0..8 {
                        let b = qs[sb * 8 + j];
                        out[bi * 64 + sb * 16 + j] = E2M1[(b & 0x0F) as usize] * sc;
                        out[bi * 64 + sb * 16 + j + 8] = E2M1[(b >> 4) as usize] * sc;
                    }
                }
            }
            Ok(out)
        };
        // Check if this is DFlash-2 GGUF or Target GGUF
        let is_df = self.tensors.contains_key("fc.weight");
        if is_df {
            for (gn, mn) in [
                ("blk.0.attn_q_norm.weight", "layers.0.self_attn.q_norm.weight"),
                ("blk.0.attn_k_norm.weight", "layers.0.self_attn.k_norm.weight"),
            ] {
                let (_, gr) = self.tensor(gn)?;
                let (_, mr) = mgx.tensor(mn)?;
                let gf = bytemuck::cast_slice::<u8, f32>(gr);
                let mf = bytemuck::cast_slice::<u8, f32>(mr);
                let mut unperm = vec![0.0f32; 128];
                for d in 0..64 {
                    unperm[d] = gf[2 * d];
                    unperm[64 + d] = gf[2 * d + 1];
                }
                let (c_raw, _) = cosine(gf, mf);
                let (c_unp, _) = cosine(&unperm, mf);
                println!("DF NORM {gn:26} vs {mn}: raw_cos={c_raw:.6} | unperm_cos={c_unp:.6}");
            }
            for (gw, gs, mw, r_g, r_m) in [
                ("blk.0.attn_q.weight", "blk.0.attn_q.scale", "layers.0.self_attn.q_proj.weight", 1, 1),
                ("blk.0.attn_q.weight", "blk.0.attn_q.scale", "layers.0.self_attn.q_proj.weight", 1, 64),
                ("blk.0.attn_k.weight", "blk.0.attn_k.scale", "layers.0.self_attn.k_proj.weight", 1, 1),
                ("blk.0.attn_k.weight", "blk.0.attn_k.scale", "layers.0.self_attn.k_proj.weight", 1, 64),
            ] {
                let vg = deq_gguf_row(gw, gs, r_g)?;
                let vm = deq_mgx_row(mw, r_m)?;
                let (c, nr) = cosine(&vg, &vm);
                println!("DF MAT {gw}[{r_g}] vs {mw}[{r_m}]: cos={c:.6}, norm_ratio={nr:.5}");
            }
            return Ok(());
        }
        for (gw, gs, mw, r_g, r_m) in [
            ("blk.0.attn_q.weight", "blk.0.attn_q.scale", "layers.0.self_attn.q_proj.weight", 0, 0),
            ("blk.0.attn_q.weight", "blk.0.attn_q.scale", "layers.0.self_attn.q_proj.weight", 1, 1),
            ("blk.0.attn_q.weight", "blk.0.attn_q.scale", "layers.0.self_attn.q_proj.weight", 1, 64),
            ("blk.3.attn_q.weight", "blk.3.attn_q.scale", "layers.3.self_attn.q_proj.weight", 1, 1),
            ("blk.3.attn_q.weight", "blk.3.attn_q.scale", "layers.3.self_attn.q_proj.weight", 1, 64),
            ("blk.3.attn_k.weight", "blk.3.attn_k.scale", "layers.3.self_attn.k_proj.weight", 1, 1),
            ("blk.3.attn_k.weight", "blk.3.attn_k.scale", "layers.3.self_attn.k_proj.weight", 1, 64),
        ] {
            let vg = deq_gguf_row(gw, gs, r_g)?;
            let vm = deq_mgx_row(mw, r_m)?;
            let (c, nr) = cosine(&vg, &vm);
            println!("MAT {gw}[{r_g}] vs {mw}[{r_m}]: cos={c:.6}, norm_ratio={nr:.5}");
        }

        // 4. Verify pure-Rust GGUF tokenizer matches MGX embedded tokenizer bit-for-bit on EN/ES/UK/RU!
        if let Some(tj) = mgx.tokenizer_json() {
            let t_mgx = tokenizers::from_bytes(tj.as_bytes())
                .map_err(|e| anyhow::anyhow!("mgx tok: {e}"))?;
            let t_gguf = self.build_tokenizer()?;
            let enc_opts = tokenizers::EncodeOptions::no_specials();
            let samples = [
                "<|begin_of_text|><|start|>user<|message|>Extract JSON facts: Madrid, 2026-03-14, €1,250.50.<|eot|><|start|>assistant",
                "Привет! Извлеки факты из текста в JSON: Киев, 15 марта 2026, сумма 42000 грн.",
                "Привіт! Категоризуй відгуки українською: «Доставка швидка, товар чудовий!»",
                "¡Hola! Extrae entidades en español: Banco Santander reportó ingresos de 14.200 millones.",
            ];
            let mut all_ok = true;
            for (idx, s) in samples.iter().enumerate() {
                let a = t_mgx.encode(*s, &enc_opts).wait().map_err(|e| anyhow::anyhow!("{e}"))?[0].ids().to_vec();
                let b = t_gguf.encode(*s, &enc_opts).wait().map_err(|e| anyhow::anyhow!("{e}"))?[0].ids().to_vec();
                if a != b {
                    println!("TOKENIZER MISMATCH sample #{idx}: mgx={} ids vs gguf={} ids", a.len(), b.len());
                    all_ok = false;
                }
            }
            println!("TOKENIZER PARITY (EN/RU/UK/ES + special tokens): {}", if all_ok { "100% BIT-EXACT PASS" } else { "MISMATCH" });
        }
        Ok(())
    }
}
