//! Ming-Image (inclusionAI's Ming-Image-0.2-Design, MIT).
//!
//! The image half is Z-Image's transformer (see [`crate::zimage`]) with
//! zero-masked padding and a second caption, and Wan 2.1's RGBA autoencoder
//! (see [`crate::wan_vae`]).
//!
//! The prompt goes through the MLLM (see [`crate::bailing_moe`]) with 256
//! learned query rows after it, and two heads turn its states into the
//! transformer's caption: the query rows' last states through `proj_in`, a
//! non-causal Qwen2 connector and `proj_out` (256 rows, 2560 wide, the
//! transformer's `cap_embedder` input), and the prompt's states at three
//! depths through `proj_directvlm` (one row per prompt token, already the
//! transformer's 3840 wide).

use crate::bailing_moe::{BailingConfig, BailingMoe, ExpertWeights};
use crate::conv::{Dense, FeatureMap};
use crate::matrix::Matrix;
use crate::network::NetworkError;
use crate::safetensors::ShardedSafeTensors;
use crate::text_encoder::{TextEncoder, TextEncoderConfig, rms_norm};
use crate::tokenizer::Bpe;
use crate::transformer::Precision;
use crate::zimage::linear;
use std::path::Path;

/// The MLLM depths `proj_directvlm` reads, concatenated in this order:
/// `hidden_states[5]`, `[12]` and the last (after the final norm).
pub const DIRECT_LAYERS: [usize; 3] = [5, 12, 20];

/// What sits between the MLLM and the transformer: `mlp/` and `connector/`.
pub struct MingHeads {
    /// The rows that stand in for the 256 image patch tokens, `[256, 2048]`.
    pub query_tokens: Matrix,
    proj_in: Dense,
    connector: TextEncoder,
    proj_out: Dense,
    direct_norm: Vec<f32>,
    direct: Dense,
}

impl MingHeads {
    /// Reads `mlp/` and `connector/` of a Ming-Image directory, the
    /// connector's linears at `precision`.
    pub fn load(model: &Path, precision: Precision) -> Result<Self, NetworkError> {
        let mut mlp = ShardedSafeTensors::open(model.join("mlp/model.safetensors"))?;
        let mut config = TextEncoderConfig::from_file(model.join("connector/config.json"))?;
        config.causal = false;
        let mut file =
            ShardedSafeTensors::open(model.join("connector/model.safetensors.index.json"))?;
        let mut connector = TextEncoder::read_at(&mut file, "model.", config, precision)?;
        // Only states go in, never token ids.
        connector.embeddings = Matrix::new(0, connector.config().d_model);
        Ok(Self {
            query_tokens: mlp.matrix("query_tokens_dict.16x16")?,
            proj_in: linear(&mut mlp, "proj_in")?,
            connector,
            proj_out: linear(&mut mlp, "proj_out")?,
            direct_norm: mlp.tensor("proj_directvlm.0.weight")?.0,
            direct: linear(&mut mlp, "proj_directvlm.1")?,
        })
    }

    /// The query rows' last MLLM states, `[256, 2048]`, to the
    /// transformer's caption rows, `[256, 2560]`.
    pub fn connector_rows(&self, states: &Matrix) -> Result<Matrix, NetworkError> {
        let embeds = self.proj_in.forward(states)?;
        self.proj_out
            .forward(&self.connector.forward_embeds(embeds)?)
    }

    /// The prompt's MLLM states at [`DIRECT_LAYERS`], concatenated per row
    /// (`[tokens, 6144]`), to pre-projected caption rows, `[tokens, 3840]`.
    pub fn direct_rows(&self, taps: &Matrix) -> Result<Matrix, NetworkError> {
        self.direct.forward(&rms_norm(taps, &self.direct_norm, 1e-5))
    }
}

/// The prompt as `apply_chat_template` in `processing_bailingmm2.py` writes
/// one user turn, with the default (non-thinking) system prompt.
pub fn chat_template(prompt: &str) -> String {
    picture_template(prompt, 0)
}

/// [`chat_template`] with an edit's picture ahead of the prompt: `<image>`,
/// `patches` patch tokens (one per 28-pixel square), `</image>` and a line
/// break, as the processor expands the message's image entry.
pub fn picture_template(prompt: &str, patches: usize) -> String {
    let picture = match patches {
        0 => String::new(),
        n => format!("<image>{}</image>\n", "<imagePatch>".repeat(n)),
    };
    format!(
        "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|>\
         <role>HUMAN</role>{picture}{prompt}<|role_end|><role>ASSISTANT</role>"
    )
}

/// The prompt's ids followed by the image block the reference appends
/// (`<image>`, 256 patch tokens, `</image>`), each token's `[t, h, w]`
/// position and whether it is a patch token.
///
/// The positions are `get_t_scale_rope_index`: text counts up on all three
/// axes; a run of patch tokens over a merged `h x w` grid takes the next
/// step `t` and sits at `[t, t + row - (h - 1) / 2, t + column - (w - 1) / 2]`.
/// The runs are `picture`'s merged grid when the prompt holds an edit's
/// picture, then the generated image's one row of 256 (grid `[1, 2, 512]`
/// after the 2 x 2 merge).
pub fn sequence(
    prompt_ids: &[u32],
    patch: u32,
    picture: Option<(usize, usize)>,
) -> (Vec<u32>, Vec<[f32; 3]>, Vec<bool>) {
    let mut ids = prompt_ids.to_vec();
    ids.push(patch + 1);
    ids.extend(std::iter::repeat_n(patch, QUERY_ROWS));
    ids.push(patch + 2);
    let mut grids = picture.into_iter().chain([(1, QUERY_ROWS)]);
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(ids.len());
    let mut next = 0usize;
    while positions.len() < ids.len() {
        if ids[positions.len()] != patch {
            positions.push([next as f32; 3]);
        } else {
            let (h, w) = grids.next().expect("one grid a patch run");
            for row in 0..h {
                for column in 0..w {
                    let at = |i: usize, n: usize| (next + i) as f32 - ((n - 1) / 2) as f32;
                    positions.push([next as f32, at(row, h), at(column, w)]);
                }
            }
        }
        next += 1;
    }
    let image = ids.iter().map(|id| *id == patch).collect();
    (ids, positions, image)
}

/// Learned query rows, one per patch token of the 16 x 16 generation grid.
pub const QUERY_ROWS: usize = 256;

/// How wide a connector row is, the caption width the denoiser reads.
pub const CONNECTOR_WIDTH: usize = 2560;

/// [`MingEncoder`] read on its first prompt and kept: its routed experts are
/// about 8 GB in NF4 on the host, so it is read once the denoiser has had the
/// chance to move to the device and leave the host.
pub struct LazyMingEncoder {
    model: std::path::PathBuf,
    precision: Precision,
    encoder: std::sync::OnceLock<MingEncoder>,
    /// An edit's picture as the vision tower reads it, while one is set.
    pub picture: Option<FeatureMap>,
    vae: std::sync::OnceLock<crate::wan_vae::WanVaeEncoder>,
    /// The device an edit's picture is encoded on, when set.
    #[cfg(feature = "cuda")]
    pub gpu: Option<std::sync::Arc<crate::cuda_image::ImageGpu>>,
    /// `None` inside once the upload failed, so it is not retried.
    #[cfg(feature = "cuda")]
    device_vae: std::sync::OnceLock<Option<crate::cuda_image::wan_vae::DeviceWanEncoder>>,
}

impl LazyMingEncoder {
    pub fn new(model: &Path, precision: Precision) -> Self {
        Self {
            model: model.to_owned(),
            precision,
            encoder: std::sync::OnceLock::new(),
            picture: None,
            vae: std::sync::OnceLock::new(),
            #[cfg(feature = "cuda")]
            gpu: None,
            #[cfg(feature = "cuda")]
            device_vae: std::sync::OnceLock::new(),
        }
    }

    /// An edit's picture (RGB in `[-1, 1]`, the size of the picture to make)
    /// as the denoiser's reference latent, through the Wan 2.1 encoder. The
    /// picture is opaque: alpha 1, as the pipeline's RGBA conversion has it.
    /// The encoder is read on the first edit and kept: on the device when
    /// [`Self::gpu`] is set, on the host otherwise or if the device fails.
    pub fn reference_latent(&self, image: &FeatureMap) -> Result<FeatureMap, NetworkError> {
        let mut frame = FeatureMap::new(4, image.height, image.width);
        frame.data[..image.data.len()].copy_from_slice(&image.data);
        frame.data[image.data.len()..].fill(1.0);
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.gpu {
            if self.device_vae.get().is_none() {
                let device =
                    crate::cuda_image::wan_vae::DeviceWanEncoder::upload(gpu, self.host_vae()?);
                // ponytail: the host copy stays read (about 250 MB) for the
                // fallback below; drop it if host memory gets tight.
                let _ = self.device_vae.set(device.ok());
            }
            if let Some(Some(device)) = self.device_vae.get()
                && let Ok(mean) = device.encode_mean(&frame)
            {
                let mut latent = [mean];
                device.config.normalize(&mut latent);
                let [latent] = latent;
                return Ok(latent);
            }
        }
        Ok(self.host_vae()?.encode(&[frame])?.remove(0))
    }

    fn host_vae(&self) -> Result<&crate::wan_vae::WanVaeEncoder, NetworkError> {
        if self.vae.get().is_none() {
            let config =
                crate::wan_vae::WanVaeConfig::from_file(self.model.join("vae/config.json"))?;
            let vae = crate::wan_vae::WanVaeEncoder::load(
                self.model.join("vae/diffusion_pytorch_model.safetensors"),
                config,
            )?;
            let _ = self.vae.set(vae);
        }
        Ok(self.vae.get().expect("set above"))
    }

    /// [`MingEncoder::encode`], reading the model first if this is the first
    /// prompt.
    pub fn encode(&self, prompt: &str) -> Result<(Matrix, Matrix), NetworkError> {
        if self.encoder.get().is_none() {
            let encoder = MingEncoder::load(
                &self.model,
                self.precision,
                ExpertWeights::Four(crate::quantized::Codebook::Nf4),
            )?;
            let _ = self.encoder.set(encoder);
        }
        self.encoder.get().expect("set above").encode_with(prompt, self.picture.as_ref())
    }
}

/// The language model with its routed experts already rounded to NF4, the
/// rest as the checkpoint has it, minus `lm_head`: written on the first load
/// and read instead of `mllm/`'s shards after. `RB_MING_NF4` names another
/// path for it, or is `0` to neither write nor read one.
pub const NF4_FILE: &str = "mllm/model.nf4.safetensors";

/// Where the NF4 copy is kept, `None` when `RB_MING_NF4=0`.
pub fn nf4_path(model: &Path) -> Option<std::path::PathBuf> {
    match std::env::var_os("RB_MING_NF4") {
        Some(value) if value == "0" => None,
        Some(value) => Some(value.into()),
        None => Some(model.join(NF4_FILE)),
    }
}

/// `mllm/`'s weights: the NF4 copy when it is there and `nf4` asks for
/// experts in NF4, the published shards otherwise.
pub fn mllm_weights(model: &Path, nf4: bool) -> Result<ShardedSafeTensors, NetworkError> {
    match nf4_path(model).filter(|cache| nf4 && cache.exists()) {
        Some(cache) => ShardedSafeTensors::open(cache),
        None => ShardedSafeTensors::open(model.join("mllm/model.safetensors.index.json")),
    }
}

/// Writes the NF4 copy ([`NF4_FILE`]): `llm`'s 4-bit experts as `<name>.nf4` (packed
/// indices, `U8`) and `<name>.nf4_scales`, every other tensor of `source`
/// but `lm_head` copied at its own width. Through a `.part` file, so a load
/// that dies half way leaves nothing to be read.
fn write_nf4(
    source: &mut ShardedSafeTensors,
    llm: &BailingMoe,
    path: &Path,
) -> Result<(), NetworkError> {
    use crate::safetensors::Dtype;
    use std::borrow::Cow;
    let names: Vec<String> = source
        .names()
        .filter(|name| !name.contains("lm_head"))
        .map(str::to_owned)
        .collect();
    // (written name, shape, dtype, source name, 0 whole / 1 packed / 2 scales)
    let mut layout = Vec::new();
    for name in names {
        if let Some(weight) = llm.expert_weight(&name) {
            let (packed, scales, _) = weight.four_bit().expect("expert_weight is 4-bit");
            let rows = weight.shape().0;
            let pair = [(".nf4", packed.len(), Dtype::U8, 1), (".nf4_scales", scales.len(), Dtype::F32, 2)];
            for (suffix, len, dtype, part) in pair {
                layout.push((format!("{name}{suffix}"), vec![rows, len / rows], dtype, name.clone(), part));
            }
            continue;
        }
        let info = source
            .info(&name)
            .ok_or_else(|| NetworkError::InvalidDataset(format!("no header for {name}")))?;
        let dtype = match info.dtype {
            Dtype::Bf16 => Dtype::Bf16,
            _ => Dtype::F32,
        };
        layout.push((name.clone(), info.shape, dtype, name, 0));
    }
    let tensors: Vec<(String, Vec<usize>, Dtype)> = layout
        .iter()
        .map(|(name, shape, dtype, ..)| (name.clone(), shape.clone(), *dtype))
        .collect();
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    let part = std::path::PathBuf::from(part);
    crate::safetensors::write_streamed(&part, &tensors, &Default::default(), |index| {
        let (_, _, _, name, kind) = &layout[index];
        let Some(weight) = llm.expert_weight(name).filter(|_| *kind > 0) else {
            return Ok(Cow::Owned(source.tensor(name)?.0));
        };
        let (packed, scales, _) = weight.four_bit().expect("expert_weight is 4-bit");
        Ok(match kind {
            1 => Cow::Owned(packed.iter().map(|b| *b as f32).collect()),
            _ => Cow::Borrowed(scales),
        })
    })?;
    std::fs::rename(&part, path)?;
    Ok(())
}

/// Ming-Image's prompt encoder: tokenizer, the Bailing MoE language model and
/// the heads that turn its states into the transformer's two captions.
pub struct MingEncoder {
    tokenizer: Bpe,
    llm: BailingMoe,
    heads: MingHeads,
    patch: u32,
    model: std::path::PathBuf,
    precision: Precision,
    /// The vision tower, read on the first edit.
    vision: std::sync::OnceLock<crate::ming_vision::MingVision>,
}

impl MingEncoder {
    /// Reads `mllm/`, `mlp/` and `connector/`: attention, the dense layers
    /// and the connector at `precision`, the routed experts as `experts`.
    pub fn load(
        model: &Path,
        precision: Precision,
        experts: ExpertWeights,
    ) -> Result<Self, NetworkError> {
        let settings: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(model.join("mllm/config.json"))
                .map_err(|error| NetworkError::InvalidConfig(error.to_string()))?,
        )
        .map_err(|error| NetworkError::InvalidConfig(error.to_string()))?;
        let llm_config = settings.get("llm_config").unwrap_or(&settings);
        let patch = llm_config
            .get("image_patch_token")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| NetworkError::InvalidConfig("no image_patch_token".into()))?
            as u32;
        let config = BailingConfig::from_json(llm_config)?;
        let nf4 = experts == ExpertWeights::Four(crate::quantized::Codebook::Nf4);
        let mut file = mllm_weights(model, nf4)?;
        let llm = BailingMoe::read(&mut file, config, precision, experts)?;
        if let Some(cache) = nf4_path(model).filter(|cache| nf4 && !cache.exists()) {
            // A directory that cannot be written keeps loading from the shards.
            if let Err(error) = write_nf4(&mut file, &llm, &cache) {
                eprintln!("ming: not keeping {}: {error}", cache.display());
            }
        }
        drop(file);
        Ok(Self {
            tokenizer: Bpe::from_file(model.join("mllm/tokenizer.json"))?,
            llm,
            heads: MingHeads::load(model, precision)?,
            patch,
            model: model.to_owned(),
            precision,
            vision: std::sync::OnceLock::new(),
        })
    }

    /// The templated prompt's token ids.
    pub fn prompt_ids(&self, prompt: &str) -> Result<Vec<u32>, NetworkError> {
        self.tokenizer.encode(&chat_template(prompt))
    }

    /// `(connector rows [256, 2560], pre-projected rows [tokens, 3840])`, the
    /// two captions of [`crate::zimage::ZImage`] with `zero_masked` set.
    pub fn encode(&self, prompt: &str) -> Result<(Matrix, Matrix), NetworkError> {
        self.encode_with(prompt, None)
    }

    /// [`MingEncoder::encode`] for an edit: `picture` (RGB in `[0, 1]`, sides
    /// multiples of 28, see [`crate::ming_vision::prepare`]) goes through the
    /// vision tower into the prompt ahead of the instruction.
    pub fn encode_with(
        &self,
        prompt: &str,
        picture: Option<&FeatureMap>,
    ) -> Result<(Matrix, Matrix), NetworkError> {
        let seen = match picture {
            None => None,
            Some(picture) => {
                if self.vision.get().is_none() {
                    let mut file = mllm_weights(&self.model, true)?;
                    let _ = self.vision.set(crate::ming_vision::MingVision::read(&mut file, self.precision)?);
                }
                let rows = self.vision.get().expect("set above").forward(picture)?;
                let side = 2 * crate::ming_vision::PATCH;
                Some(((picture.height / side, picture.width / side), rows))
            }
        };
        let patches = seen.as_ref().map_or(0, |(_, rows)| rows.rows);
        let prompt_ids = self.tokenizer.encode(&picture_template(prompt, patches))?;
        let states = self.states_with(&prompt_ids, seen.as_ref())?;
        let t = prompt_ids.len();
        let hidden = self.llm.config().hidden;
        let last = &states[self.llm.config().layers];
        let mut taps = Matrix::new(t, hidden * DIRECT_LAYERS.len());
        for (row, target) in taps.data.chunks_mut(taps.cols).enumerate() {
            for (k, layer) in DIRECT_LAYERS.iter().enumerate() {
                target[k * hidden..(k + 1) * hidden].copy_from_slice(states[*layer].row(row));
            }
        }
        let query = Matrix::from_vec(
            QUERY_ROWS,
            hidden,
            last.data[(t + 1) * hidden..(t + 1 + QUERY_ROWS) * hidden].to_vec(),
        );
        Ok((self.heads.connector_rows(&query)?, self.heads.direct_rows(&taps)?))
    }

    /// The language model's `hidden_states` over the prompt and image block.
    pub fn states(&self, prompt_ids: &[u32]) -> Result<Vec<Matrix>, NetworkError> {
        self.states_with(prompt_ids, None)
    }

    /// [`MingEncoder::states`] with an edit's picture: its merged grid and
    /// the tower's rows, which replace the prompt's patch tokens' embeddings.
    fn states_with(
        &self,
        prompt_ids: &[u32],
        picture: Option<&((usize, usize), Matrix)>,
    ) -> Result<Vec<Matrix>, NetworkError> {
        let (ids, positions, image) = sequence(prompt_ids, self.patch, picture.map(|(grid, _)| *grid));
        let mut embeds = self.llm.embed(&ids)?;
        let hidden = embeds.cols;
        if let Some((_, rows)) = picture {
            let first = prompt_ids.iter().position(|id| *id == self.patch).ok_or_else(|| {
                NetworkError::InvalidConfig("the prompt lost its picture's tokens".into())
            })?;
            if rows.cols != hidden || prompt_ids[first..].iter().take_while(|id| **id == self.patch).count() != rows.rows {
                return Err(NetworkError::InvalidConfig("the picture's rows do not fit its tokens".into()));
            }
            embeds.data[first * hidden..(first + rows.rows) * hidden].copy_from_slice(&rows.data);
        }
        let start = (prompt_ids.len() + 1) * hidden;
        embeds.data[start..start + QUERY_ROWS * hidden]
            .copy_from_slice(&self.heads.query_tokens.data);
        self.llm.hidden_states(embeds, &positions, &image)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use crate::conv::FeatureMap;
    use crate::diffusion::Denoiser;
    use crate::matrix::Matrix;
    use crate::mmdit::Conditioning;
    use crate::safetensors::{SafeTensors, ShardedSafeTensors};
    use crate::transformer::Precision;
    use std::path::PathBuf;

    fn relative(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len(), "lengths differ");
        let (gap, norm) = got
            .iter()
            .zip(want)
            .fold((0.0f64, 0.0f64), |(g, n), (a, b)| {
                (g + ((a - b) as f64).powi(2), n + (*b as f64).powi(2))
            });
        (gap / norm).sqrt() as f32
    }

    fn dirs() -> (PathBuf, PathBuf) {
        let env = |name: &str| std::env::var(name).ok();
        let home = env("HOME").unwrap_or_default();
        (
            PathBuf::from(env("RB_MING_REF").expect("RB_MING_REF")),
            PathBuf::from(
                env("RB_MING_MODEL")
                    .unwrap_or_else(|| format!("{home}/models/Ming-Image-0.2-Design")),
            ),
        )
    }

    /// The RGBA decoder against diffusers' `AutoencoderKLQwenImage` in F32
    /// (`tools/ming_refs.py ... vae` in RustingFrame), on device 0.
    #[test]
    #[ignore = "needs Ming-Image-0.2-Design, the output of tools/ming_refs.py and a CUDA device"]
    fn ming_vae_matches_diffusers() {
        let (reference, model) = dirs();
        let mut file = SafeTensors::open(reference.join("vae.safetensors")).unwrap();
        let latent = file.tensor("latent").unwrap();
        let image = file.tensor("image").unwrap();
        let config =
            crate::wan_vae::WanVaeConfig::from_file(model.join("vae/config.json")).unwrap();
        assert!(!config.residual);
        let mut decoder = crate::wan_vae::WanVaeDecoder::load(
            model.join("vae/diffusion_pytorch_model.safetensors"),
            config,
        )
        .unwrap();
        decoder
            .attach_device(&crate::cuda_image::ImageGpu::new(0).unwrap())
            .unwrap();
        let mut frames = vec![FeatureMap {
            channels: 16,
            height: latent.1[1],
            width: latent.1[2],
            data: latent.0,
        }];
        decoder.config.denormalize(&mut frames);
        let got = decoder.decode(&frames).unwrap().swap_remove(0);
        assert_eq!(
            [got.channels, got.height, got.width],
            [image.1[0], image.1[1], image.1[2]]
        );
        let error = relative(&got.data, &image.0);
        eprintln!("ming vae: relative L2 {error:.3e}");
        assert!(error < 1e-2, "{error}");
    }

    /// The vision tower and `linear_proj` an edit reads its picture with,
    /// against the reference's own code in F32 (`tools/ming_refs.py ... vit`).
    #[test]
    #[ignore = "needs Ming-Image-0.2-Design and tools/ming_refs.py output"]
    fn ming_vision_matches_reference() {
        let (reference, model) = dirs();
        let mut file = SafeTensors::open(reference.join("vit.safetensors")).unwrap();
        let image = file.tensor("image").unwrap();
        let embeds = file.tensor("embeds").unwrap();
        let mut weights = super::mllm_weights(&model, true).unwrap();
        let vision = crate::ming_vision::MingVision::read(&mut weights, Precision::F32).unwrap();
        let picture = FeatureMap {
            channels: image.1[0],
            height: image.1[1],
            width: image.1[2],
            data: image.0,
        };
        let got = vision.forward(&picture).unwrap();
        assert_eq!([got.rows, got.cols], [embeds.1[0], embeds.1[1]]);
        let error = relative(&got.data, &embeds.0);
        eprintln!("ming vision tower: relative L2 {error:.3e}");
        assert!(error < 1e-3, "{error}");
    }

    /// The Wan 2.1 encoder an edit reads its reference with, against
    /// diffusers (`tools/ming_refs.py ... vae_encode`), on the host.
    #[test]
    #[ignore = "needs Ming-Image-0.2-Design and the output of tools/ming_refs.py"]
    fn ming_vae_encoder_matches_diffusers() {
        let (reference, model) = dirs();
        let mut file = SafeTensors::open(reference.join("vae_encode.safetensors")).unwrap();
        let image = file.tensor("image").unwrap();
        let latent = file.tensor("latent").unwrap();
        let config =
            crate::wan_vae::WanVaeConfig::from_file(model.join("vae/config.json")).unwrap();
        let encoder = crate::wan_vae::WanVaeEncoder::load(
            model.join("vae/diffusion_pytorch_model.safetensors"),
            config,
        )
        .unwrap();
        let frame = FeatureMap {
            channels: image.1[0],
            height: image.1[1],
            width: image.1[2],
            data: image.0,
        };
        let got = encoder.encode(&[frame]).unwrap().swap_remove(0);
        assert_eq!(
            [got.channels, got.height, got.width],
            [latent.1[0], latent.1[1], latent.1[2]]
        );
        let error = relative(&got.data, &latent.0);
        eprintln!("ming vae encoder: relative L2 {error:.3e}");
        assert!(error < 1e-3, "{error}");
    }

    /// [`super::LazyMingEncoder::reference_latent`] on the device against
    /// diffusers (as above), then the time of a 1024x1024 edit picture on the
    /// host and on the device, the encoder already read.
    #[test]
    #[ignore = "needs Ming-Image-0.2-Design, tools/ming_refs.py output and a CUDA device"]
    fn ming_reference_latent_on_the_device() {
        let (reference, model) = dirs();
        let mut file = SafeTensors::open(reference.join("vae_encode.safetensors")).unwrap();
        let image = file.tensor("image").unwrap();
        let latent = file.tensor("latent").unwrap();
        let frame =
            FeatureMap::from_vec(image.1[0], image.1[1], image.1[2], image.0).unwrap();
        let gpu = crate::cuda_image::ImageGpu::new(0).unwrap();
        let host = super::LazyMingEncoder::new(&model, Precision::F32);
        let encoder = crate::cuda_image::wan_vae::DeviceWanEncoder::upload(
            &gpu,
            host.host_vae().unwrap(),
        )
        .unwrap();
        let mut got = [encoder.encode_mean(&frame).unwrap()];
        encoder.config.normalize(&mut got);
        let error = relative(&got[0].data, &latent.0);
        eprintln!("ming vae encoder on the device: relative L2 {error:.3e}");
        assert!(error < 1e-2, "{error}");
        drop(encoder);
        let mut device = super::LazyMingEncoder::new(&model, Precision::F32);
        device.gpu = Some(gpu);
        let big = FeatureMap::from_vec(
            3,
            1024,
            1024,
            (0..3 * 1024 * 1024).map(|i| ((i * 7919 % 2001) as f32 / 1000.0) - 1.0).collect(),
        )
        .unwrap();
        for (name, encoder) in [("device", &device), ("host", &host)] {
            for run in 0..2 {
                let started = std::time::Instant::now();
                encoder.reference_latent(&big).unwrap();
                eprintln!("ming reference latent 1024x1024 {name} run {run}: {:?}", started.elapsed());
            }
        }
        assert!(device.device_vae.get().is_some_and(Option::is_some), "not on the device");
    }

    /// `proj_in`, the non-causal connector and `proj_out` against
    /// transformers (`tools/ming_refs.py ... connector`), on the host.
    #[test]
    #[ignore = "needs Ming-Image-0.2-Design and the output of tools/ming_refs.py"]
    fn ming_connector_matches_reference() {
        let (reference, model) = dirs();
        let mut file = SafeTensors::open(reference.join("connector.safetensors")).unwrap();
        let (hidden, shape) = file.tensor("hidden").unwrap();
        let (want, _) = file.tensor("rows").unwrap();
        for (precision, limit) in [(Precision::F32, 1e-4), (Precision::Q8, 2e-2)] {
            let heads = super::MingHeads::load(&model, precision).unwrap();
            let got = heads
                .connector_rows(&Matrix::from_vec(shape[0], shape[1], hidden.clone()))
                .unwrap();
            let error = relative(&got.data, &want);
            eprintln!("ming connector {precision:?}: relative L2 {error:.3e}");
            assert!(error < limit, "{precision:?}: {error}");
        }
    }

    /// One transformer step against the reference `diffusion/transformer.py`
    /// in F32 (`tools/ming_refs.py ... dit`): random connector rows through
    /// `cap_embedder` plus pre-projected rows, zero-masked padding. Q8 on
    /// device 0. With `REF=1` the reference also carries an edit picture's latent
    /// as the second frame: 5.8e-2 at 512^2 (`Q8=1`), 6.7e-2 without.
    #[test]
    #[ignore = "needs Ming-Image-0.2-Design, the output of tools/ming_refs.py and a CUDA device"]
    fn ming_transformer_matches_reference() {
        let (reference, model) = dirs();
        let mut file = SafeTensors::open(reference.join("dit.safetensors")).unwrap();
        let mut read = |name: &str| file.tensor(name).unwrap();
        let (noise, shape) = read("noise");
        let (connector, _) = read("connector");
        let (projected, _) = read("projected");
        let (want, _) = read("out");
        let settings: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(reference.join("dit.json")).unwrap(),
        )
        .unwrap();
        let sigma = settings["sigma"].as_f64().unwrap() as f32;

        let config =
            crate::zimage::ZImageConfig::from_file(model.join("transformer/config.json")).unwrap();
        assert!(config.zero_masked);
        let mut weights = ShardedSafeTensors::open(
            model.join("transformer/diffusion_pytorch_model.safetensors.index.json"),
        )
        .unwrap();
        let mut dit = crate::zimage::ZImage::read(&mut weights, config, Precision::Q8).unwrap();
        drop(weights);
        dit.attach_device(&crate::gpu_transformer::GpuContext::new(0).unwrap())
            .unwrap();

        let (grid, patch) = (shape[1], dit.config().patch);
        let pack = |data: Vec<f32>| {
            let map = FeatureMap {
                channels: 16,
                height: grid,
                width: grid,
                data,
            };
            crate::conv::pixel_unshuffle(&map, patch)
                .unwrap()
                .to_tokens()
        };
        dit.set_conditioning(Conditioning {
            text: Matrix::from_vec(256, 2560, connector),
            pooled: projected,
            height: grid / patch,
            width: grid / patch,
            guidance: 0.0,
        });
        // `REF=1` output: an edit's reference latent as the second frame.
        dit.set_reference(file.tensor("ref").ok().map(|(r, _)| pack(r)));
        let got = dit.denoise(&pack(noise), sigma).unwrap();
        // The reference's raw output is the negated velocity.
        let want = pack(want.iter().map(|v| -v).collect());
        let error = relative(&got.data, &want.data);
        eprintln!("ming transformer step: relative L2 {error:.3e}");
        // Measured 1.24e-1 against the F32 reference and 6.73e-2 against one
        // whose block weights are rounded as Q8 rounds them (`Q8=1`). The
        // reference itself moves 1.11e-1 under that rounding, so the int8
        // weights make the gap on these random inputs, not a bug; what is
        // left against the rounded reference is the device's BF16
        // activations. Z-Image's real-prompt step 0 is 1.5e-2 (see its test).
        assert!(error < 0.15, "{error}");
    }

    fn mllm_reference(reference: &std::path::Path) -> (serde_json::Value, Vec<Matrix>, Vec<f32>) {
        let settings: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(reference.join("mllm.json")).unwrap(),
        )
        .unwrap();
        let mut file = SafeTensors::open(reference.join("mllm.safetensors")).unwrap();
        let (states, shape) = file.tensor("states").unwrap();
        let (experts, _) = file.tensor("experts").unwrap();
        let size = shape[1] * shape[2];
        let states = states
            .chunks(size)
            .map(|chunk| Matrix::from_vec(shape[1], shape[2], chunk.to_vec()))
            .collect();
        (settings, states, experts)
    }

    /// The Bailing MoE language model one layer at a time against the
    /// reference (`tools/ming_refs.py ... mllm`, transformers in F32): each
    /// layer gets the reference's input, so one layer's error does not feed
    /// the next. Attention, the dense and shared MLPs and the routers in F32,
    /// the routed experts Q8, so the routers see what the reference's do.
    /// Also checks the tokenizer. Host only, about 1.5 GB at a time.
    ///
    /// Measured: worst layer 3.3e-3 (the last, normed), and 4 of 46,880
    /// expert picks differ, near-ties in layers 7 and 10. With attention in
    /// Q8 as well, 1.6e-2 and about 4% of tokens swap one expert.
    #[test]
    #[ignore = "needs Ming-Image-0.2-Design and the output of tools/ming_refs.py"]
    fn ming_mllm_layers_match_reference() {
        use crate::bailing_moe::{BailingConfig, BailingLayer, ExpertWeights, Rope};
        let (reference, model) = dirs();
        let (settings, states, experts) = mllm_reference(&reference);
        let tokenizer = crate::tokenizer::Bpe::from_file(model.join("mllm/tokenizer.json")).unwrap();
        let text = super::chat_template(settings["prompt"].as_str().unwrap());
        assert_eq!(text, settings["text"].as_str().unwrap());
        let prompt_ids = tokenizer.encode(&text).unwrap();
        let want: Vec<u32> = settings["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_u64().unwrap() as u32)
            .collect();
        let (ids, positions, image) = super::sequence(&prompt_ids, 157157, None);
        assert_eq!(ids, want);

        let config = BailingConfig::from_file(model.join("mllm/config.json")).unwrap();
        let rope = Rope::new(&positions, config.rope_dim, config.rope_theta);
        let mut file =
            ShardedSafeTensors::open(model.join("mllm/model.safetensors.index.json")).unwrap();
        let norm = file.tensor("model.model.norm.weight").unwrap().0;
        let rows = ids.len();
        let (mut worst, mut differing) = (0.0f32, 0usize);
        for i in 0..config.layers {
            let layer = BailingLayer::read(
                &mut file,
                "model.model.layers",
                i,
                &config,
                Precision::F32,
                ExpertWeights::Q8,
            )
            .unwrap();
            let (mut got, chosen) = layer.forward_routed(&states[i], &rope, &image, &config).unwrap();
            if i + 1 == config.layers {
                got = crate::text_encoder::rms_norm(&got, &norm, config.eps);
            }
            let error = relative(&got.data, &states[i + 1].data);
            let mut different = 0;
            if i >= config.dense_layers {
                let k = config.top_k;
                let offset = (i - config.dense_layers) * rows * k;
                for (token, experts_got) in chosen.iter().enumerate() {
                    let want: Vec<usize> = experts[offset + token * k..offset + (token + 1) * k]
                        .iter()
                        .map(|e| *e as usize)
                        .collect();
                    different += experts_got.iter().filter(|e| !want.contains(e)).count();
                }
            }
            eprintln!("ming mllm layer {i}: relative L2 {error:.3e}, {different} of {rows} x 8 picks differ");
            worst = worst.max(error);
            differing += different;
        }
        assert!(worst < 1e-2, "{worst}");
        // Near-ties that summation order can tip, nothing more.
        assert!(differing * 1000 <= rows * config.top_k * config.layers, "{differing}");
    }

    /// The whole prompt encoder as the pipeline runs it (experts NF4, the
    /// rest Q8) against the reference's `hidden_states` at the depths the
    /// heads read. Measured: 3.1e-2, 3.0e-2 and 2.6e-1 at depths 5, 12 and
    /// 20, a 3 s forward. The last depth is fragile in the model itself: the
    /// reference run in BF16, as it ships, moves 1.4e-1 there and picks a
    /// different expert in 15% of slots. Layer by layer with NF4 experts
    /// the step error is 2.1e-2 at layer 1 and at most 3.0e-2 elsewhere,
    /// with 4 picks differing, so the gap is rounding carried forward.
    #[test]
    #[ignore = "needs Ming-Image-0.2-Design and the output of tools/ming_refs.py"]
    fn ming_mllm_matches_reference() {
        use crate::bailing_moe::ExpertWeights;
        use crate::quantized::Codebook;
        let (reference, model) = dirs();
        let (settings, states, _) = mllm_reference(&reference);
        let encoder =
            super::MingEncoder::load(&model, Precision::Q8, ExpertWeights::Four(Codebook::Nf4))
                .unwrap();
        let prompt_ids = encoder.prompt_ids(settings["prompt"].as_str().unwrap()).unwrap();
        let started = std::time::Instant::now();
        let got = encoder.states(&prompt_ids).unwrap();
        eprintln!("ming mllm forward: {:.1} s", started.elapsed().as_secs_f32());
        for layer in super::DIRECT_LAYERS {
            let error = relative(&got[layer].data, &states[layer].data);
            eprintln!("ming mllm hidden_states[{layer}]: relative L2 {error:.3e}");
            assert!(error < if layer == 20 { 0.3 } else { 0.05 }, "{layer}: {error}");
        }
    }
}

#[cfg(test)]
mod sequence_tests {
    #[test]
    fn a_picture_takes_one_step_and_centres_its_grid() {
        let p = 9;
        let (ids, positions, image) = super::sequence(&[1, p, p, p, p, 2], p, Some((2, 2)));
        assert_eq!(ids.len(), 6 + 2 + super::QUERY_ROWS);
        assert_eq!(&positions[..7], &[
            [0.0; 3],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
            [1.0, 2.0, 1.0],
            [1.0, 2.0, 2.0],
            [2.0; 3],
            [3.0; 3],
        ]);
        assert_eq!(positions[7], [4.0, 4.0, 4.0 - 127.0]);
        assert_eq!(*positions.last().unwrap(), [5.0; 3]);
        assert_eq!(image.iter().filter(|m| **m).count(), 4 + super::QUERY_ROWS);
    }
}
