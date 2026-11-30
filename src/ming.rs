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
use crate::conv::Dense;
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
    format!(
        "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|>\
         <role>HUMAN</role>{prompt}<|role_end|><role>ASSISTANT</role>"
    )
}

/// The prompt's ids followed by the image block the reference appends
/// (`<image>`, 256 patch tokens, `</image>`), each token's `[t, h, w]`
/// position and whether it is a patch token.
///
/// The positions are `get_t_scale_rope_index` for one 16 x 16 generated
/// image (grid `[1, 2, 512]`, so one row of 256 after the 2 x 2 merge, at
/// time scale 2): text counts up on all three axes, the patch row sits one
/// past `<image>` with its width centred on it, and `</image>` follows.
pub fn sequence(prompt_ids: &[u32], patch: u32) -> (Vec<u32>, Vec<[f32; 3]>, Vec<bool>) {
    let t = prompt_ids.len();
    let mut ids = prompt_ids.to_vec();
    ids.push(patch + 1);
    ids.extend(std::iter::repeat_n(patch, QUERY_ROWS));
    ids.push(patch + 2);
    let mut positions: Vec<[f32; 3]> = (0..=t).map(|i| [i as f32; 3]).collect();
    let row = (t + 1) as f32;
    let centre = ((QUERY_ROWS - 1) / 2) as f32;
    positions.extend((0..QUERY_ROWS).map(|j| [row, row, row + j as f32 - centre]));
    positions.push([row + 1.0; 3]);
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
}

impl LazyMingEncoder {
    pub fn new(model: &Path, precision: Precision) -> Self {
        Self {
            model: model.to_owned(),
            precision,
            encoder: std::sync::OnceLock::new(),
        }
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
        self.encoder.get().expect("set above").encode(prompt)
    }
}

/// Ming-Image's prompt encoder: tokenizer, the Bailing MoE language model and
/// the heads that turn its states into the transformer's two captions.
pub struct MingEncoder {
    tokenizer: Bpe,
    llm: BailingMoe,
    heads: MingHeads,
    patch: u32,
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
        let mut file = ShardedSafeTensors::open(model.join("mllm/model.safetensors.index.json"))?;
        let llm = BailingMoe::read(&mut file, config, precision, experts)?;
        drop(file);
        Ok(Self {
            tokenizer: Bpe::from_file(model.join("mllm/tokenizer.json"))?,
            llm,
            heads: MingHeads::load(model, precision)?,
            patch,
        })
    }

    /// The templated prompt's token ids.
    pub fn prompt_ids(&self, prompt: &str) -> Result<Vec<u32>, NetworkError> {
        self.tokenizer.encode(&chat_template(prompt))
    }

    /// `(connector rows [256, 2560], pre-projected rows [tokens, 3840])`, the
    /// two captions of [`crate::zimage::ZImage`] with `zero_masked` set.
    pub fn encode(&self, prompt: &str) -> Result<(Matrix, Matrix), NetworkError> {
        let prompt_ids = self.prompt_ids(prompt)?;
        let states = self.states(&prompt_ids)?;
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
        let (ids, positions, image) = sequence(prompt_ids, self.patch);
        let mut embeds = self.llm.embed(&ids)?;
        let hidden = embeds.cols;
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
    /// device 0.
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
        let (ids, positions, image) = super::sequence(&prompt_ids, 157157);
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
