# Architecture

## Causal Interface

For target time `t`, the interpolation backbone receives the two acquired
endpoints `I_(t-1)` and `I_(t+1)`. The history branch receives at most eight
acquired frames ending at `I_(t-1)`. It never observes `I_t` or any frame
later than the right interpolation endpoint.

```text
acquired history H_t [B,8,1,H,W] + validity mask [B,8]
          |
          | zero invalid frames; resize, center crop, ImageNet normalization
          v
frozen V-JEPA 2.1-L/16 @ 384 px
          |
          | four tubelet steps x 24 x 24 spatial tokens x 1024 channels
          v
trainable spatiotemporal adapter
          | LayerNorm -> Linear(1024,256) + learned temporal-offset MLP
          v
memory [B,4,256,24,24] + tubelet validity
          |
          +---------------------+---------------------+
                                |
endpoints [B,1,2,H,W]           |
          |                     |
          v                     v
endpoint normalization    pooled keys/values (at most 8 x 8 per tubelet)
          |                     |
noise flow [B,4,H/4,W/4]       |
          |                     |
          +------> MEMOIR motion-diffusion U-Net <------+
                         |
                         | cross-attention at:
                         | encoder 1, encoder 2, encoder 3,
                         | bottleneck, decoder 1, decoder 2
                         v
                 bidirectional flow [B,4,H,W]
                         |
                         v
                frozen synthesis network
                         |
                         v
                 interpolated frame I_t
```

## Two-Stage Training Pipeline

The interpolation system is trained in two learned stages:

```text
Stage 1: synthesis decoder
endpoints + oracle bidirectional flow
                |
                v
      trainable synthesis network
                |
                v
       reconstructed middle frame

Stage 2: motion diffusion
endpoints + causal history + noise
                |
                v
 trainable history-conditioned diffusion U-Net
                |
                v
        predicted bidirectional flow
                |
                v
 frozen stage-1 synthesis network (decoder)
                |
                v
        interpolated middle frame
```

Stage 1 teaches image formation and flow-guided blending. Stage 2 does not
relearn image synthesis: it predicts the four-channel bidirectional flow latent
and uses the frozen synthesis network as its decoder. The flow teacher uses the
ground-truth middle frame to produce stage-2 supervision; it is not part of the
inference path.

## Cross-Attention Fusion

At each of the six fusion sites, interpolation features supply queries and the
adapted V-JEPA history tokens supply keys and values. Every block applies:

1. group normalization and 1x1 query/key/value projections;
2. scaled dot-product cross-attention with invalid tubelets masked;
3. a residual output projection; and
4. a pre-normalized SwiGLU feed-forward residual.

The attention and feed-forward output projections are zero-initialized. Each
site therefore initially preserves the unconditioned feature tensor while
remaining trainable from the first backward pass. The attention width is 256
with eight heads. History memory is adaptively pooled to at most an 8x8 grid
per valid tubelet.

The additive control instead collapses time with a learned temporal query,
projects the resulting dense map to the flow-latent resolution, and adds
it through a learned scalar gate.

## Masking And Cold Start

History is left-padded to a fixed eight-frame tensor for efficient mixed
batches. Padding does not become repeated visual evidence:

- padded pixels are zeroed before V-JEPA patch embedding;
- a tubelet is valid only if both constituent frames are valid;
- invalid patch tokens are blocked as keys and values inside V-JEPA attention;
- invalid tubelets are blocked at every MEMOIR cross-attention site; and
- the condition is active only when at least two real history frames exist.

For a one-frame cold start, one masked zero tubelet is retained only to keep
the frozen encoder's tensor path finite. The active mask remains false, so its
tokens cannot enter MEMOIR.

## Trainable Parameters

The final checkpoint contains 606,807,750 parameters in total:

- 300,111,876 trainable parameters: fresh diffusion U-Net, temporal
  adapter, multiscale injector, and six fusion blocks;
- frozen V-JEPA 2.1-L parameters; and
- frozen synthesis parameters.

The independently loaded base interpolator contains
289,898,438 frozen parameters during evaluation.
