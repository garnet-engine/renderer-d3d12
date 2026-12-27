# Garnet Direct3D 12 renderer

`require "garnet-renderer-d3d12"` provides `Garnet::D3D12::Renderer`, a
native Direct3D 12 backend over the same [generic graphics
values](https://github.com/garnet-engine/graphics) as the OpenGL, Vulkan
and Metal renderers. It is built on the general-purpose
[d3d12.cr](https://github.com/garnet-engine/d3d12.cr) bindings (devices,
descriptor heaps, root signatures, pipelines, resources and command lists)
and compiles the HLSL that `garnet shaders build` embeds in graphics with
`D3DCompile` at run time. No C++ bridge is required.

```crystal
renderer = Garnet::D3D12::Renderer.new
begin
  output = renderer.render(draws, Garnet::Graphics::RenderTarget.new(256, 256))
  native = output.to_gpu(renderer)
  pixels = renderer.readback(output) # explicit readback only
ensure
  renderer.close
end
```

Offscreen use needs no window library. To show frames in a window, use
[platform-glfw-d3d12](https://github.com/garnet-engine/platform-glfw-d3d12),
whose host creates a renderer and attaches its DXGI swapchain presenter.

## Installation

```yaml
dependencies:
  garnet-renderer-d3d12:
    github: garnet-engine/renderer-d3d12
    branch: main
```

Windows 10 or 11 (x64) with the MSVC toolchain that Crystal uses: Visual
Studio 2022 Build Tools with the C++ workload and a Windows SDK, which
provides `d3d12.lib`, `dxgi.lib` and `d3dcompiler.lib`. The DLLs
(`d3d12.dll`, `dxgi.dll` and `d3dcompiler_47.dll`) ship with Windows, so
nothing has to be copied next to the executable, and no shader compiler is
needed to build.

On macOS and Linux the shard compiles, so dependents type-check (`crystal
build --no-codegen`, or `--cross-compile --target x86_64-pc-windows-msvc`),
but nothing links or runs.

### Adapters and WARP

The renderer creates its device on the first hardware adapter that supports
Direct3D 12 at feature level 11.0. It uses WARP, the software rasteriser
that ships with Windows, when `GARNET_D3D12_WARP=1` or when no hardware
adapter exists; `renderer.warp?` and `renderer.device_name` report the
choice. `GARNET_D3D12_DEBUG=1` enables the debug layer (with the Graphics
Tools optional feature installed), whose messages are appended to
`D3D12::Error`s.

## Features

The renderer implements the whole graphics contract the Vulkan renderer
does:

- **2D:** indexed XY/UV triangles, rotated atlas regions, copied
  transforms, tint and vertex tint, nearest/linear (and mipmapped,
  anisotropic) clamp sampling, RGBA8 sRGB/linear inputs, straight and
  premultiplied alpha, the direct blend modes, coverage masks, render
  targets (RGBA8 or RGBA16F) and RGBA8 readback. Outputs are immutable
  versions of linear premultiplied textures with top-left coordinates.
- **Mixed composition:** `Graphics::Drawing` with vector, mesh and image
  content, group opacity, masks, gradients, image patterns, blurs, color
  matrices, the 3D color LUT and every isolated blend mode, all planned by
  the shared `DrawingRenderer` and executed as native passes. See the
  [graphics effect contract](https://github.com/garnet-engine/graphics#group-effects-and-blending).
- **3D:** `Frame3D` with lit physical materials and their maps, custom
  `Fragment3D` programs (compiled from `Fragment3D#hlsl`, with parameters
  in `b9`), instancing, skinning, cascaded and bound shadow maps, SSAO,
  edge lines, outlines, planar reflections with clip planes and flipped
  culling, scene-depth sampling (`soft_depth`), multisampling and every
  `DebugView3D`.
- **Textures:** dynamic and streaming textures (a `StreamingTexture`
  rectangle update copies only the rectangles published since the last
  upload, with `CopyTextureRegion`), CPU-built mip chains, and
  precomputed KTX2/EXR textures in their native DXGI formats (BC1, BC3,
  BC4, BC5, BC7 and RGBA16F); ASTC, which Direct3D 12 lacks, is decoded to
  RGBA8 first. `renderer.supports?(format)` reports native formats.
- **GPU timings** through timestamp queries (below).

### Shaders and binding

Every built-in program's `Entry#hlsl` is shader model 5.1 with entry point
`main`; vertex stages compile as `vs_5_1` and fragment stages as `ps_5_1`.
Bytecode is cached per process, so pipelines are only compiled once.

Each program gets a root signature built from its `HLSL_REGISTERS`: a root
constant buffer view per `b` register (uniform blocks are uploaded to a
per-submission ring and keep their std140 layout), one descriptor table
from `t0` to the highest `t` register (null views fill gaps), and a
one-descriptor table per `s` register, so every distinct sampler takes a
single descriptor in the shader-visible sampler heap. Per draw, texture
views are copied from CPU heaps into a shader-visible ring that grows a
heap at a time and is reclaimed when the submission completes. All draws
use base vertex, start vertex and start instance 0, as the generated HLSL's
`SV_VertexID` and `SV_InstanceID` expect.

### Caches and lifetimes

Texture and mesh preparation caches weakly reference generic source
identities. Cache hits avoid opening IO; misses decode and upload through
upload-heap staging into default-heap resources. Retained native outputs
survive `evict`; `collect` reclaims expired cache entries. `present` also
sweeps automatically every `auto_collect_interval` (two seconds by default;
`nil` disables it), so removing content from a scene is enough to release
its GPU copies once the GC has reclaimed the source. Explicit `close`
invalidates renderer outputs and releases the device. GPU-native textures
are reused on their producing renderer; foreign-device imports raise
`Graphics::IncompatibleDevice`. Memory-backed sources retain their bytes by
design; file-backed sources do not retain decoded data.

The renderer is confined to its owner thread. Upload, rendering, readback
and presentation record into one command list and wait for its fence (the
wait runs outside the garbage collector's view), so staging memory,
descriptors and released resources are reused safely. The renderer tracks
each texture's resource state; sampled textures rest in
`ALL_SHADER_RESOURCE` between operations.

## Presentation

```crystal
renderer.presentation = presenter # a Garnet::D3D12::Presentation
renderer.present(output, width, height)
```

`Garnet::D3D12::Presentation` is the swapchain interface the renderer
presents into; platform-glfw-d3d12's `D3D12Presenter` implements it with a
DXGI flip-model swapchain created on `renderer.device` and
`renderer.queue`. `present` waits for the current back buffer, draws the
texture stretched over it with nearest sampling through an sRGB render
target view (so the linear output is encoded as on the other backends),
then presents. `present(texture, width, height) { |list| ... }` yields the
command list while the back buffer is still a render target, for captures.
`vsync=` applies to the attached presenter and to one attached later.

## Mesh vertex streams

The 3D input layout has one slot per stream (`TEXCOORD0`-`TEXCOORD8`):
position, UV set 0, normal, joint indices and weights, colour, then
`Mesh3D#extra_uvs` (UV sets 1-3) in slots 6-8. A mesh uploads only the
streams it has; the renderer's shared zero buffer stands in for the rest.
Materials pick a set per texture with `Material3D#uv_set` and
`MaterialMap3D#uv_set`; see the
[shared contract](../graphics/README.md#depth-tested-scenes).
`spec/uv_sets_spec.cr` renders every set and an occlusion map on set 1 on
WARP.

## 3D multisampling

A `Frame3D` whose target has `RenderTarget#msaa` above 1 renders into
multisampled color and `D32_FLOAT` (typeless `R32`) attachments with
pipelines built for that sample count; the color is resolved into the
returned texture with `ResolveSubresource`. When SSAO, edge lines or soft
materials read depth, a full-screen pass first writes each pixel's sample 0
of the multisampled depth into the single-sampled depth buffer they sample
(Direct3D 12 cannot resolve depth formats), matching the Vulkan and Metal
renderers. Counts the device does not support for RGBA8 and D32 targets
(`CheckFeatureSupport` multisample quality levels) are lowered to the
largest supported one.

## Debug views and GPU timings

A color `Frame3D` with a `debug_view` other than `Lit` (see
[graphics](https://github.com/garnet-engine/graphics#debug-views-and-gpu-timings))
draws its main scene pass with the built-in mesh fragment shader for every batch,
ignoring custom `Material3D#program`s. Shadow, depth and mask passes are
unchanged.

Custom `Vertex3D` shaders and their per-draw parameters run in debug views,
shadow and camera depth, outline masks, normal/roughness and velocity passes.
This keeps their silhouettes aligned with the lit image. Motion vectors still
depend on the current and previous clip positions supplied by the shader.

- `Wireframe` uses pipeline variants with `D3D12_FILL_MODE_WIREFRAME`,
  which every device supports (`renderer.wireframe_lines?` is true).
- `Overdraw` uses variants with additive (ONE, ONE) blending and the depth
  test and depth writes off.
- The other views change only the shader's debug-view uniform.

These variants are cached with the ordinary mesh pipelines.

`renderer.gpu_timings` returns a `Graphics::GPUTimings` when the direct
queue reports a timestamp frequency, and `nil` otherwise. While it is
disabled, rendering records no queries, and turning it off frees the query
heap.

While it is enabled, each pass writes a pair of timestamp queries
(`EndQuery`) into one query heap, ring-buffered over three frames of 256
queries each; a pass that doesn't fit in its frame goes unmeasured. Each
command list resolves its queries into a readback buffer
(`ResolveQueryData`) before it is submitted. A frame ends at `present`; on
a renderer without a presenter, it ends when an outermost `render` returns.
Every submission completes before the renderer returns, so a frame's ticks
are read at its end, converted with the queue's timestamp frequency and
published in milliseconds.

Passes are named as follows:

- `shadow`: shadow maps and their atlas.
- `reflection`: color frames with a clip plane, as planar reflections render.
- `scene`: the mesh passes.
- `ssao`: raw occlusion plus blur.
- `edges`: edge lines.
- `outline`: the mask frame and outline composite.
- `2d`: other 2D passes.

Set `frame.profile_label` on a color view before submission to identify
its mesh work separately from other views in the same frame. For example,
`"material.preview.17"` can identify a single preview run. SSAO and edge
lines keep their own names. Read `number, passes = timings.snapshot` and
sum matching entries within one resolved frame if the view draws in
multiple phases. A new label for each run keeps delayed results distinct.

```crystal
if timings = renderer.gpu_timings
  timings.enabled = true
  # ... render and present frames ...
  timings.latest.each { |pass| puts "#{pass.name}: #{pass.milliseconds.round(3)} ms" }
end
```

## Testing

Every spec renders on WARP in Windows CI (`GARNET_D3D12_WARP=1`):

- `spec/renderer_spec.cr`: caches, eviction, streaming and dynamic
  textures, mip chains, failure recovery and 3D multisampling with SSAO,
  edge lines and soft depth.
- `spec/debug_views_spec.cr`: every debug view's pixels and the timed passes.
- `spec/composition_3d_spec.cr`: clip planes and mirrored planar
  reflections (with flipped culling), multisampled HDR targets, outlines
  and lowered sample counts.
- `spec/texture_formats_spec.cr`: each precomputed format's drawn mip levels
  against its CPU decoding.
- `spec/parity_spec.cr`: the shared 2D fixture and nested output against
  the OpenGL renderer within two byte levels (as renderer-vulkan checks
  against OpenGL), lit, shadowed 3D frames with SSAO, edge lines and soft
  depth against OpenGL, and every built-in `Materials3D` scene, single- and
  4x-multisampled, against the OpenGL reference images checked into
  [graphics-testing](https://github.com/garnet-engine/graphics-testing)
  with the tolerance every backend meets there. In CI the OpenGL renderer
  runs on Mesa's llvmpipe, whose `opengl32.dll` sits beside the spec
  executable.

```powershell
shards install
$env:GARNET_D3D12_WARP = "1"
crystal spec spec/renderer_spec.cr spec/debug_views_spec.cr spec/texture_formats_spec.cr spec/composition_3d_spec.cr
```

The Linux job type-checks the renderer and cross-compiles the specs for
`x86_64-pc-windows-msvc`; lint runs Ameba.

## Contributing

1. Fork it and create a branch.
2. Add specs for new behavior; keep `crystal tool format --check` and
   `ameba` clean.
3. Open a pull request.

## License

MIT; see [LICENSE](LICENSE).
